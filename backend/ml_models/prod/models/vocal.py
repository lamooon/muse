"""Vocal transcriber: MERT-95M (frozen) + U-Net + Conformer bottleneck.

Monophonic vocal melody transcription with onset and pitch heads (2-head mode).
Architecture ported from dev/vocal/src/model.py (E4: no frame head, no f0 head).
Voicing is derived from pitch bin 0 (unvoiced class) instead of a separate frame head.

Hybrid mode (default): Basic Pitch provides onset/note segmentation,
MERT E4 provides pitch refinement at each note region.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

from ..config import ModelConfig
from ..features import load_audio, compute_mel_vocal_onset
from .base import (
    BaseTranscriber,
    NoteEvent,
    TranscriptionResult,
)
from ..note_utils import merge_overlapping_chunks, iob2_to_onset_times

logger = logging.getLogger(__name__)

# ── Inference constants ────────────────────────────────────────────
_SAMPLE_RATE = 24_000
_CHUNK_DURATION = 10.0  # seconds
_CHUNK_SAMPLES = int(_CHUNK_DURATION * _SAMPLE_RATE)  # 240 000
_HOP_SAMPLES = _CHUNK_SAMPLES // 2  # 50 % overlap


# ── Conformer Components ──────────────────────────────────────────

class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.pointwise1(x)
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * torch.sigmoid(x2)  # GLU
        x = self.depthwise(x)
        x = self.batch_norm(x)
        x = F.silu(x)
        x = self.pointwise2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ff_dim: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ff1 = ConformerFeedForward(d_model, ff_dim, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True,
        )
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ff2 = ConformerFeedForward(d_model, ff_dim, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        residual = x
        x = self.attn_norm(x)
        x, _ = self.attn(x, x, x)
        x = residual + x
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


# ── U-Net Components ──────────────────────────────────────────────

class UNetDownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )
        self.downsample = nn.Conv1d(out_ch, out_ch, 2, stride=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)
        down = self.downsample(feat)
        return down, feat


class UNetUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.upsample = nn.ConvTranspose1d(in_ch, out_ch, 2, stride=2)
        # After upsample (out_ch) + skip concat (in_ch) = out_ch + in_ch
        self.conv = nn.Sequential(
            nn.Conv1d(out_ch + in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.pad(x, (0, skip.shape[-1] - x.shape[-1]))
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ── Post-processing helpers ───────────────────────────────────────

def _voicing_hysteresis(
    frame_probs: np.ndarray,
    enter_thresh: float = 0.40,
    exit_thresh: float = 0.15,
) -> np.ndarray:
    """Apply Schmitt-trigger hysteresis to frame voicing probabilities.

    Returns a binary array: True = voiced.  Avoids oscillation around a
    single threshold that causes note fragmentation.
    """
    voiced = np.zeros(len(frame_probs), dtype=bool)
    active = False
    for t in range(len(frame_probs)):
        if active:
            if frame_probs[t] < exit_thresh:
                active = False
        else:
            if frame_probs[t] >= enter_thresh:
                active = True
        voiced[t] = active
    return voiced


def _merge_short_gaps(
    notes: List[NoteEvent], min_gap: float = 0.05,
) -> List[NoteEvent]:
    """Merge consecutive notes with same pitch separated by < min_gap seconds."""
    if len(notes) <= 1:
        return notes
    merged: List[NoteEvent] = [notes[0]]
    for n in notes[1:]:
        prev = merged[-1]
        if n.pitch == prev.pitch and (n.start_time - prev.end_time) < min_gap:
            merged[-1] = NoteEvent(
                start_time=prev.start_time,
                end_time=n.end_time,
                pitch=prev.pitch,
                velocity=max(prev.velocity, n.velocity),
                confidence=max(prev.confidence, n.confidence),
            )
        else:
            merged.append(n)
    return merged


def _peak_pick_nms(
    probs: np.ndarray,
    threshold: float = 0.5,
    nms_window: int = 9,
) -> List[int]:
    """Find onset peaks via local-max NMS. Returns list of frame indices."""
    peaks = []
    half = nms_window // 2
    for t in range(len(probs)):
        if probs[t] < threshold:
            continue
        lo = max(0, t - half)
        hi = min(len(probs), t + half + 1)
        if probs[t] >= max(probs[lo:hi]):
            peaks.append(t)
    return peaks


def _median_filter_nonzero(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Median filter that only considers nonzero values in each window.

    Ported from dev/vocal/train.py. Unlike scipy.ndimage.median_filter,
    this ignores zeros (unvoiced bins) so pitch values at note boundaries
    don't get pulled toward 0.
    """
    half = window // 2
    out = arr.copy()
    for t in range(len(arr)):
        lo = max(0, t - half)
        hi = min(len(arr), t + half + 1)
        vals = arr[lo:hi]
        nonzero = vals[vals > 0]
        if len(nonzero) > 0:
            out[t] = int(np.median(nonzero))
    return out


# ── Vocal Onset Detector (separate from pitch model) ─────────

class _OnsetResBlock2d(nn.Module):
    """2D residual block preserving temporal resolution."""

    def __init__(self, in_ch, out_ch, stride=(1, 1), dropout=0.15):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.skip = nn.Identity()
        if in_ch != out_ch or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        residual = self.skip(x)
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(self.bn2(self.conv2(out)))
        return F.gelu(out + residual)


class VocalOnsetDetector(nn.Module):
    """Separate mel-based onset detector with IOB2 output.

    Independent from the MERT pitch model — no shared weights.
    Input: mel spectrogram at 187.5fps (sr=24000, hop=128).
    Output: IOB2 logits (O=0, I=1, B=2).
    """

    def __init__(self, n_mels: int = 128, num_classes: int = 3, dropout: float = 0.15):
        super().__init__()
        self.blocks = nn.Sequential(
            _OnsetResBlock2d(1, 32, stride=(1, 1), dropout=dropout),
            _OnsetResBlock2d(32, 64, stride=(1, 2), dropout=dropout),
            _OnsetResBlock2d(64, 128, stride=(1, 2), dropout=dropout),
            _OnsetResBlock2d(128, 128, stride=(1, 1), dropout=dropout),
            _OnsetResBlock2d(128, 64, stride=(1, 1), dropout=dropout),
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.blocks(x)
        x = self.freq_pool(x)
        x = x.squeeze(-1)
        x = x.transpose(1, 2)
        return self.head(x)


# Onset detector inference constants
_ONSET_SR = 24_000
_ONSET_HOP = 128
_ONSET_FPS = _ONSET_SR / _ONSET_HOP  # 187.5
_ONSET_N_MELS = 128
_ONSET_FMIN = 50.0
_ONSET_FMAX = 8000.0
_ONSET_CHUNK_SEC = 10.0
_ONSET_CHUNK_OVERLAP = 0.5


# ── Vocal Transcriber ─────────────────────────────────────────────

class VocalTranscriber(BaseTranscriber):
    """MERT-95M + U-Net + Conformer vocal transcriber (E4, 2-head mode).

    MERT encoder is frozen and loaded from HuggingFace at init.
    Weighted layer sum over all 13 hidden states.
    2-head mode: onset + pitch only (voicing from pitch bin 0).
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config
        self.onset_model: Optional[VocalOnsetDetector] = None

        # Resolve hyperparameters from config
        encoder_name = (config.extra.get("mert_model", "m-a-p/MERT-v1-95M")
                        if config else "m-a-p/MERT-v1-95M")
        encoder_hidden = (config.extra.get("mert_dim", 768)
                          if config else 768)
        num_pitches = config.num_classes - 1 if config else 88  # num_classes includes unvoiced
        unet_channels = (256, 512, 512)
        conformer_layers = 4
        conformer_heads = 8
        conformer_ff_dim = 2048
        conformer_conv_kernel = 31
        dropout = 0.1

        # ── MERT encoder (frozen, loaded from HF) ─────────────────
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)
        for p in self.encoder.parameters():
            p.requires_grad = False

        # Weighted layer sum over all hidden states (embedding + 12 transformer layers = 13)
        num_layers = self.encoder.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.ones(num_layers) / num_layers)

        # ── Input projection ───────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.Linear(encoder_hidden, unet_channels[0]),
            nn.LayerNorm(unet_channels[0]),
            nn.GELU(),
        )

        # ── U-Net down path ───────────────────────────────────────
        ch = unet_channels
        self.down_blocks = nn.ModuleList()
        for i in range(len(ch) - 1):
            self.down_blocks.append(UNetDownBlock(ch[i], ch[i + 1], dropout=dropout))

        # ── Conformer bottleneck ───────────────────────────────────
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                ch[-1], conformer_heads, conformer_ff_dim,
                conformer_conv_kernel, dropout,
            )
            for _ in range(conformer_layers)
        ])

        # ── U-Net up path ─────────────────────────────────────────
        self.up_blocks = nn.ModuleList()
        for i in range(len(ch) - 2, -1, -1):
            self.up_blocks.append(UNetUpBlock(ch[i + 1], ch[i], dropout=dropout))

        # ── Output heads (on 256-dim features) ────────────────────
        head_dim = ch[0]  # 256

        # Onset head: temporal conv gives +/-2 frame context
        self.onset_conv = nn.Sequential(
            nn.Conv1d(head_dim, head_dim, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.onset_head = nn.Sequential(
            nn.Linear(head_dim, head_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim // 2, 1),
        )

        # Pitch head: 88 pitches + 1 unvoiced = 89 classes
        # Bin 0 = unvoiced, bins 1-88 = MIDI pitches (replaces frame head for voicing)
        self.pitch_head = nn.Sequential(
            nn.Linear(head_dim, head_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim, num_pitches + 1),
        )

    # ── Encoder ────────────────────────────────────────────────────

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """Run MERT encoder with weighted layer sum.

        Args:
            audio: (B, T_samples) raw waveform at 24 kHz.

        Returns:
            features: (B, T_frames, 768) weighted hidden states.
        """
        outputs = self.encoder(audio, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple of 13 tensors
        stacked = torch.stack(hidden_states, dim=0)  # (13, B, T, 768)
        weights = F.softmax(self.layer_weights, dim=0)
        features = (stacked * weights.view(-1, 1, 1, 1)).sum(dim=0)
        return features

    # ── Forward ────────────────────────────────────────────────────

    def forward(
        self,
        audio: torch.Tensor,
        target_frames: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass: encode -> U-Net -> Conformer -> heads.

        Args:
            audio: (B, T_samples) raw waveform at 24 kHz.
            target_frames: if given, interpolate encoder output to this length.

        Returns:
            onset_logits: (B, T, 1)
            pitch_logits: (B, T, 89)
        """
        features = self.encode(audio)  # (B, T, 768)
        x = self.input_proj(features)  # (B, T, 256)

        # Interpolate to target frame count if needed
        if target_frames is not None and x.shape[1] != target_frames:
            x = x.transpose(1, 2)
            x = F.interpolate(x, size=target_frames, mode="linear", align_corners=False)
            x = x.transpose(1, 2)

        # Transpose to (B, C, T) for Conv1d path
        x = x.transpose(1, 2)

        # U-Net down
        skips = []
        for down in self.down_blocks:
            x, skip = down(x)
            skips.append(skip)

        # Conformer bottleneck (expects B, T, C)
        x = x.transpose(1, 2)
        for conformer in self.conformer_blocks:
            x = conformer(x)
        x = x.transpose(1, 2)

        # U-Net up with skip connections (reversed order)
        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = up(x, skip)

        # Back to (B, T, C) for heads
        x = x.transpose(1, 2)  # (B, T, 256)

        # Onset path: temporal conv with scaled residual
        onset_feat = x + 0.1 * self.onset_conv(x.transpose(1, 2)).transpose(1, 2)

        # 2-head mode: onset + pitch only (voicing from pitch bin 0)
        return self.onset_head(onset_feat), self.pitch_head(x)

    # ── Weight loading ─────────────────────────────────────────────

    def load_weights(self, path: str, device: str = "cpu") -> None:
        """Load trained checkpoint (heads + layer_weights only; MERT loaded from HF).

        Handles legacy formats: ``model``, ``model_state_dict``, ``state_dict``,
        or bare state-dict.  Strips ``module.`` prefix from DataParallel
        checkpoints.  Filters out ``encoder.*`` keys (MERT) and ``f0_head.*``
        keys (training-only).
        """
        logger.info("Loading vocal transcriber (MERT + U-Net + Conformer) from %s ...", path)
        ckpt = torch.load(path, map_location=device, weights_only=False)

        # Resolve state dict from various legacy formats
        state_dict = (
            ckpt.get("model_state_dict")
            or ckpt.get("model")
            or ckpt.get("state_dict")
            or ckpt
        )

        # Strip DataParallel `module.` prefix
        state_dict = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }

        # Filter out encoder keys (MERT is loaded from HF, not checkpoint)
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("encoder.")}

        # Filter out f0_head and frame_head keys (not used in E4 2-head mode)
        state_dict = {k: v for k, v in state_dict.items()
                       if not k.startswith("f0_head.") and not k.startswith("frame_head.")}

        self.load_state_dict(state_dict, strict=False)
        self.to(device)
        self.eval()

        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        n_encoder = sum(p.numel() for p in self.encoder.parameters()) / 1e6
        logger.info(
            "Vocal transcriber loaded: %.1fM total params (%.1fM encoder, %.1fM heads)",
            n_params, n_encoder, n_params - n_encoder,
        )

        if "metrics" in ckpt:
            m = ckpt["metrics"]
            logger.info("  Onset F1: %.3f", m.get("onset_f1", float("nan")))
            logger.info("  Note F1: %.3f", m.get("note_f1", float("nan")))

        # ── Load separate onset detector (if available) ──
        onset_file = "vocal_onset.pt"
        if self.config and self.config.extra.get("onset_weights_file"):
            onset_file = self.config.extra["onset_weights_file"]
        onset_path = Path(path).parent / onset_file

        if onset_path.exists():
            n_mels = (self.config.extra.get("onset_n_mels", _ONSET_N_MELS)
                       if self.config else _ONSET_N_MELS)
            self.onset_model = VocalOnsetDetector(n_mels=n_mels, num_classes=3)
            onset_ckpt = torch.load(str(onset_path), map_location=device, weights_only=False)
            onset_state = (
                onset_ckpt.get("model_state_dict")
                or onset_ckpt.get("model")
                or onset_ckpt
            )
            self.onset_model.load_state_dict(onset_state)
            self.onset_model.eval().to(device)
            n_onset = sum(p.numel() for p in self.onset_model.parameters()) / 1e6
            logger.info("  Vocal onset detector loaded: %.1fM params", n_onset)
        else:
            logger.warning("  Vocal onset detector not found at %s — using E4 built-in onsets", onset_path)

    # ── Onset detection via separate model ─────────────────────────

    @torch.no_grad()
    def _detect_onsets_separate(
        self, waveform: np.ndarray, device: torch.device,
    ) -> Tuple[List[float], np.ndarray]:
        """Run separate onset detector: mel → VocalOnsetDetector → IOB2.

        Returns:
            onset_times: List of onset times in seconds.
            voiced_mask: (T_onset,) boolean array at onset fps (187.5).
        """
        hop = (self.config.extra.get("onset_hop_length", _ONSET_HOP)
               if self.config else _ONSET_HOP)
        n_mels = (self.config.extra.get("onset_n_mels", _ONSET_N_MELS)
                  if self.config else _ONSET_N_MELS)
        fmin = (self.config.extra.get("onset_fmin", _ONSET_FMIN)
                if self.config else _ONSET_FMIN)
        fmax = (self.config.extra.get("onset_fmax", _ONSET_FMAX)
                if self.config else _ONSET_FMAX)
        fps = (self.config.extra.get("onset_fps", _ONSET_FPS)
               if self.config else _ONSET_FPS)
        b_thresh = (self.config.extra.get("onset_b_threshold", 0.5)
                    if self.config else 0.5)
        min_sep = (self.config.extra.get("onset_min_separation_ms", 50.0)
                   if self.config else 50.0)

        mel_db = compute_mel_vocal_onset(
            waveform, sr=_SAMPLE_RATE, hop_length=hop,
            n_mels=n_mels, fmin=fmin, fmax=fmax,
        )  # (n_mels, T)
        total_frames = mel_db.shape[1]

        # Chunked inference with center-crop stitching (matches bass pattern)
        chunk_frames = int(_ONSET_CHUNK_SEC * fps)
        hop_frames = int(chunk_frames * (1 - _ONSET_CHUNK_OVERLAP))
        border = (chunk_frames - hop_frames) // 2

        all_logits = np.zeros((total_frames, 3), dtype=np.float32)

        for start in range(0, total_frames, hop_frames):
            end = min(start + chunk_frames, total_frames)
            chunk = mel_db[:, start:end]
            if chunk.shape[1] < chunk_frames:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_frames - chunk.shape[1])))

            # (n_mels, T_chunk) → (1, T_chunk, n_mels) for model
            x = torch.from_numpy(chunk.T).float().unsqueeze(0).to(device)
            logits = self.onset_model(x).cpu().numpy()[0]  # (T_chunk, 3)

            out_start = 0 if start == 0 else border
            out_end = (
                min(logits.shape[0], end - start)
                if end == total_frames
                else chunk_frames - border
            )
            write_start = start + out_start
            write_end = min(start + out_end, total_frames)
            write_len = write_end - write_start
            all_logits[write_start:write_end] = logits[out_start:out_start + write_len]

        logits = all_logits[:total_frames]

        # Decode onsets
        onset_times = iob2_to_onset_times(
            logits, fps=fps, b_threshold=b_thresh, min_separation_ms=min_sep,
        )

        # Voicing from IOB2: argmax != O (class 0) → voiced
        iob2_classes = logits.argmax(axis=-1)  # (T,)
        voiced_mask = iob2_classes != 0  # B or I → voiced

        return onset_times, voiced_mask

    # ── Transcription ──────────────────────────────────────────────

    @torch.no_grad()
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """Full vocal transcription pipeline (E4, 2-head mode).

        1. Load audio at 24 kHz mono.
        2. Chunk into 10 s windows with 50 % overlap.
        3. Run inference on each chunk -> sigmoid(onset), softmax(pitch).
        4. Merge overlapping chunks via linear blending.
        5. Derive voicing from pitch bin 0 + energy gating.
        6. Convert to notes via onset_frame_to_notes.

        Returns:
            TranscriptionResult with ``notes`` populated.
        """
        device = next(self.parameters()).device
        sr = self.config.sample_rate if self.config else _SAMPLE_RATE
        hop_length = self.config.hop_length if self.config else 480
        # bin 0 = unvoiced, bin 1 = MIDI 21 → offset = min_pitch - 1
        midi_offset = (self.config.midi_range[0] - 1) if self.config else 20

        # Load audio
        waveform = load_audio(audio_path, sr=sr)
        duration = len(waveform) / sr
        logger.info("Vocal transcribe: %.2fs audio from %s", duration, audio_path)

        # Silence gate: skip transcription if stem is too quiet (Demucs bleed)
        rms = float(np.sqrt(np.mean(waveform ** 2)))
        if rms < 0.005:
            logger.info("Vocal stem too quiet (RMS=%.4f), skipping", rms)
            return TranscriptionResult(
                notes=[],
                raw_predictions={},
                stem_audio_path=audio_path,
                metadata={"instrument": "vocals", "duration": duration,
                           "n_notes": 0, "skipped": "silent_stem"},
            )

        # Chunked inference
        chunk_samples = int(_CHUNK_DURATION * sr)
        hop_samples = chunk_samples // 2  # 50 % overlap
        # MERT native frame rate != training fps. Interpolate to training fps.
        target_frames = chunk_samples // hop_length

        onset_chunks: List[np.ndarray] = []
        pitch_chunks: List[np.ndarray] = []

        n_chunks = max(1, int(np.ceil(len(waveform) / hop_samples)))

        for i in range(n_chunks):
            start = i * hop_samples
            end = min(start + chunk_samples, len(waveform))
            chunk = waveform[start:end]

            # Zero-pad short chunks
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            chunk_tensor = torch.FloatTensor(chunk).unsqueeze(0).to(device)

            onset_logits, pitch_logits = self.forward(
                chunk_tensor, target_frames=target_frames,
            )

            onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0].squeeze(-1)  # (T,)
            pitch_probs_np = F.softmax(pitch_logits, dim=-1).cpu().numpy()[0]  # (T, 89)

            onset_chunks.append(onset_probs)
            pitch_chunks.append(pitch_probs_np)

        # Determine chunk hop in frames (frames per chunk / 2 for 50 % overlap)
        if len(onset_chunks) > 0:
            frames_per_chunk = onset_chunks[0].shape[0]
            chunk_hop_frames = frames_per_chunk // 2
        else:
            chunk_hop_frames = 1

        # Merge overlapping chunks
        onset_merged = merge_overlapping_chunks(onset_chunks, chunk_hop_frames)
        pitch_merged = merge_overlapping_chunks(pitch_chunks, chunk_hop_frames)

        # Truncate to actual audio duration (zero-padded tails produce spurious predictions)
        expected_frames = int(np.ceil(len(waveform) / hop_length))
        onset_merged = onset_merged[:expected_frames]
        pitch_merged = pitch_merged[:expected_frames]

        # ── Note assembly ────────────────────────────────────────────
        fps = sr / hop_length  # 100fps for E4 (24000/240)
        n_pitch_frames = len(pitch_merged)

        # Pitch argmax (skip bin 0) + median filter
        scale = fps / 50
        pitch_bins = pitch_merged[:, 1:].argmax(axis=1) + 1
        med_win = max(3, int(5 * scale) | 1)
        pitch_filtered = _median_filter_nonzero(pitch_bins, window=med_win)

        # Frame energy for confidence scoring
        frame_energy = np.array([
            np.sqrt(np.mean(waveform[i * hop_length:(i + 1) * hop_length] ** 2))
            for i in range(min(n_pitch_frames, len(waveform) // hop_length))
        ])
        if len(frame_energy) < n_pitch_frames:
            frame_energy = np.pad(frame_energy, (0, n_pitch_frames - len(frame_energy)))

        # ── Branch: separate onset detector vs E4 built-in ──
        onset_source = "e4_builtin"
        if self.onset_model is not None:
            onset_source = "onset_iob2"
            onset_times, voiced_187 = self._detect_onsets_separate(waveform, device)
            onset_fps = (self.config.extra.get("onset_fps", _ONSET_FPS)
                         if self.config else _ONSET_FPS)

            # Resample voicing from onset fps (187.5) to pitch fps (100)
            voiced = np.zeros(n_pitch_frames, dtype=bool)
            for t in range(n_pitch_frames):
                onset_idx = int(t / fps * onset_fps)
                if onset_idx < len(voiced_187):
                    voiced[t] = voiced_187[onset_idx]

            # Energy gate on top of IOB2 voicing
            energy_voiced = _voicing_hysteresis(frame_energy, enter_thresh=0.005, exit_thresh=0.002)
            voiced = voiced & energy_voiced

            # Build notes from onset times
            raw_notes: List[NoteEvent] = []
            for i, onset_sec in enumerate(onset_times):
                onset_frame = int(onset_sec * fps)
                if onset_frame >= n_pitch_frames:
                    continue
                if not voiced[onset_frame]:
                    continue
                if pitch_filtered[onset_frame] <= 0:
                    continue

                # Find offset: next onset or first unvoiced frame
                next_onset_frame = (
                    int(onset_times[i + 1] * fps) if i + 1 < len(onset_times)
                    else n_pitch_frames
                )
                end = onset_frame + 1
                while end < min(next_onset_frame, n_pitch_frames):
                    if not voiced[end]:
                        break
                    end += 1

                if end <= onset_frame + 1:
                    continue

                # Pitch voting
                note_pitches = pitch_filtered[onset_frame:end]
                nonzero = note_pitches[note_pitches > 0]
                if len(nonzero) == 0:
                    continue
                voted_pitch = int(np.median(nonzero))
                midi_pitch = voted_pitch + midi_offset

                offset_sec = end / fps
                dur = offset_sec - onset_sec
                if dur < 0.05:
                    continue

                start_f = max(0, min(onset_frame, len(frame_energy) - 1))
                end_f = max(start_f + 1, min(end, len(frame_energy)))
                energy_conf = float(frame_energy[start_f:end_f].mean())
                if energy_conf < 0.005:
                    continue

                raw_notes.append(NoteEvent(
                    start_time=onset_sec,
                    end_time=offset_sec,
                    pitch=midi_pitch,
                    velocity=int(min(127, min(energy_conf * 200, 1.0) * 127)),
                    confidence=min(energy_conf * 200, 1.0),
                ))
        else:
            # Fallback: E4 built-in onset head
            # No Gaussian blur — not used during training, causes train/prod mismatch

            pitch_bin0_prob = pitch_merged[:, 0]
            model_voiced_prob = 1.0 - pitch_bin0_prob
            energy_voiced = _voicing_hysteresis(frame_energy, enter_thresh=0.005, exit_thresh=0.002)
            model_voiced = model_voiced_prob > 0.5
            frame_voicing = (model_voiced & energy_voiced).astype(np.float32)
            voiced = _voicing_hysteresis(frame_voicing, enter_thresh=0.55, exit_thresh=0.15)

            nms_win = max(5, int(9 * scale) | 1)
            onset_peaks = _peak_pick_nms(onset_merged, threshold=0.3, nms_window=nms_win)

            raw_notes = []
            for i, t in enumerate(onset_peaks):
                if not voiced[t]:
                    continue
                if pitch_filtered[t] <= 0:
                    continue
                next_onset = onset_peaks[i + 1] if i + 1 < len(onset_peaks) else n_pitch_frames
                end = t + 1
                while end < min(next_onset, n_pitch_frames):
                    if not voiced[end]:
                        break
                    end += 1
                if end <= t + 1:
                    continue
                note_pitches = pitch_filtered[t:end]
                nonzero = note_pitches[note_pitches > 0]
                if len(nonzero) == 0:
                    continue
                voted_pitch = int(np.median(nonzero))
                midi_pitch = voted_pitch + midi_offset
                onset_sec = t / fps
                offset_sec = end / fps
                dur = offset_sec - onset_sec
                if dur < 0.05:
                    continue
                start_f = max(0, min(t, len(frame_energy) - 1))
                end_f = max(start_f + 1, min(end, len(frame_energy)))
                energy_conf = float(frame_energy[start_f:end_f].mean())
                if energy_conf < 0.005:
                    continue
                raw_notes.append(NoteEvent(
                    start_time=onset_sec, end_time=offset_sec,
                    pitch=midi_pitch,
                    velocity=int(min(127, min(energy_conf * 200, 1.0) * 127)),
                    confidence=min(energy_conf * 200, 1.0),
                ))

        # Merge short gaps (same pitch, <50ms)
        notes = _merge_short_gaps(raw_notes, min_gap=0.05)

        total_frames = n_pitch_frames
        logger.info("Detected %d vocal notes (%s) in %d frames", len(notes), onset_source, total_frames)

        return TranscriptionResult(
            notes=notes,
            raw_predictions={
                "onset_probs": onset_merged,
                "pitch_probs": pitch_merged,
            },
            stem_audio_path=audio_path,
            metadata={
                "instrument": "vocals",
                "model": "vocal",
                "onset_model": onset_source,
                "n_frames": total_frames,
                "duration": duration,
                "n_notes": len(notes),
                "n_chunks": n_chunks,
                "sample_rate": sr,
                "hop_length": hop_length,
            },
        )

    # ── Hybrid: Basic Pitch onsets + MERT pitch ──────────────────────

    @torch.no_grad()
    def transcribe_hybrid(self, audio_path: str) -> TranscriptionResult:
        """Hybrid vocal transcription: Basic Pitch onsets + MERT E4 pitch.

        Basic Pitch provides onset/offset/note segmentation (proven quality).
        MERT E4 refines pitch at each note region (stronger pitch model).

        Falls back to pure Basic Pitch if MERT pitch is unavailable.
        """
        device = next(self.parameters()).device
        sr = self.config.sample_rate if self.config else _SAMPLE_RATE
        hop_length = self.config.hop_length if self.config else 480
        midi_offset = (self.config.midi_range[0] - 1) if self.config else 20

        # ── Step 1: Run Basic Pitch for onset/note segmentation ──
        try:
            import scipy.signal
            if not hasattr(scipy.signal, 'gaussian'):
                from scipy.signal.windows import gaussian
                scipy.signal.gaussian = gaussian

            from basic_pitch.inference import predict as bp_predict
            import site

            # Find ONNX model
            site_packages = site.getsitepackages()[0]
            onnx_path = Path(site_packages) / "basic_pitch" / "saved_models" / "icassp_2022" / "nmp.onnx"
            if not onnx_path.exists():
                import basic_pitch
                onnx_path = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"

            bp_output, bp_midi, bp_notes = bp_predict(
                audio_path, str(onnx_path),
                onset_threshold=0.5,
                frame_threshold=0.3,
                minimum_note_length=58.0,  # ~50ms at 86fps
            )
        except Exception as e:
            logger.error("Basic Pitch failed, falling back to MERT-only: %s", e)
            return self.transcribe(audio_path)

        if not bp_notes:
            logger.info("Basic Pitch found 0 notes")
            waveform = load_audio(audio_path, sr=sr)
            return TranscriptionResult(
                notes=[], raw_predictions={},
                stem_audio_path=audio_path,
                metadata={"instrument": "vocals", "model": "hybrid",
                           "duration": len(waveform) / sr, "n_notes": 0},
            )

        # ── Step 2: Run MERT E4 for pitch probabilities ──
        waveform = load_audio(audio_path, sr=sr)
        duration = len(waveform) / sr

        chunk_samples = int(_CHUNK_DURATION * sr)
        hop_samples = chunk_samples // 2
        target_frames = chunk_samples // hop_length

        pitch_chunks: List[np.ndarray] = []
        n_chunks = max(1, int(np.ceil(len(waveform) / hop_samples)))

        for i in range(n_chunks):
            start = i * hop_samples
            end = min(start + chunk_samples, len(waveform))
            chunk = waveform[start:end]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            chunk_tensor = torch.FloatTensor(chunk).unsqueeze(0).to(device)
            _, pitch_logits = self.forward(chunk_tensor, target_frames=target_frames)
            pitch_probs_np = F.softmax(pitch_logits, dim=-1).cpu().numpy()[0]
            pitch_chunks.append(pitch_probs_np)

        if len(pitch_chunks) > 0:
            frames_per_chunk = pitch_chunks[0].shape[0]
            chunk_hop_frames = frames_per_chunk // 2
        else:
            chunk_hop_frames = 1

        pitch_merged = merge_overlapping_chunks(pitch_chunks, chunk_hop_frames)
        expected_frames = int(np.ceil(len(waveform) / hop_length))
        pitch_merged = pitch_merged[:expected_frames]

        fps = sr / hop_length  # 100fps

        # Pitch argmax (skip bin 0) + median filter
        scale = fps / 50
        pitch_bins = pitch_merged[:, 1:].argmax(axis=1) + 1
        med_win = max(3, int(5 * scale) | 1)
        pitch_filtered = _median_filter_nonzero(pitch_bins, window=med_win)

        # ── Step 3: Combine — BP onsets + MERT pitch ──
        notes: List[NoteEvent] = []

        for bp_start, bp_end, bp_pitch, bp_amp, bp_bends in bp_notes:
            # Map BP note region to MERT frame indices
            start_frame = int(bp_start * fps)
            end_frame = int(bp_end * fps)
            start_frame = max(0, min(start_frame, len(pitch_filtered) - 1))
            end_frame = max(start_frame + 1, min(end_frame, len(pitch_filtered)))

            # MERT pitch vote in this region
            region_pitches = pitch_filtered[start_frame:end_frame]
            nonzero = region_pitches[region_pitches > 0]

            if len(nonzero) > 0:
                voted_pitch = int(np.median(nonzero))
                midi_pitch = voted_pitch + midi_offset

                # Confidence: check MERT softmax confidence in voted region
                region_probs = pitch_merged[start_frame:end_frame]
                max_probs = region_probs[:, 1:].max(axis=1)
                mert_conf = float(max_probs.mean())

                # Use MERT pitch if confident, otherwise keep BP pitch
                if mert_conf > 0.4:
                    final_pitch = midi_pitch
                else:
                    final_pitch = bp_pitch
            else:
                final_pitch = bp_pitch
                mert_conf = 0.0

            velocity = int(min(127, bp_amp * 127))
            notes.append(NoteEvent(
                start_time=bp_start,
                end_time=bp_end,
                pitch=final_pitch,
                velocity=max(1, velocity),
                confidence=max(bp_amp, mert_conf),
            ))

        # Merge short gaps
        notes = _merge_short_gaps(notes, min_gap=0.05)

        logger.info("Hybrid transcribe: %d notes (BP onsets + MERT pitch) in %.1fs",
                     len(notes), duration)

        return TranscriptionResult(
            notes=notes,
            raw_predictions={"pitch_probs": pitch_merged},
            stem_audio_path=audio_path,
            metadata={
                "instrument": "vocals",
                "model": "hybrid_bp_mert",
                "duration": duration,
                "n_notes": len(notes),
                "sample_rate": sr,
                "hop_length": hop_length,
            },
        )
