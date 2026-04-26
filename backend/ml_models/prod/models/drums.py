"""Drum transcriber: MERT-95M (frozen) + 2-layer Transformer + dual MLP heads.

Five classes: kick, snare, hihat, tom, cymbal.
MERT encoder outputs ~50Hz features which are linearly interpolated to 100Hz
before the Transformer encoder and prediction heads.


Optional deep-learning verifier path: set ``DRUM_VERIFIER_ENABLED=1`` in the
environment to route drum hit generation through
``backend.ml_models.prod.verifier.verifier_based_hits``. Defaults to off —
the original ``drum_onset_to_hits`` per-class peak-pick is preserved when the
flag is unset.
"""
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from ..features import load_audio
from .base import (
    BaseTranscriber,
    DrumHit,
    TranscriptionResult,
)
from ..note_utils import drum_onset_to_hits, merge_overlapping_chunks

logger = logging.getLogger(__name__)

DRUM_CLASSES = ["kick", "snare", "hihat", "tom", "cymbal"]

# ── Inference constants ────────────────────────────────────────────
_SAMPLE_RATE = 16_000
_FPS = 100  # MERT ~50Hz interpolated to 100Hz
_HOP_LENGTH = _SAMPLE_RATE // _FPS  # 160
_NUM_CLASSES = 5
_CHUNK_DURATION = 8.0  # seconds
_CHUNK_SAMPLES = int(_CHUNK_DURATION * _SAMPLE_RATE)  # 128 000
_HOP_SAMPLES = _CHUNK_SAMPLES // 2  # 50 % overlap


class DrumTranscriber(BaseTranscriber):
    """MERT-95M + 2-layer Transformer drum transcriber (5-class).

    MERT encoder is frozen and loaded fresh from HuggingFace at init.
    Only the Transformer, norms, positional encoding, and prediction heads
    are loaded from the training checkpoint.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config

        # Resolve hyperparameters from config
        encoder_name = (config.extra.get("mert_model", "m-a-p/MERT-v1-95M")
                        if config else "m-a-p/MERT-v1-95M")
        d_model = 768
        num_classes = config.num_classes if config else _NUM_CLASSES
        dropout = 0.15

        self.num_classes = num_classes

        # ── MERT encoder (frozen, loaded from HF) ─────────────────
        from transformers import AutoModel
        self.mert = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False

        # ── Post-encoder norms ─────────────────────────────────────
        self.mert_norm = nn.LayerNorm(d_model)
        self.mert_dropout = nn.Dropout(dropout)

        # ── Positional encoding (learnable, up to 2048 frames) ────
        self.pos_encoding = nn.Parameter(torch.randn(1, 2048, d_model) * 0.02)

        # ── 2-layer pre-norm Transformer ───────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=3072,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.final_norm = nn.LayerNorm(d_model)

        # ── Dual MLP heads (768 -> 384 -> 5) ──────────────────────
        self.frame_head = nn.Sequential(
            nn.Linear(d_model, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )
        self.onset_head = nn.Sequential(
            nn.Linear(d_model, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )

    # ── Forward ────────────────────────────────────────────────────

    def forward(
        self,
        waveform: torch.Tensor,
        target_frames: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass: MERT encode -> interpolate to 100Hz -> Transformer -> heads.

        Args:
            waveform: (B, T_samples) raw waveform at 16 kHz.
            target_frames: if given, interpolate MERT output to this many frames.
                           If None, computes from waveform duration at 100Hz.

        Returns:
            frame_logits: (B, T, 5) frame activation logits.
            onset_logits: (B, T, 5) onset activation logits.
        """
        if target_frames is None:
            duration = waveform.shape[1] / _SAMPLE_RATE
            target_frames = int(round(duration * _FPS))

        # MERT forward (frozen, fp32 — autocast disabled to avoid MERT dtype issues)
        with torch.autocast(device_type="cuda", enabled=False):
            mert_out = self.mert(waveform.float()).last_hidden_state  # (B, T_mert, 768)

        # Interpolate MERT ~50Hz to 100Hz
        x = mert_out.transpose(1, 2)  # (B, 768, T_mert)
        x = F.interpolate(x, size=target_frames, mode="linear", align_corners=False)
        x = x.transpose(1, 2)  # (B, T, 768)

        x = self.mert_norm(x)
        x = self.mert_dropout(x)

        # Add learnable positional encoding
        x = x + self.pos_encoding[:, :x.shape[1], :]

        # Transformer encoder
        x = self.transformer(x)
        x = self.final_norm(x)

        return self.frame_head(x), self.onset_head(x)

    # ── Weight loading ─────────────────────────────────────────────

    def load_weights(self, path: str, device: str = "cpu") -> None:
        """Load trained checkpoint (heads + transformer + norms only; MERT from HF).

        Handles legacy formats: ``model_state_dict``, ``model``, ``state_dict``,
        or bare state-dict.  Strips ``module.`` prefix from DataParallel
        checkpoints.  Filters out ``mert.*`` keys — the MERT encoder is loaded
        fresh from HuggingFace, not from the training checkpoint.
        """
        logger.info("Loading drum transcriber (MERT + Transformer) from %s ...", path)
        ckpt = torch.load(path, map_location=device, weights_only=False)

        # Resolve state dict from various checkpoint formats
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

        # Filter out MERT encoder keys (loaded fresh from HF, not from checkpoint)
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("mert.")}

        self.load_state_dict(state_dict, strict=False)
        self.to(device)
        self.eval()

        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        n_encoder = sum(p.numel() for p in self.mert.parameters()) / 1e6
        logger.info(
            "Drum transcriber loaded: %.1fM total params (%.1fM encoder, %.1fM heads)",
            n_params, n_encoder, n_params - n_encoder,
        )

        if "metrics" in ckpt:
            m = ckpt["metrics"]
            logger.info("  Onset F1 (macro): %.3f", m.get("onset_f1_macro", float("nan")))

    # ── Transcription ──────────────────────────────────────────────

    @torch.no_grad()
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """Full drum transcription pipeline.

        1. Load audio at 16 kHz mono.
        2. Chunk into 8 s windows with 50 % overlap.
        3. Run inference on each chunk -> sigmoid(onset), sigmoid(frame).
        4. Merge overlapping chunks via linear blending.
        5. Silence gate (skip quiet stems from Demucs bleed).
        6. Energy-based hit filter (reject ghost hits in quiet regions).
        7. Convert to DrumHits via per-class peak-pick + NMS.

        Returns:
            TranscriptionResult with ``hits`` populated.
        """
        device = next(self.parameters()).device

        # Load audio
        waveform = load_audio(audio_path, sr=_SAMPLE_RATE)
        duration = len(waveform) / _SAMPLE_RATE
        logger.info("Drum transcribe: %.2fs audio from %s", duration, audio_path)

        # Silence gate: skip if stem is too quiet (Demucs bleed on non-drum input)
        rms = float(np.sqrt(np.mean(waveform ** 2)))
        if rms < 0.005:
            logger.info("Drum stem too quiet (RMS=%.4f), skipping", rms)
            return TranscriptionResult(
                hits=[],
                raw_predictions={},
                stem_audio_path=audio_path,
                metadata={"instrument": "drums", "duration": duration,
                          "n_hits": 0, "skipped": "silent_stem"},
            )

        # Chunked inference
        target_frames = int(round(_CHUNK_DURATION * _FPS))  # 800 frames per 8s chunk

        all_onset_chunks: List[np.ndarray] = []
        all_frame_chunks: List[np.ndarray] = []
        n_chunks = max(1, int(np.ceil(len(waveform) / _HOP_SAMPLES)))

        for i in range(n_chunks):
            start = i * _HOP_SAMPLES
            end = min(start + _CHUNK_SAMPLES, len(waveform))
            chunk = waveform[start:end]

            # Zero-pad short chunks
            if len(chunk) < _CHUNK_SAMPLES:
                chunk = np.pad(chunk, (0, _CHUNK_SAMPLES - len(chunk)))

            chunk_tensor = torch.FloatTensor(chunk).unsqueeze(0).to(device)
            frame_logits, onset_logits = self.forward(
                chunk_tensor, target_frames=target_frames,
            )

            onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]  # (T, 5)
            frame_probs = torch.sigmoid(frame_logits).cpu().numpy()[0]  # (T, 5)

            all_onset_chunks.append(onset_probs)
            all_frame_chunks.append(frame_probs)

        # Determine chunk hop in frames (frames per chunk / 2 for 50 % overlap)
        if len(all_onset_chunks) > 0:
            frames_per_chunk = all_onset_chunks[0].shape[0]
            chunk_hop_frames = frames_per_chunk // 2
        else:
            chunk_hop_frames = 1

        # Merge overlapping chunks
        onset_merged = merge_overlapping_chunks(all_onset_chunks, chunk_hop_frames)
        frame_merged = merge_overlapping_chunks(all_frame_chunks, chunk_hop_frames)

        # Truncate to actual audio duration (zero-padded tails produce spurious detections)
        expected_frames = int(np.ceil(len(waveform) / _HOP_LENGTH))
        onset_merged = onset_merged[:expected_frames]
        frame_merged = frame_merged[:expected_frames]

        # Energy-based hit filter: suppress onsets in low-energy regions (Demucs bleed)
        n_out = onset_merged.shape[0]
        frame_energy = np.array([
            np.sqrt(np.mean(waveform[i * _HOP_LENGTH:(i + 1) * _HOP_LENGTH] ** 2))
            for i in range(min(n_out, len(waveform) // _HOP_LENGTH))
        ])
        if len(frame_energy) < n_out:
            frame_energy = np.pad(frame_energy, (0, n_out - len(frame_energy)))

        energy_gate = (frame_energy > 0.005).astype(np.float32)
        onset_merged = onset_merged * energy_gate[:, np.newaxis]

        hits = drum_onset_to_hits(
            onset_merged,
            hop_length=_HOP_LENGTH,
            sr=_SAMPLE_RATE,
            class_names=DRUM_CLASSES,
            per_class_thresholds={
                "kick": 0.50,
                "snare": 0.50,
                "hihat": 0.35,
                "tom": 0.48,
                "cymbal": 0.60,
            },
        )

        # Secondary energy filter + RMS-based velocity estimation
        # (Riley & Dixon, ISMIR 2024: MIDI velocity from loudness curve).
        # Per-class RMS floors: hihat uses 0.05 to reject the quiet intro FPs
        # that a lowered onset threshold admits; other classes keep the
        # original 0.01 floor since their thresholds already reject FPs.
        _RMS_FLOOR = {
            "kick": 0.01, "snare": 0.01,
            "hihat": 0.05,
            "tom": 0.01, "cymbal": 0.01,
        }
        filtered_hits: List[DrumHit] = []
        window_samples = int(0.05 * _SAMPLE_RATE)  # 50 ms around hit
        rms_values = []
        for h in hits:
            center = int(h.time * _SAMPLE_RATE)
            lo = max(0, center - window_samples // 2)
            hi = min(len(waveform), center + window_samples // 2)
            if hi > lo:
                hit_rms = float(np.sqrt(np.mean(waveform[lo:hi] ** 2)))
                if hit_rms >= _RMS_FLOOR.get(h.drum_class, 0.01):
                    filtered_hits.append(h)
                    rms_values.append(hit_rms)
        hits = filtered_hits

        # Convert RMS to MIDI velocity (0-127), normalized to peak.
        # Floor raised from 20→40 so quiet hits (hi-hats after the kick
        # dominates peak_rms) stay audible in velocity-sensitive VSTs.
        # Toms carry a per-class boost because their RMS sits below the kick/
        # snare peak in most mixes — without the boost they come out inaudible
        # on playback.
        _VELOCITY_BOOST = {"tom": 30}
        if rms_values:
            peak_rms = max(rms_values)
            for h, rms in zip(hits, rms_values):
                db = 20.0 * np.log10(rms / peak_rms + 1e-8)
                # Map -40dB..0dB to 40..127
                velocity = int(np.clip(40 + (db + 40) / 40 * 87, 40, 127))
                velocity = int(min(127, velocity + _VELOCITY_BOOST.get(h.drum_class, 0)))
                h.velocity = velocity

        # Per-class counts for metadata
        total_frames = onset_merged.shape[0]
        hits_per_class: Dict[str, int] = {}
        for cls in DRUM_CLASSES:
            hits_per_class[cls] = sum(1 for h in hits if h.drum_class == cls)

        logger.info("Detected %d drum hits in %d frames", len(hits), total_frames)
        for cls, count in hits_per_class.items():
            if count > 0:
                logger.info("  %s: %d", cls, count)

        return TranscriptionResult(
            hits=hits,
            raw_predictions={
                "onset_probs": onset_merged,
                "frame_probs": frame_merged,
            },
            stem_audio_path=audio_path,
            metadata={
                "instrument": "drums",
                "model": "drums_mert",
                "n_classes": self.num_classes,
                "class_names": DRUM_CLASSES,
                "n_frames": total_frames,
                "duration": duration,
                "n_hits": len(hits),
                "n_chunks": n_chunks,
                "hits_per_class": hits_per_class,
                "sample_rate": _SAMPLE_RATE,
                "hop_length": _HOP_LENGTH,
                "fps": _FPS,
            },
        )
