"""Bass transcriber: onset detector + CQT pitch model.

v7 provides pitch classification (41 classes, CQT Conv2d + BiGRU, 2.17M params).
Onset detection uses IOB2 at 172fps.
Combined onsets + pitch yields note-level transcription.
Falls back to Spotify Basic Pitch if weights are not available.

Monophonic bass transcription. MIDI range 28-67 (E1-G4).
"""
import logging
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path

from ..config import ModelConfig
from ..features import load_audio, compute_hcqt, compute_mel_bass_onset
from .base import (
    BaseTranscriber,
    NoteEvent,
    TranscriptionResult,
)
from ..note_utils import (
    monophonic_decode_from_onsets,
    merge_overlapping_chunks,
    iob2_to_onset_times,
)

logger = logging.getLogger(__name__)

# ── Inference constants ────────────────────────────────────────────
_HCQT_SR = 22_050
_HOP_LENGTH = 256  # HCQT hop at 22050 Hz → ~86 fps
_FPS = _HCQT_SR / _HOP_LENGTH  # 86.13 fps

_MIDI_LOW = 28
_MIDI_HIGH = 67
_N_MIDI_BINS = _MIDI_HIGH - _MIDI_LOW + 1  # 40 pitches (inclusive), class 0=silence → 41 total

# HCQT parameters
_HCQT_FMIN = 41.2
_HCQT_N_BINS = 72
_HCQT_HARMONICS = (1, 2, 3)

# onset detector parameters
_ONSET_HOP = 128  # → 172.27 fps at 22050 Hz
_ONSET_FPS = _HCQT_SR / _ONSET_HOP
_ONSET_N_MELS = 128
_ONSET_FMIN = 30.0
_ONSET_FMAX = 4000.0
_ONSET_B_THRESHOLD = 0.6
_ONSET_MIN_SEP_MS = 50.0
_ONSET_CHUNK_SEC = 10.0
_ONSET_CHUNK_OVERLAP = 0.5

# v7 CQT pitch model constants
_V7_SEQ_LEN = 800  # frames per chunk
_V7_SEQ_HOP = 400  # 50% overlap


# ── v7 CQT Pitch Model ──────────────────────────────────────────

class _ConvBlock(nn.Module):
    """Conv2d -> BatchNorm -> GELU -> optional MaxPool(freq-only)."""
    def __init__(self, in_ch: int, out_ch: int, pool_freq: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d((1, 2)) if pool_freq else None

    def forward(self, x):
        x = F.gelu(self.bn(self.conv(x)))
        if self.pool is not None:
            x = self.pool(x)
        return x


class CQTPitchModel(nn.Module):
    """CQT-based bass pitch tracker (v7). 2.17M params.

    HCQT [B, 3, T, 72] -> Conv2d encoder -> BiGRU -> Linear(41).
    """
    def __init__(self, n_harmonics=3, n_bins=72, hidden_dim=256,
                 gru_layers=2, gru_hidden=128, n_classes=41, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            _ConvBlock(n_harmonics, 32),
            _ConvBlock(32, 64, pool_freq=True),   # 72 -> 36
            _ConvBlock(64, 128),
            _ConvBlock(128, hidden_dim, pool_freq=True),  # 36 -> 18
        )
        freq_out = n_bins // 4  # 72 / 4 = 18
        self.proj = nn.Linear(hidden_dim * freq_out, hidden_dim)
        self.gru = nn.GRU(hidden_dim, gru_hidden, num_layers=gru_layers,
                          batch_first=True, bidirectional=True, dropout=dropout if gru_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(gru_hidden * 2, n_classes)

    def forward(self, hcqt):
        # hcqt: [B, H, T, Freq]
        x = self.encoder(hcqt)          # [B, 256, T, 18]
        B, C, T, Freq = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * Freq)  # [B, T, 256*18]
        x = F.gelu(self.proj(x))        # [B, T, 256]
        x, _ = self.gru(x)              # [B, T, 256]
        x = self.dropout(x)
        return self.head(x)             # [B, T, 41]


# ── pYIN pitch detection for onset regions ───────────────────────

def _pyin_pitch_from_onsets(
    onset_times: List[float],
    audio: np.ndarray,
    sr: int,
    midi_low: int = 28,
    midi_high: int = 67,
    min_duration: float = 0.05,
) -> List[NoteEvent]:
    """Assign pitch using pYIN on the bass stem for each onset region."""
    import librosa

    if len(onset_times) == 0:
        return []

    fmin = 440.0 * (2.0 ** ((midi_low - 69) / 12.0))
    fmax = 440.0 * (2.0 ** ((midi_high - 69) / 12.0))
    duration = len(audio) / sr

    notes: List[NoteEvent] = []
    for i, onset in enumerate(onset_times):
        if i + 1 < len(onset_times):
            offset = onset_times[i + 1]
        else:
            offset = duration

        if offset - onset < min_duration:
            continue

        start_s = int(onset * sr)
        end_s = min(int(offset * sr), len(audio))
        segment = audio[start_s:end_s]

        if len(segment) < 1024:
            continue

        try:
            f0, voiced, _ = librosa.pyin(
                segment, fmin=fmin, fmax=fmax, sr=sr,
                frame_length=2048, hop_length=256,
            )
            voiced_f0 = f0[voiced & np.isfinite(f0)]
            voiced_ratio = float(voiced.sum() / max(len(voiced), 1))

            if len(voiced_f0) > 0 and voiced_ratio >= 0.3:
                median_f0 = float(np.median(voiced_f0))
                midi_pitch = int(round(69 + 12 * np.log2(median_f0 / 440.0)))
                midi_pitch = max(midi_low, min(midi_high, midi_pitch))
                notes.append(NoteEvent(
                    start_time=onset,
                    end_time=offset,
                    pitch=midi_pitch,
                    velocity=int(min(127, voiced_ratio * 127)),
                    confidence=voiced_ratio,
                ))
        except Exception:
            pass

    logger.info("  pYIN pitch: %d notes from %d onsets", len(notes), len(onset_times))
    return notes


# ── Onset model ──────────────────────────────────────────────


class _ResBlock(nn.Module):
    """Residual block with two dilated Conv1d layers."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(self.bn2(self.conv2(out)))
        return F.gelu(out + residual)


class OnsetResNet(nn.Module):
    """ResNet CNN for IOB2 onset detection. ~1.4M params.

    Input: (B, T, 128) mel frames at 172fps.
    Output: (B, T, 3) IOB2 logits (O=0, I=1, B=2).
    """

    def __init__(self, n_mels: int = 128, hidden: int = 256, num_classes: int = 3, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Conv1d(n_mels, hidden, kernel_size=7, padding=3)
        self.stem_bn = nn.BatchNorm1d(hidden)
        self.blocks = nn.Sequential(
            _ResBlock(hidden, kernel_size=3, dilation=1, dropout=dropout),
            _ResBlock(hidden, kernel_size=3, dilation=2, dropout=dropout),
            _ResBlock(hidden, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)  # (B, N_MELS, T)
        x = F.gelu(self.stem_bn(self.stem(x)))
        x = self.blocks(x)
        x = x.transpose(1, 2)  # (B, T, hidden)
        return self.head(x)     # (B, T, 3)


# ── Main model ─────────────────────────────────────────────────────


class BassTranscriber(BaseTranscriber):
    """Bass transcriber: onset detector + CQT pitch model, Basic Pitch fallback."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config
        self.onset_model: Optional[OnsetResNet] = None
        self.pitch_model: Optional[CQTPitchModel] = None
        self._device = "cpu"

    # ── Weight loading ─────────────────────────────────────────────

    def load_weights(self, path: str, device: str = "cpu") -> None:
        """Load onset and pitch models.

        Args:
            path: Path to any weight file in the weights directory.
                  Used to derive the parent directory for finding all bass weights.
            device: Target device.
        """
        self._device = device
        weights_dir = Path(path).parent

        # ── Load onset model ──
        onset_file = "bass_onset.pt"
        if self.config and self.config.extra.get("onset_weights_file"):
            onset_file = self.config.extra["onset_weights_file"]
        onset_path = weights_dir / onset_file

        if onset_path.exists():
            self.onset_model = OnsetResNet(n_mels=_ONSET_N_MELS, hidden=256, num_classes=3)
            onset_ckpt = torch.load(str(onset_path), map_location=device, weights_only=False)
            onset_state = (
                onset_ckpt.get("model_state_dict")
                or onset_ckpt.get("model")
                or onset_ckpt
            )
            self.onset_model.load_state_dict(onset_state)
            self.onset_model.eval().to(device)
            n_onset = sum(p.numel() for p in self.onset_model.parameters()) / 1e6
            logger.info("Bass onset loaded: %.1fM params", n_onset)
        else:
            logger.warning("Bass onset not found at %s — will use Basic Pitch fallback", onset_path)

        # ── Load v7 CQT pitch model ──
        v7_path = weights_dir / "bass_pitch.pt"
        if v7_path.exists():
            self.pitch_model = CQTPitchModel()
            v7_ckpt = torch.load(str(v7_path), map_location=device, weights_only=False)
            v7_state = (
                v7_ckpt.get("model_state_dict")
                or v7_ckpt.get("model")
                or v7_ckpt
            )
            self.pitch_model.load_state_dict(v7_state)
            self.pitch_model.eval().to(device)
            n_params = sum(p.numel() for p in self.pitch_model.parameters()) / 1e6
            logger.info("Bass pitch (CQT) loaded: %.1fM params", n_params)
        else:
            logger.warning("Bass pitch v7 not found at %s — will use pYIN fallback", v7_path)

        if self.onset_model is None and self.pitch_model is None:
            logger.info("No bass model weights found — Basic Pitch will be used as fallback")

    # ── Transcription ──────────────────────────────────────────────

    @torch.no_grad()
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """Full bass transcription pipeline.

        Primary: onset detection + CQT pitch classification.
        Fallback: Spotify Basic Pitch if weights are unavailable.
        """
        wav_22k = load_audio(audio_path, sr=_HCQT_SR)
        duration = len(wav_22k) / _HCQT_SR
        logger.info("Bass transcribe: %.2fs audio from %s", duration, audio_path)

        # Silence gate: skip if stem is too quiet (Demucs bleed on non-bass input)
        rms = float(np.sqrt(np.mean(wav_22k ** 2)))
        if rms < 0.005:
            logger.info("Bass stem too quiet (RMS=%.4f), skipping", rms)
            return TranscriptionResult(
                notes=[],
                raw_predictions={},
                stem_audio_path=audio_path,
                metadata={"instrument": "bass", "duration": duration,
                           "n_notes": 0, "skipped": "silent_stem"},
            )

        onset_source = "basic_pitch"

        if self.onset_model is not None:
            # ── Primary path: onset detection ──
            device = next(self.onset_model.parameters()).device
            onset_times = self._detect_onsets(wav_22k, device)

            if self.pitch_model is not None:
                # v7: CQT pitch classification
                hcqt_full = compute_hcqt(
                    wav_22k, sr=_HCQT_SR, hop_length=_HOP_LENGTH,
                    fmin=_HCQT_FMIN, n_bins=_HCQT_N_BINS, harmonics=_HCQT_HARMONICS,
                )
                v7_logits = self._predict_pitch(hcqt_full, device, wav_22k=wav_22k)
                notes = monophonic_decode_from_onsets(
                    onset_times=onset_times,
                    frame_logits=v7_logits,
                    hop_length=_HOP_LENGTH,
                    sr=_HCQT_SR,
                    midi_offset=_MIDI_LOW,
                    min_duration=0.08,
                )
                _raw_preds = {"v7_logits": v7_logits, "v7_fps": _FPS}
                onset_source = "cqt_pitch"
            else:
                # Fallback: pYIN pitch on the audio stem
                notes = _pyin_pitch_from_onsets(
                    onset_times=onset_times,
                    audio=wav_22k,
                    sr=_HCQT_SR,
                    midi_low=_MIDI_LOW,
                    midi_high=_MIDI_HIGH,
                    min_duration=0.08,
                )
                onset_source = "onset+pyin"
        else:
            # ── Fallback: Basic Pitch ──
            notes = self._basic_pitch_fallback(audio_path)
            onset_source = "basic_pitch"

        # Energy-based confidence filter: reject notes in silent regions
        filtered = []
        for n in notes:
            start_s = int(n.start_time * _HCQT_SR)
            end_s = min(int(n.end_time * _HCQT_SR), len(wav_22k))
            if end_s > start_s:
                note_rms = float(np.sqrt(np.mean(wav_22k[start_s:end_s] ** 2)))
                if note_rms >= 0.01:
                    filtered.append(n)
        notes = filtered

        # Demo: drop every bass note one octave lower (−12 semitones)
        shifted = []
        for n in notes:
            new_pitch = max(0, n.pitch - 12)
            shifted.append(NoteEvent(
                start_time=n.start_time,
                end_time=n.end_time,
                pitch=new_pitch,
                velocity=n.velocity,
                confidence=n.confidence,
            ))
        notes = shifted

        logger.info("Detected %d bass notes (onset: %s)", len(notes), onset_source)

        return TranscriptionResult(
            notes=notes,
            raw_predictions=locals().get('_raw_preds', {}),
            stem_audio_path=audio_path,
            metadata={
                "instrument": "bass",
                "model": f"bass_{onset_source}",
                "onset_model": onset_source,
                "midi_range": (_MIDI_LOW, _MIDI_HIGH),
                "duration": duration,
                "n_notes": len(notes),
                "fps": _FPS,
            },
        )

    @torch.no_grad()
    def _detect_onsets(self, wav_22k: np.ndarray, device: torch.device) -> List[float]:
        """Run onset detector: mel → OnsetResNet → IOB2 → onset times."""
        mel_db = compute_mel_bass_onset(
            wav_22k, sr=_HCQT_SR, hop_length=_ONSET_HOP,
            n_mels=_ONSET_N_MELS, fmin=_ONSET_FMIN, fmax=_ONSET_FMAX,
        )  # (n_mels, T)
        total_frames = mel_db.shape[1]

        # Chunked inference with center-crop stitching (matches training)
        chunk_frames = int(_ONSET_CHUNK_SEC * _ONSET_FPS)
        hop_frames = int(chunk_frames * (1 - _ONSET_CHUNK_OVERLAP))
        border = (chunk_frames - hop_frames) // 2

        all_logits = np.zeros((total_frames, 3), dtype=np.float32)

        for start in range(0, total_frames, hop_frames):
            end = min(start + chunk_frames, total_frames)
            chunk = mel_db[:, start:end]
            if chunk.shape[1] < chunk_frames:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_frames - chunk.shape[1])))

            x = torch.from_numpy(chunk.T).float().unsqueeze(0).to(device)  # (1, T, 128)
            logits = self.onset_model(x).cpu().numpy()[0]  # (T, 3)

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

        # Read thresholds from config or use defaults
        b_thresh = _ONSET_B_THRESHOLD
        min_sep = _ONSET_MIN_SEP_MS
        if self.config and self.config.extra:
            b_thresh = self.config.extra.get("onset_b_threshold", b_thresh)
            min_sep = self.config.extra.get("onset_min_separation_ms", min_sep)

        return iob2_to_onset_times(
            logits, fps=_ONSET_FPS,
            b_threshold=b_thresh,
            min_separation_ms=min_sep,
        )

    @torch.no_grad()
    def _predict_pitch(self, hcqt_full: np.ndarray, device: torch.device,
                          wav_22k: np.ndarray = None) -> np.ndarray:
        """Run v7 CQT pitch model on HCQT, return frame logits (T, 41).

        If wav_22k is provided, recompute HCQT with peak normalization
        to match Slakh training amplitude distribution.
        """
        if wav_22k is not None:
            peak = np.max(np.abs(wav_22k))
            if peak > 0.2:
                wav_norm = wav_22k * (0.1 / peak)
            else:
                wav_norm = wav_22k
            hcqt_full = compute_hcqt(
                wav_norm, sr=_HCQT_SR, hop_length=_HOP_LENGTH,
                fmin=_HCQT_FMIN, n_bins=_HCQT_N_BINS, harmonics=_HCQT_HARMONICS,
            )
        T_total = hcqt_full.shape[1]
        chunks = []

        for i in range(max(1, int(np.ceil(T_total / _V7_SEQ_HOP)))):
            s = i * _V7_SEQ_HOP
            e = min(s + _V7_SEQ_LEN, T_total)
            c = hcqt_full[:, s:e, :]
            T_c = c.shape[1]
            if T_c < _V7_SEQ_LEN:
                c = np.pad(c, ((0, 0), (0, _V7_SEQ_LEN - T_c), (0, 0)))
            t = torch.FloatTensor(c).unsqueeze(0).to(device)
            logits = self.pitch_model(t).cpu().numpy()[0][:T_c]
            chunks.append(logits)

        # Merge with averaging
        merged = np.zeros((T_total, 41), dtype=np.float32)
        counts = np.zeros(T_total, dtype=np.float32)
        for i, c in enumerate(chunks):
            s = i * _V7_SEQ_HOP
            e = min(s + len(c), T_total)
            merged[s:e] += c[:e - s]
            counts[s:e] += 1
        return merged / np.maximum(counts, 1)[:, None]

    def _basic_pitch_fallback(self, audio_path: str) -> List[NoteEvent]:
        """Fallback: use Spotify Basic Pitch for bass transcription."""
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

            _, _, bp_notes = bp_predict(
                audio_path, str(onnx_path),
                onset_threshold=0.5,
                frame_threshold=0.3,
                minimum_note_length=58.0,
            )
        except Exception as e:
            logger.error("Basic Pitch fallback failed: %s", e)
            return []

        if not bp_notes:
            logger.info("Basic Pitch found 0 bass notes")
            return []

        # Filter to bass MIDI range and convert to NoteEvent
        # Basic Pitch returns tuples: (start, end, pitch, amplitude, pitch_bends)
        notes = []
        for note in bp_notes:
            if hasattr(note, "pitch"):
                start, end, pitch = note.start, note.end, note.pitch
                amp = getattr(note, "amplitude", 0.5)
            elif isinstance(note, (tuple, list)) and len(note) >= 3:
                start, end, pitch = note[0], note[1], int(note[2])
                amp = note[3] if len(note) >= 4 else 0.5
            else:
                continue
            if _MIDI_LOW <= pitch <= _MIDI_HIGH:
                notes.append(NoteEvent(
                    start_time=start,
                    end_time=end,
                    pitch=pitch,
                    velocity=int(min(127, max(1, int(amp * 127)))),
                    confidence=float(amp),
                ))

        logger.info("Basic Pitch bass fallback: %d notes (filtered to MIDI %d-%d)",
                     len(notes), _MIDI_LOW, _MIDI_HIGH)
        return notes
