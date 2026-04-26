"""Chord transcriber: BTC (Bi-directional Transformer for Chords).

Pipeline:
    1. Load audio at 22050 Hz.
    2. Compute CQT (144 bins, 24 bins/octave, hop=2048) → log magnitude.
    3. Z-normalize with pretrained mean/std.
    4. Run BTC Transformer (8-layer, 128d, 4-head) → frame-level chord predictions.
    5. Merge consecutive same-chord frames into ChordSegments.

Uses pretrained BTC weights (jayg996/BTC-ISMIR19, 83.1% WCSR).
25-class vocabulary: 12 major + 12 minor + N.
"""
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from ..config import ModelConfig
from ..features import load_audio
from .base import (
    BaseTranscriber,
    ChordSegment,
    TranscriptionResult,
)

logger = logging.getLogger(__name__)

# ── BTC 170-class vocabulary ──────────────────────────────────────────
_ROOTS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
_QUALITIES_170 = ['min', 'maj', 'dim', 'aug', 'min6', 'maj6', 'min7',
                  'minmaj7', 'maj7', '7', 'dim7', 'hdim7', 'sus2', 'sus4']

# Build full 170-class index → chord label mapping
# BTC already distinguishes all 170 qualities — USE them, don't collapse.
# Previous 170→37 collapse destroyed min7/maj7/dim7 info (Sevenths: 71.8% → garbage).
_IDX170_TO_LABEL = []
for _ri, _r in enumerate(_ROOTS):
    for _q in _QUALITIES_170:
        _IDX170_TO_LABEL.append(f'{_r}:{_q}')
_IDX170_TO_LABEL.append('X')   # 168
_IDX170_TO_LABEL.append('N')   # 169

# FYP display scope: only show maj, min, dom7. Everything else → N (hidden).
# BTC predicts 170 classes internally for accuracy, but we only committed to
# majmin7 in the FYP waterfall scope.
_QUALITY_TO_DISPLAY = {
    'maj': 'maj', 'min': 'min', '7': '7',          # FYP scope — shown
    'maj7': 'maj', 'maj6': 'maj', 'aug': 'maj',     # collapse to maj
    'sus2': 'maj', 'sus4': 'maj',                    # collapse to maj
    'min6': 'min', 'minmaj7': 'min',                 # collapse to min
    'min7': None, 'dim': None, 'dim7': None,         # → N (hide)
    'hdim7': None,                                   # → N (hide)
}

# CQT parameters matching BTC exactly
_BTC_SR = 22050
_BTC_HOP = 512  # must match training CQT (~43fps, not 2048 which gives ~11fps)
_BTC_N_BINS = 144
_BTC_BINS_PER_OCTAVE = 24
_BTC_TIMESTEP = 108  # frames per chunk
_BTC_FPS = _BTC_SR / _BTC_HOP  # ~10.77 fps

_MIN_SEGMENT_DURATION = 0.1  # seconds
_TTA_SHIFTS = [-2, -1, 0, 1, 2]  # semitone shifts for test-time augmentation
_BINS_PER_SEMITONE = _BTC_BINS_PER_OCTAVE // 12  # 2 bins per semitone


def _compute_cqt(audio: np.ndarray, sr: int = _BTC_SR) -> np.ndarray:
    """Compute log-magnitude CQT matching BTC's expected input."""
    import librosa

    if sr != _BTC_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=_BTC_SR)

    # BTC processes in 10s chunks to avoid memory issues
    chunk_len = int(_BTC_SR * 10.0)
    chunks = []
    for start in range(0, len(audio), chunk_len):
        end = min(start + chunk_len, len(audio))
        chunk = audio[start:end]
        if len(chunk) < _BTC_SR:  # skip < 1s
            # Pad short final chunk
            chunk = np.pad(chunk, (0, _BTC_SR - len(chunk)))
        cqt = librosa.cqt(
            chunk, sr=_BTC_SR,
            n_bins=_BTC_N_BINS,
            bins_per_octave=_BTC_BINS_PER_OCTAVE,
            hop_length=_BTC_HOP,
        )
        chunks.append(cqt)

    feature = np.concatenate(chunks, axis=1)
    feature = np.log(np.abs(feature) + 1e-6)
    return feature.T  # (T, 144)


class ChordTranscriber(BaseTranscriber):
    """BTC-based chord transcriber with pretrained weights."""

    def __init__(self, config: ModelConfig = None, **kwargs):
        super().__init__()
        self.config = config
        self.num_classes = 170
        self.model = None
        self._mean = 0.0
        self._std = 1.0
        self._device = "cpu"

    def load_weights(self, path: str, device: str = "cpu") -> None:
        """Load BTC 170-class pretrained checkpoint."""
        from ..btc.btc_model import BTC_model

        self._device = device

        # BTC config for 170-class large vocab
        config = {
            'feature_size': _BTC_N_BINS,
            'timestep': _BTC_TIMESTEP,
            'num_chords': 170,
            'input_dropout': 0.2,
            'layer_dropout': 0.2,
            'attention_dropout': 0.2,
            'relu_dropout': 0.2,
            'num_layers': 8,
            'num_heads': 4,
            'hidden_size': 128,
            'total_key_depth': 128,
            'total_value_depth': 128,
            'filter_size': 128,
            'loss': 'ce',
            'probs_out': True,  # return logits, not argmax
        }

        self.model = BTC_model(config=config)

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        self._mean = checkpoint['mean']
        self._std = checkpoint['std']
        self.model.load_state_dict(checkpoint['model'])
        self.model.to(device)
        self.model.eval()
        logger.info("BTC chord model loaded from %s (mean=%.4f, std=%.4f)",
                     path, self._mean, self._std)

    @property
    def device(self):
        return self._device

    def parameters(self):
        if self.model is not None:
            return self.model.parameters()
        return iter([])

    @staticmethod
    def _display_label(idx170_label: str) -> Optional[str]:
        """Map 170-class label to FYP display label (maj/min/7 only).

        Returns chord string like 'C:maj' or None to hide.
        """
        if idx170_label in ('N', 'X'):
            return None
        if ':' not in idx170_label:
            return None
        root, quality = idx170_label.split(':', 1)
        display_q = _QUALITY_TO_DISPLAY.get(quality)
        if display_q is None:
            return None  # hide (min7, dim, dim7, hdim7)
        return f'{root}:{display_q}'

    @staticmethod
    def _labels_to_segments_170(
        labels: np.ndarray,
        fps: float,
        min_duration: float = _MIN_SEGMENT_DURATION,
    ) -> List[ChordSegment]:
        """Convert 170-class frame labels to display ChordSegments.

        Uses full 170-class BTC predictions internally, then collapses
        to FYP display scope (maj/min/7). Qualities outside scope → skipped.
        """
        segments = []
        if len(labels) == 0:
            return segments

        # First pass: map each frame to display label (or None)
        display_labels = []
        for idx in labels:
            raw = _IDX170_TO_LABEL[int(idx)]
            display_labels.append(ChordTranscriber._display_label(raw))

        # Second pass: merge consecutive same-label frames into segments
        prev_label = display_labels[0]
        start_frame = 0

        for i in range(1, len(display_labels)):
            cur_label = display_labels[i]
            if cur_label != prev_label:
                if prev_label is not None:
                    segments.append(ChordSegment(
                        start_time=start_frame / fps,
                        end_time=i / fps,
                        label=prev_label,
                        confidence=1.0,
                    ))
                start_frame = i
                prev_label = cur_label

        # Final segment
        if prev_label is not None:
            segments.append(ChordSegment(
                start_time=start_frame / fps,
                end_time=len(labels) / fps,
                label=prev_label,
                confidence=1.0,
            ))

        # Merge short segments into previous
        if min_duration > 0 and len(segments) > 1:
            merged = [segments[0]]
            for seg in segments[1:]:
                dur = seg.end_time - seg.start_time
                if dur < min_duration:
                    merged[-1] = ChordSegment(
                        start_time=merged[-1].start_time,
                        end_time=seg.end_time,
                        label=merged[-1].label,
                        confidence=merged[-1].confidence,
                    )
                else:
                    merged.append(seg)
            segments = merged

        return segments

    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """Full BTC chord transcription pipeline."""
        waveform = load_audio(audio_path, sr=_BTC_SR)
        duration = len(waveform) / _BTC_SR
        logger.info("Chord (BTC) transcribe: %.2fs audio from %s", duration, audio_path)

        # Silence gate
        rms = float(np.sqrt(np.mean(waveform ** 2)))
        if rms < 0.005:
            logger.info("Chord stem too quiet (RMS=%.4f), skipping", rms)
            return TranscriptionResult(
                chords=[],
                raw_predictions={},
                stem_audio_path=audio_path,
                metadata={"instrument": "chords", "duration": duration,
                          "n_segments": 0, "skipped": "silent_stem"},
            )

        # Step 1: Compute CQT
        feature = _compute_cqt(waveform)  # (T, 144)
        logger.info("CQT: %d frames at %.1f fps", feature.shape[0], _BTC_FPS)

        # Step 2-4: TTA on full 170-class — NO collapse
        # BTC already distinguishes all 170 qualities including min7/maj7/dim7.
        # Previous 170→37 collapse destroyed seventh chord info.
        raw_feature = feature
        T = feature.shape[0]
        probs_170_accum = np.zeros((T, 170), dtype=np.float32)

        for shift in _TTA_SHIFTS:
            if shift == 0:
                shifted = raw_feature
            else:
                bin_shift = shift * _BINS_PER_SEMITONE
                shifted = np.roll(raw_feature, bin_shift, axis=1)
                if bin_shift > 0:
                    shifted[:, :bin_shift] = 0
                else:
                    shifted[:, bin_shift:] = 0

            # Z-normalize
            normed = (shifted - self._mean) / self._std

            # Pad to multiple of timestep
            n_timestep = _BTC_TIMESTEP
            num_pad = n_timestep - (normed.shape[0] % n_timestep)
            if num_pad < n_timestep:
                normed = np.pad(normed, ((0, num_pad), (0, 0)), mode="constant")
            num_chunks = normed.shape[0] // n_timestep

            # Run BTC
            all_logits = []
            with torch.no_grad():
                feat_t = torch.tensor(normed, dtype=torch.float32).unsqueeze(0).to(self._device)
                for t in range(num_chunks):
                    chunk = feat_t[:, n_timestep * t:n_timestep * (t + 1), :]
                    self_attn_output, _ = self.model.self_attn_layers(chunk)
                    logits_170 = self.model.output_layer(self_attn_output)
                    all_logits.append(logits_170.squeeze(0).cpu())

            logits_all = torch.cat(all_logits, dim=0)[:T]
            probs_170 = torch.softmax(logits_all, dim=-1).numpy()

            # Transpose 170-class predictions back by shifting root indices
            if shift != 0:
                unshifted = np.zeros_like(probs_170)
                # 170 layout: 12 roots × 14 qualities + X(168) + N(169)
                for src_root in range(12):
                    dst_root = (src_root - shift) % 12
                    for q in range(14):
                        src_idx = src_root * 14 + q
                        dst_idx = dst_root * 14 + q
                        unshifted[:, dst_idx] += probs_170[:, src_idx]
                unshifted[:, 168] = probs_170[:, 168]  # X stays
                unshifted[:, 169] = probs_170[:, 169]  # N stays
                probs_170 = unshifted

            probs_170_accum += probs_170

        probs_170 = probs_170_accum / len(_TTA_SHIFTS)
        logger.info("TTA: averaged %d shifts %s", len(_TTA_SHIFTS), _TTA_SHIFTS)

        # Step 5: Argmax on full 170-class
        pred_labels_170 = probs_170.argmax(axis=-1)

        # Step 6: Convert to segments using 170-class labels
        chords = self._labels_to_segments_170(pred_labels_170, _BTC_FPS)

        chord_counts = {}
        for seg in chords:
            chord_counts[seg.label] = chord_counts.get(seg.label, 0) + 1

        logger.info("BTC detected %d chord segments", len(chords))
        for label, count in sorted(chord_counts.items(), key=lambda x: -x[1])[:5]:
            logger.info("  %s: %d", label, count)

        return TranscriptionResult(
            chords=chords,
            raw_predictions={},
            stem_audio_path=audio_path,
            metadata={
                "instrument": "chords",
                "model": "btc_170",
                "n_classes": 170,
                "vocab_source": "BTC 170-class direct (no collapse) + TTA 5-shift",
                "tta_shifts": _TTA_SHIFTS,
                "n_frames": T,
                "duration": duration,
                "n_segments": len(chords),
                "btc_fps": _BTC_FPS,
                "chord_counts": chord_counts,
            },
        )
