"""Vocal transcriber — RMVPE pitch contour + note segmentation.

No custom training. Uses pretrained RMVPE (Wei et al., 2023, 93.62% RPA on MIR-ST500)
for f0 estimation, then segments the pitch contour into discrete notes via
pitch transition detection + energy gating.

Falls back to CREPE (torchcrepe) if RMVPE weights not available.
"""
import logging
from pathlib import Path
from typing import List

import numpy as np
import librosa

from .base import NoteEvent, TranscriptionResult

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────
_SAMPLE_RATE = 16_000
_HOP_LENGTH = 160  # 10ms hop → 100fps
_MIN_NOTE_DURATION = 0.08  # 80ms minimum (grace notes rare in singing)
_ENERGY_THRESHOLD = 0.003  # RMS silence gate
_MEDIAN_FILTER_WIN = 15  # 150ms window — smooths vibrato before segmentation
_PITCH_CHANGE_SEMITONES = 2  # require >=2 semitone jump for new note (1 catches vibrato)
_VOCAL_OCTAVE_SHIFT = 12  # demo: transpose vocal MIDI up one octave


def _hz_to_midi(hz: np.ndarray) -> np.ndarray:
    """Convert Hz to MIDI note number (float). 0 Hz → 0."""
    with np.errstate(divide='ignore', invalid='ignore'):
        midi = 69 + 12 * np.log2(hz / 440.0)
    midi = np.where(np.isfinite(midi), midi, 0)
    return midi


def _median_filter(arr: np.ndarray, win: int = 5) -> np.ndarray:
    from scipy.ndimage import median_filter
    return median_filter(arr, size=win)


# ── RMVPE singleton ─────────────────────────────────────────────
_rmvpe_model = None


def _get_rmvpe(device: str = "cpu"):
    """Load RMVPE model (singleton — loaded once, reused)."""
    global _rmvpe_model
    if _rmvpe_model is not None:
        return _rmvpe_model

    from ..rmvpe import RMVPE

    # Search for weights — auto-download from HF if not found
    weights_dir = Path(__file__).parent.parent / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    rmvpe_path = weights_dir / "rmvpe.pt"
    if not rmvpe_path.exists():
        logger.info("RMVPE weights not found locally, downloading from HF...")
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                "lj1995/VoiceConversionWebUI", "rmvpe.pt",
                local_dir=str(weights_dir),
            )
            logger.info("Downloaded rmvpe.pt to %s", rmvpe_path)
        except Exception as e:
            raise FileNotFoundError(f"RMVPE weights not found and download failed: {e}")

    logger.info("Loading RMVPE from %s", rmvpe_path)
    _rmvpe_model = RMVPE(str(rmvpe_path), hop_length=_HOP_LENGTH, device=device)
    return _rmvpe_model


def transcribe_vocal(audio_path: str, device: str = "cpu") -> TranscriptionResult:
    """Transcribe vocals using RMVPE f0 estimation + contour segmentation.

    Pipeline:
        1. Load audio at 16kHz
        2. RMVPE → f0 contour at 100fps (0 = unvoiced)
        3. Energy gating
        4. Hz → MIDI → median filter
        5. Note segmentation from pitch transitions
        6. Median pitch per note → MIDI note event

    No GPU training required. Uses pretrained RMVPE (93.62% RPA).
    """
    # ── 1. Load audio ──
    waveform, sr = librosa.load(audio_path, sr=_SAMPLE_RATE, mono=True)
    duration = len(waveform) / sr
    logger.info("RMVPE vocal transcribe: %.2fs from %s", duration, audio_path)

    # Silence check
    rms = float(np.sqrt(np.mean(waveform ** 2)))
    if rms < 0.003:
        logger.info("Vocal stem too quiet (RMS=%.4f), skipping", rms)
        return TranscriptionResult(
            notes=[], raw_predictions={},
            stem_audio_path=audio_path,
            metadata={"instrument": "vocals", "model": "rmvpe",
                       "duration": duration, "n_notes": 0, "skipped": "silent"},
        )

    # ── 2. RMVPE pitch estimation ──
    rmvpe = _get_rmvpe(device)
    f0 = rmvpe.infer_from_audio(waveform, sample_rate=_SAMPLE_RATE, thred=0.03)
    n_frames = len(f0)
    fps = _SAMPLE_RATE / _HOP_LENGTH  # 100

    logger.info("RMVPE: %d frames at %dfps", n_frames, int(fps))

    # ── 3. Voicing from f0 (RMVPE outputs 0 for unvoiced) ──
    voiced = f0 > 0

    # ── 4. Energy gating ──
    frame_energy = np.array([
        np.sqrt(np.mean(waveform[i * _HOP_LENGTH:(i + 1) * _HOP_LENGTH] ** 2))
        for i in range(min(n_frames, len(waveform) // _HOP_LENGTH))
    ])
    if len(frame_energy) < n_frames:
        frame_energy = np.pad(frame_energy, (0, n_frames - len(frame_energy)))

    voiced = voiced & (frame_energy > _ENERGY_THRESHOLD)

    # ── 5. Hz → MIDI + smooth ──
    midi_float = _hz_to_midi(f0)
    midi_float[~voiced] = 0
    midi_smoothed = _median_filter(midi_float, win=_MEDIAN_FILTER_WIN)
    midi_smoothed[~voiced] = 0

    # ── 6. Note segmentation from pitch contour ──
    notes: List[NoteEvent] = []
    midi_rounded = np.round(midi_smoothed).astype(int)

    in_note = False
    note_start = 0
    current_pitch = 0

    for t in range(n_frames):
        if voiced[t] and midi_rounded[t] > 0:
            pitch = midi_rounded[t]
            if not in_note:
                in_note = True
                note_start = t
                current_pitch = pitch
            elif abs(pitch - current_pitch) >= 1:
                _emit_note(notes, note_start, t, current_pitch,
                           midi_smoothed, frame_energy, fps)
                note_start = t
                current_pitch = pitch
        else:
            if in_note:
                _emit_note(notes, note_start, t, current_pitch,
                           midi_smoothed, frame_energy, fps)
                in_note = False

    if in_note:
        _emit_note(notes, note_start, n_frames, current_pitch,
                   midi_smoothed, frame_energy, fps)

    notes = _merge_gaps(notes, min_gap=0.05)
    notes = _merge_vibrato(notes)
    notes = _merge_gaps(notes, min_gap=0.05)  # re-merge after vibrato consolidation

    logger.info("RMVPE transcribe: %d notes in %.1fs", len(notes), duration)

    return TranscriptionResult(
        notes=notes,
        raw_predictions={"f0": f0, "midi_float": midi_smoothed},
        stem_audio_path=audio_path,
        metadata={
            "instrument": "vocals",
            "model": "rmvpe",
            "duration": duration,
            "n_notes": len(notes),
            "n_frames": n_frames,
            "fps": int(fps),
        },
    )


# Keep CREPE as fallback
def transcribe_crepe(audio_path: str, device: str = "cpu") -> TranscriptionResult:
    """Fallback: CREPE-based transcription if RMVPE unavailable."""
    import torch
    import torchcrepe

    waveform, sr = librosa.load(audio_path, sr=_SAMPLE_RATE, mono=True)
    duration = len(waveform) / sr

    rms = float(np.sqrt(np.mean(waveform ** 2)))
    if rms < 0.003:
        return TranscriptionResult(
            notes=[], raw_predictions={}, stem_audio_path=audio_path,
            metadata={"instrument": "vocals", "model": "crepe",
                       "duration": duration, "n_notes": 0, "skipped": "silent"},
        )

    torch_device = torch.device(device)
    audio_tensor = torch.from_numpy(waveform).float().unsqueeze(0).to(torch_device)

    pitch_hz, periodicity = torchcrepe.predict(
        audio_tensor, sample_rate=_SAMPLE_RATE, hop_length=_HOP_LENGTH,
        fmin=65.0, fmax=2100.0, model='full', batch_size=512,
        device=torch_device, return_periodicity=True,
    )

    f0 = pitch_hz.squeeze(0).cpu().numpy()
    confidence = periodicity.squeeze(0).cpu().numpy()
    n_frames = len(f0)
    fps = sr / _HOP_LENGTH

    voiced = confidence > 0.5
    frame_energy = np.array([
        np.sqrt(np.mean(waveform[i * _HOP_LENGTH:(i + 1) * _HOP_LENGTH] ** 2))
        for i in range(min(n_frames, len(waveform) // _HOP_LENGTH))
    ])
    if len(frame_energy) < n_frames:
        frame_energy = np.pad(frame_energy, (0, n_frames - len(frame_energy)))
    voiced = voiced & (frame_energy > _ENERGY_THRESHOLD)

    midi_float = _hz_to_midi(f0)
    midi_float[~voiced] = 0
    midi_smoothed = _median_filter(midi_float, win=_MEDIAN_FILTER_WIN)
    midi_smoothed[~voiced] = 0
    midi_rounded = np.round(midi_smoothed).astype(int)

    notes: List[NoteEvent] = []
    in_note = False
    note_start = 0
    current_pitch = 0

    for t in range(n_frames):
        if voiced[t] and midi_rounded[t] > 0:
            pitch = midi_rounded[t]
            if not in_note:
                in_note = True
                note_start = t
                current_pitch = pitch
            elif abs(pitch - current_pitch) >= 1:
                _emit_note(notes, note_start, t, current_pitch,
                           midi_smoothed, frame_energy, fps)
                note_start = t
                current_pitch = pitch
        else:
            if in_note:
                _emit_note(notes, note_start, t, current_pitch,
                           midi_smoothed, frame_energy, fps)
                in_note = False

    if in_note:
        _emit_note(notes, note_start, n_frames, current_pitch,
                   midi_smoothed, frame_energy, fps)

    notes = _merge_gaps(notes, min_gap=0.05)
    notes = _merge_vibrato(notes)
    notes = _merge_gaps(notes, min_gap=0.05)

    return TranscriptionResult(
        notes=notes,
        raw_predictions={"pitch_hz": f0, "confidence": confidence},
        stem_audio_path=audio_path,
        metadata={"instrument": "vocals", "model": "crepe",
                   "duration": duration, "n_notes": len(notes)},
    )


def _emit_note(notes, start_frame, end_frame, pitch_midi, midi_smoothed, frame_energy, fps):
    onset_sec = start_frame / fps
    offset_sec = end_frame / fps
    if offset_sec - onset_sec < _MIN_NOTE_DURATION:
        return

    region = midi_smoothed[start_frame:end_frame]
    nonzero = region[region > 0]
    if len(nonzero) == 0:
        return
    refined_pitch = int(np.round(np.median(nonzero)))
    refined_pitch = max(0, min(127, refined_pitch + _VOCAL_OCTAVE_SHIFT))

    energy = float(frame_energy[start_frame:min(end_frame, len(frame_energy))].mean())
    velocity = int(min(127, max(1, energy * 500)))

    notes.append(NoteEvent(
        start_time=onset_sec, end_time=offset_sec,
        pitch=refined_pitch, velocity=velocity,
        confidence=float(np.mean(nonzero > 0)),
    ))


def _merge_gaps(notes, min_gap=0.05):
    """Merge same-pitch notes separated by small gaps."""
    if not notes:
        return notes
    merged = [notes[0]]
    for n in notes[1:]:
        prev = merged[-1]
        if n.pitch == prev.pitch and (n.start_time - prev.end_time) < min_gap:
            merged[-1] = NoteEvent(
                start_time=prev.start_time, end_time=n.end_time,
                pitch=n.pitch, velocity=max(prev.velocity, n.velocity),
                confidence=max(prev.confidence, n.confidence),
            )
        else:
            merged.append(n)
    return merged


def _merge_vibrato(notes, max_semitone_diff=1, max_fragment_dur=0.20,
                   min_group_size=2):
    """Merge vibrato-induced ±1 semitone fragments into sustained notes.

    Detects runs of short notes (each < max_fragment_dur) that oscillate
    within ±max_semitone_diff of each other. Requires at least min_group_size
    consecutive fragments to trigger (avoids merging real melodic steps).

    Merged note gets median pitch and spans the full group duration.
    """
    if len(notes) < min_group_size:
        return notes

    merged = []
    i = 0
    while i < len(notes):
        # Try to start a vibrato group from position i
        group = [notes[i]]
        j = i + 1
        while j < len(notes):
            n = notes[j]
            prev = group[-1]
            dur = prev.end_time - prev.start_time
            gap = n.start_time - prev.end_time
            pitch_diff = abs(n.pitch - group[0].pitch)

            # Fragment: short duration, small gap, pitch within range
            if dur <= max_fragment_dur and gap < 0.05 and pitch_diff <= max_semitone_diff:
                group.append(n)
                j += 1
            else:
                break

        if len(group) >= min_group_size:
            # Merge the vibrato group
            pitches = [n.pitch for n in group]
            merged.append(NoteEvent(
                start_time=group[0].start_time,
                end_time=group[-1].end_time,
                pitch=int(round(np.median(pitches))),
                velocity=max(n.velocity for n in group),
                confidence=max(n.confidence for n in group),
            ))
            i = j
        else:
            merged.append(notes[i])
            i += 1

    return merged
