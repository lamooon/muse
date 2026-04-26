"""Post-processing refinement: context-based octave correction + cleanup.

Targets real-world octave errors in Demucs-separated stems where:
  - Missing/attenuated fundamentals cause octave-up predictions
  - Bleed harmonics cause octave-down predictions

Instead of unreliable spectral analysis at bass frequencies, uses
MUSICAL CONTEXT: notes that are octave outliers relative to their
neighbors are corrected to the most consistent octave.

Also applies standard cleanup: ghost note removal, short note filtering,
and fragmented note merging.
"""
from typing import List, Optional, Tuple

import numpy as np

from ..models.base import NoteEvent, TranscriptionResult


def _pitch_class(pitch: int) -> int:
    """MIDI pitch to pitch class (0-11)."""
    return pitch % 12


def _median_pitch_neighborhood(
    notes: List[NoteEvent],
    idx: int,
    window_sec: float = 5.0,
) -> Optional[float]:
    """Median pitch of notes within ±window_sec of notes[idx]."""
    target = notes[idx]
    neighbors = []
    for i, n in enumerate(notes):
        if i == idx:
            continue
        if abs(n.start_time - target.start_time) <= window_sec:
            neighbors.append(n.pitch)
    if len(neighbors) < 3:
        return None
    return float(np.median(neighbors))


def _spectral_balance_ratio(audio: np.ndarray, sr: int) -> float:
    """Ratio of energy below 160Hz to above 160Hz.

    High ratio (>25) indicates Demucs-separated audio where upper
    harmonics are crushed (SDR drops from 13dB to <2dB above 160Hz).
    """
    import librosa
    S = np.abs(librosa.stft(audio, n_fft=4096))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    lo = np.mean(S[freqs < 160, :])
    hi = np.mean(S[(freqs >= 160) & (freqs < 2000), :])
    return lo / (hi + 1e-10)


def fix_systematic_octave_error(
    notes: List[NoteEvent],
    audio: np.ndarray,
    sr: int,
    pitch_range: Tuple[int, int],
    raw_predictions: dict = None,
    demucs_ratio_threshold: float = 35.0,
    sub_harmonic_threshold: float = 0.8,
) -> List[NoteEvent]:
    """Detect and fix systematic octave-up errors on Demucs-separated bass.

    Two-stage detection:
      1. Demucs detection: spectral balance ratio > threshold indicates
         crushed upper harmonics from source separation.
      2. Octave confirmation: >80% of notes have F0/2 energy stronger
         than F0 (sub-harmonic dominant).

    Only fires when BOTH conditions are met, avoiding false positives
    on clean audio where bass instruments naturally have strong harmonics.
    """
    if len(notes) < 5:
        return notes

    # Only for bass (octave-up errors)
    if pitch_range != (28, 67):
        return notes

    # Stage 1: Is this Demucs-separated audio?
    balance = _spectral_balance_ratio(audio, sr)
    if balance < demucs_ratio_threshold:
        return notes  # clean audio, skip

    # Stage 2: Confirm octave error via sub-harmonic dominance
    def _midi_to_hz(p):
        return 440.0 * 2.0 ** ((p - 69) / 12.0)

    sample = notes[:min(50, len(notes))]
    f0_wins = 0
    sub_wins = 0

    for note in sample:
        s = int(note.start_time * sr)
        e = int(note.end_time * sr)
        seg = audio[s:e]
        if len(seg) < 1024:
            continue
        n_fft = min(4096, len(seg))
        S = np.abs(np.fft.rfft(seg[:n_fft].astype(np.float64) * np.hanning(n_fft)))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        f0 = _midi_to_hz(note.pitch)
        f0_half = f0 / 2.0

        def peak_at(f):
            if f < 20 or f >= sr / 2:
                return 0.0
            idx = np.searchsorted(freqs, f)
            idx = min(idx, len(S) - 1)
            lo, hi = max(0, idx - 3), min(len(S), idx + 4)
            return float(np.max(S[lo:hi]))

        if peak_at(f0) > peak_at(f0_half):
            f0_wins += 1
        else:
            sub_wins += 1

    total = f0_wins + sub_wins
    if total < 5:
        return notes

    sub_ratio = sub_wins / total
    if sub_ratio < sub_harmonic_threshold:
        return notes

    # Verify shift keeps notes in range
    if min(n.pitch - 12 for n in notes) < pitch_range[0]:
        return notes

    print(f"    systematic octave fix: demucs_ratio={balance:.1f}, "
          f"{sub_ratio*100:.0f}% sub-harmonic dominant, "
          f"shifting all {len(notes)} notes down 12", flush=True)
    return [
        NoteEvent(
            start_time=n.start_time,
            end_time=n.end_time,
            pitch=n.pitch - 12,
            velocity=n.velocity,
            confidence=n.confidence,
        )
        for n in notes
    ]


def fix_octave_outliers(
    notes: List[NoteEvent],
    pitch_range: Tuple[int, int],
    window_sec: float = 5.0,
    outlier_threshold: int = 11,
) -> List[NoteEvent]:
    """Correct octave outliers using musical context.

    For each note, if it's >outlier_threshold semitones from the local
    median pitch and shifting by ±12 brings it closer AND within range,
    apply the correction.

    This catches the common Demucs artifact where a few notes jump an
    octave due to missing fundamental / harmonic bleed.
    """
    if len(notes) < 5:
        return notes  # not enough context

    result = []
    corrections = 0

    for i, note in enumerate(notes):
        median = _median_pitch_neighborhood(notes, i, window_sec)
        if median is None:
            result.append(note)
            continue

        dist = abs(note.pitch - median)
        if dist <= outlier_threshold:
            result.append(note)
            continue

        # Try shifting ±12
        best_pitch = note.pitch
        best_dist = dist
        for delta in [-12, 12]:
            candidate = note.pitch + delta
            if candidate < pitch_range[0] or candidate > pitch_range[1]:
                continue
            cand_dist = abs(candidate - median)
            if cand_dist < best_dist:
                best_dist = cand_dist
                best_pitch = candidate

        if best_pitch != note.pitch:
            result.append(NoteEvent(
                start_time=note.start_time,
                end_time=note.end_time,
                pitch=best_pitch,
                velocity=note.velocity,
                confidence=note.confidence,
            ))
            corrections += 1
        else:
            result.append(note)

    if corrections > 0:
        print(f"    octave outlier fix: {corrections} notes corrected", flush=True)
    return result


def trim_note_offsets(
    notes: List[NoteEvent],
    audio: np.ndarray,
    sr: int,
    decay_ratio: float = 0.05,
    min_dur_ms: float = 30.0,
    hop_ms: float = 5.0,
) -> List[NoteEvent]:
    """Trim note-off times using energy envelope decay detection.

    The bass model tiles notes edge-to-edge, overshooting durations by ~70%.
    This detects where the energy drops below decay_ratio * onset_energy
    and trims the note there.

    Only applied to tiled notes (gap < 10ms to next note).
    """
    if not notes:
        return notes

    hop = max(1, int(sr * hop_ms / 1000.0))
    import librosa
    rms = librosa.feature.rms(y=audio, frame_length=hop * 4, hop_length=hop)[0]
    min_dur = min_dur_ms / 1000.0

    sorted_notes = sorted(notes, key=lambda n: n.start_time)
    trimmed = []
    n_trimmed = 0

    for i, note in enumerate(sorted_notes):
        # Only trim tiled notes (gap < 10ms to next note)
        is_tiled = (i + 1 < len(sorted_notes) and
                    sorted_notes[i + 1].start_time - note.end_time < 0.010)
        if not is_tiled:
            trimmed.append(note)
            continue

        onset_frame = int(note.start_time * sr / hop)
        orig_end_frame = int(note.end_time * sr / hop)
        onset_frame = min(max(0, onset_frame), len(rms) - 1)
        orig_end_frame = min(orig_end_frame, len(rms) - 1)

        if onset_frame >= len(rms) - 1:
            trimmed.append(note)
            continue

        # Onset energy: peak in a small window after onset
        onset_win = min(len(rms), onset_frame + int(20.0 / hop_ms))
        onset_energy = float(np.max(rms[onset_frame:onset_win])) if onset_win > onset_frame else 0.0

        if onset_energy < 1e-8:
            trimmed.append(note)
            continue

        threshold = onset_energy * decay_ratio

        # Scan forward to find where energy drops below threshold
        new_end_frame = orig_end_frame
        for f in range(onset_frame + 1, orig_end_frame + 1):
            if f >= len(rms):
                break
            if rms[f] < threshold:
                new_end_frame = f
                break

        new_end_time = new_end_frame * hop / sr
        if new_end_time - note.start_time < min_dur:
            new_end_time = note.start_time + min_dur

        if new_end_time < note.end_time - 0.01:
            trimmed.append(NoteEvent(
                start_time=note.start_time,
                end_time=new_end_time,
                pitch=note.pitch,
                velocity=note.velocity,
                confidence=note.confidence,
            ))
            n_trimmed += 1
        else:
            trimmed.append(note)

    if n_trimmed > 0:
        print(f"    offset trimmed: {n_trimmed}/{len(notes)} tiled notes", flush=True)
    return trimmed


def remove_ghost_notes(
    notes: List[NoteEvent],
    audio: np.ndarray,
    sr: int,
    global_rms: float,
    threshold_ratio: float = 0.02,
    window_ms: float = 50.0,
) -> List[NoteEvent]:
    """Remove notes with negligible energy at onset (Demucs bleed ghosts)."""
    if global_rms < 1e-8:
        return notes

    half_win = int(window_ms / 1000.0 * sr / 2)
    min_energy = global_rms * threshold_ratio
    kept = []
    removed = 0

    for note in notes:
        center = int(note.start_time * sr)
        lo = max(0, center - half_win)
        hi = min(len(audio), center + half_win)
        if hi > lo:
            seg_rms = float(np.sqrt(np.mean(audio[lo:hi].astype(np.float64) ** 2)))
            if seg_rms < min_energy:
                removed += 1
                continue
        kept.append(note)

    if removed > 0:
        print(f"    ghost notes removed: {removed}", flush=True)
    return kept


def merge_fragmented_notes(
    notes: List[NoteEvent],
    max_gap_ms: float = 30.0,
) -> List[NoteEvent]:
    """Merge consecutive same-pitch notes separated by < max_gap."""
    if not notes:
        return notes

    sorted_notes = sorted(notes, key=lambda n: (n.start_time, n.pitch))
    max_gap = max_gap_ms / 1000.0
    merged = []
    current = sorted_notes[0]
    merge_count = 0

    for note in sorted_notes[1:]:
        if (note.pitch == current.pitch and
                note.start_time - current.end_time < max_gap):
            current = NoteEvent(
                start_time=current.start_time,
                end_time=max(current.end_time, note.end_time),
                pitch=current.pitch,
                velocity=max(current.velocity, note.velocity),
                confidence=current.confidence,
            )
            merge_count += 1
        else:
            merged.append(current)
            current = note
    merged.append(current)

    if merge_count > 0:
        print(f"    merged {merge_count} fragmented notes", flush=True)
    return merged


def remove_short_notes(
    notes: List[NoteEvent],
    min_dur_ms: float = 30.0,
) -> List[NoteEvent]:
    """Remove notes shorter than physical minimum."""
    min_dur = min_dur_ms / 1000.0
    kept = [n for n in notes if n.end_time - n.start_time >= min_dur]
    removed = len(notes) - len(kept)
    if removed > 0:
        print(f"    removed {removed} short notes (<{min_dur_ms}ms)", flush=True)
    return kept


def refine_spectral(
    result: TranscriptionResult,
    stem_audio: np.ndarray,
    sr: int = 24000,
    instrument: str = "bass",
    pitch_range: Tuple[int, int] = (28, 67),
) -> TranscriptionResult:
    """Post-processing refinement pipeline.

    Steps (in order):
      1. Remove ghost notes (no energy at onset)
      2. Remove very short notes (<30ms)
      3. Merge fragmented same-pitch notes
      4. Fix octave outliers using musical context

    Conservative: on clean audio with good transcription, this should
    make minimal changes. Main impact is on Demucs-separated audio where
    artifacts cause octave jumps and ghost notes.
    """
    if not result.notes:
        return result

    _RANGES = {"bass": (28, 67), "vocal": (36, 84), "chords": (21, 108)}
    pitch_range = _RANGES.get(instrument, pitch_range)

    global_rms = float(np.sqrt(np.mean(stem_audio.astype(np.float64) ** 2)))
    n_orig = len(result.notes)

    notes = list(result.notes)

    # Systematic octave correction (Demucs-separated audio only)
    # On clean Slakh: no-op (spectral ratio < 25)
    # On Demucs bass with crushed harmonics: shifts all notes down 12
    notes = fix_systematic_octave_error(notes, stem_audio, sr, pitch_range)

    print(f"  spectral refine ({instrument}): {n_orig} -> {len(notes)} notes", flush=True)

    return TranscriptionResult(
        notes=notes,
        hits=result.hits,
        chords=result.chords,
        raw_predictions=result.raw_predictions,
        stem_audio_path=result.stem_audio_path,
        metadata=result.metadata,
    )
