"""
Two-Stage Analysis-by-Synthesis (AbS) Refinement for Muse Pipeline.

Stage 1 — Per-instrument: synthesize predicted notes -> compare vs separated stem
  -> perturb poorly-scoring notes -> keep if score improves.
Stage 2 — Pipeline-level: synthesize ALL instruments -> compare vs original mix
  -> perturb on quantized grid -> keep if global score improves.

Drums are excluded since they have no pitched content to refine.

Usage:
    from ml_models.prod.abs import refine_per_instrument, refine_pipeline
"""

import numpy as np
from copy import deepcopy
from typing import Dict, List, Optional

from ..models.base import (
    NoteEvent,
    TranscriptionResult,
)


# ── Instrument-specific defaults ──────────────────────────────────────────────

INSTRUMENT_WAVEFORM = {
    "vocal": "saw",
    "bass": "triangle",
    "chords": "sine",
}

# Per-instrument MIDI pitch bounds (prevents multi-octave drift in iterative correction)
INSTRUMENT_PITCH_BOUNDS = {
    "vocal": (36, 84),
    "bass":  (28, 67),
    "chords": (21, 108),
}

# Drums are excluded from all pitch-based refinement
_DRUMS_INSTRUMENTS = {"drums", "drum"}

# Instruments excluded from pipeline-level AbS (better refined against stem, not mix)
_SKIP_PIPELINE_ABS = {"bass"}


# ── Conversion helpers ────────────────────────────────────────────────────────

def hz_to_midi(hz: float) -> float:
    """Convert Hz to MIDI note number (float, sub-semitone precision)."""
    if hz <= 0:
        return 0.0
    return 69.0 + 12.0 * np.log2(hz / 440.0)


def midi_to_hz(midi: float) -> float:
    """Convert MIDI note number to Hz."""
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


# ── Tempo estimation ─────────────────────────────────────────────────────────

def estimate_tempo(audio: np.ndarray, sr: int = 24000) -> float:
    """Estimate BPM from audio using librosa beat tracking.

    Returns a float BPM, falling back to 120.0 on failure.
    """
    try:
        import librosa
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr, units="time")
        if hasattr(tempo, "__len__"):
            tempo = tempo[0]
        return float(tempo)
    except Exception:
        return 120.0


# ── Synthesis ─────────────────────────────────────────────────────────────────

def synthesize_notes(
    notes: List[NoteEvent],
    duration_sec: float,
    sr: int = 24000,
    waveform: str = "saw",
) -> np.ndarray:
    """Additive synthesis of note events into a mono waveform.

    Waveform types
    --------------
    - ``"saw"``      — band-limited sawtooth (8 harmonics). Good proxy for vocal.
    - ``"triangle"`` — band-limited triangle (odd harmonics, 1/k^2). Good for bass.
    - ``"sine"``     — pure sine. Good for chords / pad-like timbres.

    Envelope: 5 ms linear attack, 10 ms linear release, peak amplitude 0.3.
    """
    num_samples = int(duration_sec * sr)
    audio = np.zeros(num_samples, dtype=np.float32)

    for note in notes:
        freq = midi_to_hz(note.pitch)
        start = int(note.start_time * sr)
        end = min(int(note.end_time * sr), num_samples)
        if start >= end or freq <= 0:
            continue

        t = np.arange(end - start, dtype=np.float64) / sr

        if waveform == "sine":
            wave = np.sin(2.0 * np.pi * freq * t)
        elif waveform == "saw":
            # Band-limited sawtooth: sum (-1)^(k+1) * sin(2*pi*k*f*t) / k
            wave = np.zeros_like(t)
            for k in range(1, 9):
                if k * freq > sr / 2:
                    break
                wave += ((-1) ** (k + 1)) * np.sin(2.0 * np.pi * k * freq * t) / k
            wave *= 2.0 / np.pi
        elif waveform == "triangle":
            # Band-limited triangle: odd harmonics with 1/k^2 weighting, alternating sign
            wave = np.zeros_like(t)
            sign = 1.0
            for k in range(1, 17, 2):  # odd harmonics up to 15th
                if k * freq > sr / 2:
                    break
                wave += sign * np.sin(2.0 * np.pi * k * freq * t) / (k * k)
                sign *= -1.0
            wave *= 8.0 / (np.pi ** 2)
        else:
            wave = np.sin(2.0 * np.pi * freq * t)

        # Envelope: 5 ms attack, 10 ms release
        env = np.ones(len(wave), dtype=np.float64)
        attack_samples = min(int(0.005 * sr), len(env) // 4)
        release_samples = min(int(0.010 * sr), len(env) // 4)
        if attack_samples > 0:
            env[:attack_samples] = np.linspace(0.0, 1.0, attack_samples)
        if release_samples > 0:
            env[-release_samples:] = np.linspace(1.0, 0.0, release_samples)
        wave *= env * 0.3

        audio[start:end] += wave.astype(np.float32)

    return audio


# ── Harmonic scoring ──────────────────────────────────────────────────────────

def score_note_harmonics(
    note: NoteEvent,
    stft_mag: np.ndarray,
    sr: int,
    hop: int,
    n_fft: int,
    n_harmonics: int = 8,
) -> float:
    """Score a note by harmonic peak energy in a pre-computed STFT magnitude.

    For each harmonic k (1..n_harmonics):
      - Compute the expected frequency bin for k * f0
      - Look at a +/-1 bin window around that bin
      - Weight the peak energy by 1/sqrt(k)

    The weighted harmonic energy is normalised by total energy in the note's
    time window.  Returns 0+ (higher = better harmonic match).
    """
    freq = midi_to_hz(note.pitch)
    if freq <= 0:
        return 0.0

    start_frame = max(0, int(note.start_time * sr / hop))
    end_frame = max(start_frame + 1, int(note.end_time * sr / hop))
    end_frame = min(end_frame, stft_mag.shape[1])
    if start_frame >= stft_mag.shape[1]:
        return 0.0

    window = stft_mag[:, start_frame:end_frame]
    if window.size == 0:
        return 0.0

    freq_resolution = sr / n_fft
    score = 0.0
    weight_sum = 0.0

    for k in range(1, n_harmonics + 1):
        harmonic_hz = freq * k
        if harmonic_hz > sr / 2:
            break
        center_bin = harmonic_hz / freq_resolution
        lo = max(0, int(center_bin) - 1)
        hi = min(stft_mag.shape[0] - 1, int(center_bin) + 1)
        if lo > hi:
            continue
        energy = window[lo : hi + 1, :].max(axis=0).mean()

        weight = 1.0 / np.sqrt(k)
        score += weight * energy
        weight_sum += weight

    if weight_sum == 0:
        return 0.0

    total_energy = window.mean() + 1e-10
    return float((score / weight_sum) / total_energy)


# ── Stage 1: Per-Instrument Refinement ────────────────────────────────────────

def refine_per_instrument(
    result: TranscriptionResult,
    stem_audio: np.ndarray,
    sr: int = 24000,
    instrument: str = "vocal",
    max_iter: int = 5,
    scoring: str = "harmonics",
    skip_octave: bool = False,
) -> TranscriptionResult:
    """Two-pass pitch refinement against a separated stem.

    Pass 1 — **Octave correction**: for the bottom 1/3 of notes (by harmonic
    score), try +/-12 semitone shifts and accept if score improves.
    Skipped when ``skip_octave=True`` (use when model pitch is known-good).

    Pass 2 — **Fine pitch tuning**: for the bottom 1/3, try +/-0.25, +/-0.5,
    +/-1.0 semitone shifts and accept if score improves.

    Drums are returned unchanged (no pitched content).
    Notes with ``confidence >= 0.85`` are skipped (confidence gating).

    Parameters
    ----------
    result : TranscriptionResult
        Transcription output from any melodic instrument model.
    stem_audio : np.ndarray
        The separated stem waveform (mono, ``sr`` sample rate).
    sr : int
        Sample rate of *stem_audio*.
    instrument : str
        One of ``"vocal"``, ``"bass"``, ``"chords"``, ``"drums"``.
    max_iter : int
        Maximum iterations per pass.
    scoring : str
        ``"harmonics"`` (default, recommended).

    Returns
    -------
    TranscriptionResult
        A new result with refined ``notes`` list.  All other fields are copied.
    """
    import librosa

    # Drums: nothing to refine
    if instrument.lower() in _DRUMS_INSTRUMENTS:
        return deepcopy(result)

    notes = result.notes
    if not notes:
        return deepcopy(result)

    # Pre-compute STFT once
    _hop = 512
    _n_fft = 4096
    stft_mag = np.abs(librosa.stft(stem_audio, n_fft=_n_fft, hop_length=_hop))

    def score_fn(note: NoteEvent) -> float:
        return score_note_harmonics(note, stft_mag, sr, _hop, _n_fft)

    confidence_threshold = 0.85

    current: List[NoteEvent] = deepcopy(notes)

    # Pitch bounds — prevent multi-octave drift across iterations
    lo_pitch, hi_pitch = INSTRUMENT_PITCH_BOUNDS.get(
        instrument.lower(), (0, 127)
    )

    # ── Pass 1: Octave correction ──
    # No confidence gating — model can be confident AND one octave off.
    # Skip when model pitch is known-good (e.g. bass v7 on Slakh).
    if not skip_octave:
        for _iteration in range(max_iter):
            note_scores = [score_fn(n) for n in current]
            indexed = sorted(enumerate(note_scores), key=lambda x: x[1])
            n_to_fix = max(1, len(indexed) // 3)
            improved = deepcopy(current)
            changes = 0

            for idx, _ in indexed[:n_to_fix]:
                best = improved[idx]
                best_score = score_fn(best)
                for delta in (-12, 12):
                    new_pitch = improved[idx].pitch + delta
                    if new_pitch < lo_pitch or new_pitch > hi_pitch:
                        continue
                    cand = deepcopy(improved[idx])
                    cand.pitch = new_pitch
                    s = score_fn(cand)
                    if s > best_score:
                        best = cand
                        best_score = s
                if best is not improved[idx]:
                    improved[idx] = best
                    changes += 1

            current = improved
            if changes == 0:
                break

    # ── Pass 2: Fine pitch tuning ──
    # Confidence gating applies here — fine tuning is ±1 semitone,
    # so high-confidence notes are likely already correct.
    def should_skip(note: NoteEvent) -> bool:
        return note.confidence >= confidence_threshold

    fine_deltas = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
    for _iteration in range(max_iter):
        note_scores = [score_fn(n) for n in current]
        indexed = sorted(enumerate(note_scores), key=lambda x: x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, _ in indexed[:n_to_fix]:
            if should_skip(improved[idx]):
                continue
            best = improved[idx]
            best_score = score_fn(best)
            for delta in fine_deltas:
                # NoteEvent.pitch is int, round sub-semitone to nearest
                new_pitch = int(round(improved[idx].pitch + delta))
                if new_pitch == improved[idx].pitch:
                    continue  # rounding collapsed back — skip duplicate
                if new_pitch < lo_pitch or new_pitch > hi_pitch:
                    continue  # stay within instrument range
                cand = deepcopy(improved[idx])
                cand.pitch = new_pitch
                s = score_fn(cand)
                if s > best_score:
                    best = cand
                    best_score = s
            if best is not improved[idx]:
                improved[idx] = best
                changes += 1

        current = improved
        if changes == 0:
            break

    # Build new TranscriptionResult
    out = deepcopy(result)
    out.notes = current
    return out


# ── Stage 2: Pipeline-Level Refinement ────────────────────────────────────────

def _collect_melodic_notes(
    results: Dict[str, TranscriptionResult],
) -> List[tuple]:
    """Collect (instrument, index, note) for all melodic notes across instruments.

    Returns list sorted by confidence ascending (lowest-confidence first).
    """
    items: List[tuple] = []
    for inst, tr in results.items():
        if inst.lower() in _DRUMS_INSTRUMENTS or inst.lower() in _SKIP_PIPELINE_ABS:
            continue
        for i, note in enumerate(tr.notes):
            items.append((inst, i, note))
    items.sort(key=lambda x: x[2].confidence)
    return items


def _global_score(
    results: Dict[str, TranscriptionResult],
    stft_mag: np.ndarray,
    sr: int,
    hop: int,
    n_fft: int,
) -> float:
    """Sum of per-note harmonic scores across all melodic instruments."""
    total = 0.0
    count = 0
    for inst, tr in results.items():
        if inst.lower() in _DRUMS_INSTRUMENTS:
            continue
        for note in tr.notes:
            total += score_note_harmonics(note, stft_mag, sr, hop, n_fft)
            count += 1
    return total / max(count, 1)


def refine_pipeline(
    results: Dict[str, TranscriptionResult],
    original_audio: np.ndarray,
    sr: int = 24000,
    bpm: float = 120.0,
    grid: str = "16th",
    max_iter: int = 3,
) -> Dict[str, TranscriptionResult]:
    """Lightweight polish pass against the original mix (post-quantisation).

    Iterates over all melodic notes (lowest confidence first) and tries small
    perturbations in timing (+/-1 grid step) and pitch (+/-1 semitone).
    A perturbation is accepted greedily if the global harmonic score improves.
    Drums are excluded from perturbation.

    Parameters
    ----------
    results : dict
        Mapping of instrument name -> TranscriptionResult.
    original_audio : np.ndarray
        The original (unseparated) audio mix, mono, at ``sr``.
    sr : int
        Sample rate.
    bpm : float
        Tempo in BPM (used to compute grid step).
    grid : str
        Grid resolution, one of ``"4th"``, ``"8th"``, ``"16th"``.
    max_iter : int
        Maximum number of full passes.

    Returns
    -------
    dict
        Refined mapping of instrument name -> TranscriptionResult.
    """
    import librosa

    # Pre-compute STFT of original audio once
    _hop = 512
    _n_fft = 4096
    stft_mag = np.abs(librosa.stft(original_audio, n_fft=_n_fft, hop_length=_hop))

    # Grid step in seconds
    beat_sec = 60.0 / bpm
    grid_map = {"4th": beat_sec, "8th": beat_sec / 2, "16th": beat_sec / 4}
    grid_step = grid_map.get(grid, beat_sec / 4)

    refined = {k: deepcopy(v) for k, v in results.items()}

    for _iteration in range(max_iter):
        melodic = _collect_melodic_notes(refined)
        if not melodic:
            break

        changes = 0

        # Per-note scoring (O(N) not O(N^2)) — score each note individually,
        # try candidates, accept if the individual note's score improves.
        for inst, note_idx, _note in melodic:
            original_note = refined[inst].notes[note_idx]
            original_score = score_note_harmonics(
                original_note, stft_mag, sr, _hop, _n_fft
            )

            # Generate candidates: +/-1 grid step timing, +/-1 semitone pitch
            best_cand: Optional[NoteEvent] = None
            best_score = original_score

            # Timing perturbations
            for dt in (-grid_step, grid_step):
                cand = deepcopy(original_note)
                duration = cand.end_time - cand.start_time
                cand.start_time = max(0.0, cand.start_time + dt)
                cand.end_time = cand.start_time + duration
                s = score_note_harmonics(cand, stft_mag, sr, _hop, _n_fft)
                if s > best_score:
                    best_score = s
                    best_cand = cand

            # Pitch perturbations — skip for bass (pitch already accurate from
            # per-instrument stage; mix harmonics cause false corrections)
            for dp in ([] if inst.lower() == "bass" else [-1, 1]):
                cand = deepcopy(original_note)
                cand.pitch = original_note.pitch + dp
                s = score_note_harmonics(cand, stft_mag, sr, _hop, _n_fft)
                if s > best_score:
                    best_score = s
                    best_cand = cand

            if best_cand is not None:
                refined[inst].notes[note_idx] = best_cand
                changes += 1

        if changes == 0:
            break

    return refined


# ── Stage 3: Drum AbS Refinement ─────────────────────────────────────────────

# Per-class frequency bands (Hz) for spectral template screening
_DRUM_FREQ_BANDS = {
    "kick":   (30, 200),
    "snare":  (200, 5000),
    "hihat":  (5000, 16000),
    "tom":    (80, 1000),
    "cymbal": (3000, 16000),
}

# Minimum gap (seconds) between same-class hits after timing adjustment
_DRUM_MIN_GAP = {
    "kick": 0.15, "snare": 0.15, "hihat": 0.08, "tom": 0.15, "cymbal": 0.20,
}


def refine_drum_hits(
    hits: list,
    stem_audio: np.ndarray,
    sr: int = 16000,
    pass_num: int = 1,
    bpm: float = 120.0,
    grid: str = "16th",
) -> tuple:
    """Analysis-by-Synthesis refinement for drum hits.

    Pass 1 (pre-quantization): spectral screening + template timing adjustment.
    Pass 2 (post-quantization): verify grid-snapped hits against stem energy.

    Parameters
    ----------
    hits : list of DrumHit
    stem_audio : 1D numpy array (mono, 16kHz)
    sr : sample rate
    pass_num : 1 = pre-quant (full), 2 = post-quant (verification only)
    bpm : detected tempo (for grid calculation in pass 2)
    grid : quantization grid size

    Returns
    -------
    (refined_hits, metadata) where metadata = {n_removed, n_adjusted}
    """
    import librosa
    from ..models.base import DrumHit

    if not hits:
        return hits, {"n_removed": 0, "n_adjusted": 0}

    duration = len(stem_audio) / sr
    n_removed = 0
    n_adjusted = 0

    # Pre-compute short-time energy for fast band-energy lookups
    _hop = 256
    _n_fft = 2048
    stft = np.abs(librosa.stft(stem_audio, n_fft=_n_fft, hop_length=_hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=_n_fft)

    def band_energy_at(t_sec: float, lo_hz: float, hi_hz: float) -> float:
        """RMS energy in a frequency band at a given time."""
        frame = int(t_sec * sr / _hop)
        frame = max(0, min(frame, stft.shape[1] - 1))
        band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
        if not band_mask.any():
            return 0.0
        return float(np.sqrt(np.mean(stft[band_mask, frame] ** 2)))

    def local_noise_floor(t_sec: float, lo_hz: float, hi_hz: float,
                          window_sec: float = 0.5) -> float:
        """Median band energy in a ±window around t (noise floor estimate)."""
        frame_center = int(t_sec * sr / _hop)
        win_frames = int(window_sec * sr / _hop)
        f_start = max(0, frame_center - win_frames)
        f_end = min(stft.shape[1], frame_center + win_frames)
        band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
        if not band_mask.any() or f_end <= f_start:
            return 0.0
        energies = np.sqrt(np.mean(stft[band_mask, f_start:f_end] ** 2, axis=0))
        return float(np.median(energies))

    def rms_at(t_sec: float, window_sec: float = 0.03) -> float:
        """RMS energy in a short window around t."""
        center = int(t_sec * sr)
        half = int(window_sec * sr / 2)
        lo = max(0, center - half)
        hi = min(len(stem_audio), center + half)
        if hi <= lo:
            return 0.0
        return float(np.sqrt(np.mean(stem_audio[lo:hi] ** 2)))

    if pass_num == 1:
        # ── Pass 1: Conservative silence-only removal ────────────────
        #
        # Only remove hits in truly silent regions (false positives).
        # Timing refinement and dedup are disabled — they add noise
        # without consistent improvement across diverse tracks (verified
        # on 80-track eval: onset-strength timing was net-zero).

        surviving = []
        stem_rms = float(np.sqrt(np.mean(stem_audio ** 2)))
        silence_thresh = max(0.003, stem_rms * 0.02)
        for h in hits:
            local_e = rms_at(h.time, window_sec=0.03)
            if local_e < silence_thresh:
                n_removed += 1
                continue
            surviving.append(h)

        return surviving, {"n_removed": n_removed, "n_adjusted": 0, "pass": 1}

    else:
        # ── Pass 2: Post-quantization verification ───────────────────

        beat_sec = 60.0 / bpm
        grid_map = {"4th": beat_sec, "8th": beat_sec / 2, "16th": beat_sec / 4}
        grid_step = grid_map.get(grid, beat_sec / 4)

        # Silence threshold — conservative (only reject truly silent regions)
        stem_rms = float(np.sqrt(np.mean(stem_audio ** 2)))
        silence_thresh = max(0.003, stem_rms * 0.02)

        # Max displacement = half a grid step (quantization can shift up to this much)
        max_displacement = grid_step / 2

        verified = []
        for h in hits:
            # Energy verification: is there ANY energy near this grid position?
            local_rms = rms_at(h.time, window_sec=0.05)
            if local_rms < silence_thresh:
                n_removed += 1
                continue

            verified.append(h)

        return verified, {"n_removed": n_removed, "n_adjusted": 0, "pass": 2}


# ── Chord AbS Refinement ─────────────────────────────────────────────────────

# Chord quality → pitch class set (relative to root)
_CHORD_PCS = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "7":   [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
}

_NOTE_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def _chord_to_chroma(label: str) -> Optional[np.ndarray]:
    """Convert a chord label (e.g. 'C#:min') to a 12-d binary chroma vector."""
    if not label or label.upper() == "N":
        return None

    if ":" in label:
        root_str, quality = label.split(":", 1)
    else:
        root_str, quality = label, "maj"

    pc = _NOTE_TO_PC.get(root_str.strip())
    if pc is None:
        return None

    intervals = _CHORD_PCS.get(quality.strip(), _CHORD_PCS["maj"])
    chroma = np.zeros(12)
    for iv in intervals:
        chroma[(pc + iv) % 12] = 1.0
    return chroma


def _audio_chroma(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    """Extract mean chroma vector from an audio segment."""
    import librosa

    s = max(0, int(start * sr))
    e = min(len(audio), int(end * sr))
    if e - s < sr // 10:  # < 100ms
        return np.zeros(12)

    segment = audio[s:e]
    chroma = librosa.feature.chroma_cqt(y=segment, sr=sr, n_chroma=12)
    return chroma.mean(axis=1)  # (12,)


def refine_chords(
    chords: list,
    audio: np.ndarray,
    sr: int = 22050,
    all_labels: Optional[list] = None,
) -> list:
    """AbS refinement for chord segments.

    For each predicted chord, compare its expected chroma profile against
    the actual audio's chroma. Low-scoring predictions are replaced with
    the candidate that best matches the audio.

    Args:
        chords: List of ChordSegment objects.
        audio: Mono audio waveform (from the 'other' stem).
        sr: Sample rate.
        all_labels: List of candidate chord labels to try. If None, uses
                    all 37 majmin7 classes.

    Returns:
        Refined list of ChordSegment objects.
    """
    from ..models.base import ChordSegment

    if not chords:
        return chords

    if all_labels is None:
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        all_labels = ['N']
        for n in notes:
            all_labels.append(f'{n}:maj')
        for n in notes:
            all_labels.append(f'{n}:min')
        for n in notes:
            all_labels.append(f'{n}:7')

    # Precompute chroma for all candidates
    candidate_chromas = {}
    for label in all_labels:
        c = _chord_to_chroma(label)
        if c is not None:
            candidate_chromas[label] = c

    refined = []
    n_changed = 0

    for seg in chords:
        label = seg.label
        if not label or label.upper() == "N":
            refined.append(seg)
            continue

        # Get audio chroma for this segment
        audio_chroma = _audio_chroma(audio, sr, seg.start_time, seg.end_time)
        audio_norm = np.linalg.norm(audio_chroma)
        if audio_norm < 1e-6:
            refined.append(seg)
            continue
        audio_chroma_n = audio_chroma / audio_norm

        # Score current prediction
        pred_chroma = _chord_to_chroma(label)
        if pred_chroma is None:
            refined.append(seg)
            continue
        current_score = float(np.dot(pred_chroma / (np.linalg.norm(pred_chroma) + 1e-8), audio_chroma_n))

        # Try all candidates — find best match
        best_label = label
        best_score = current_score
        for cand_label, cand_chroma in candidate_chromas.items():
            score = float(np.dot(cand_chroma / (np.linalg.norm(cand_chroma) + 1e-8), audio_chroma_n))
            if score > best_score:
                best_score = score
                best_label = cand_label

        if best_label != label:
            n_changed += 1

        refined.append(ChordSegment(
            start_time=seg.start_time,
            end_time=seg.end_time,
            label=best_label,
            confidence=best_score,
        ))

    print(f"  Chord AbS: {n_changed}/{len(chords)} segments refined "
          f"(chroma cosine similarity)")
    return refined


# ── Stem-Informed Chord Refinement (SICR) ────────────────────────────────────

def _notes_overlapping_segment(
    notes: list,
    seg_start: float,
    seg_end: float,
) -> List[tuple]:
    """Return [(pitch_class, overlap_duration), ...] for notes overlapping the segment."""
    overlaps = []
    for note in notes:
        overlap = max(0.0, min(note.end_time, seg_end) - max(note.start_time, seg_start))
        if overlap > 0.02:  # >20ms overlap
            pc = note.pitch % 12
            overlaps.append((pc, overlap))
    return overlaps


def _parse_chord_label(label: str):
    """Parse 'C#:min' → (root_pc, quality_pcs set) or None."""
    if not label or label.upper() == "N":
        return None
    if ":" in label:
        root_str, quality = label.split(":", 1)
    else:
        root_str, quality = label, "maj"
    root_pc = _NOTE_TO_PC.get(root_str.strip())
    if root_pc is None:
        return None
    intervals = _CHORD_PCS.get(quality.strip(), _CHORD_PCS.get("maj", [0, 4, 7]))
    pcs = {(root_pc + iv) % 12 for iv in intervals}
    return root_pc, pcs


def refine_chords_stem_informed(
    chords: list,
    bass_notes: list,
    vocal_notes: list,
    bass_root_weight: float = 3.0,
    bass_fifth_weight: float = 1.5,
    bass_other_chord_tone: float = 0.5,
    bass_non_chord_penalty: float = -1.0,
    vocal_chord_tone_weight: float = 1.0,
    vocal_non_chord_penalty: float = -0.3,
    replacement_margin: float = 1.5,
    min_segment_dur: float = 0.2,
) -> list:
    """Refine chord predictions using bass and vocal transcription outputs.

    For each chord segment, scores all 37 candidates against:
      - Bass pitch classes → strong root/5th evidence
      - Vocal pitch classes → chord tone evidence

    Only replaces BTC's prediction when stem evidence strongly supports
    a different chord (replacement_margin threshold).
    """
    from ..models.base import ChordSegment

    if not chords:
        return chords

    # Build all 37 candidates
    notes_list = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    all_candidates = ['N']
    for n in notes_list:
        all_candidates.append(f'{n}:maj')
    for n in notes_list:
        all_candidates.append(f'{n}:min')
    for n in notes_list:
        all_candidates.append(f'{n}:7')

    # Preparse candidates
    parsed_candidates = {}
    for label in all_candidates:
        p = _parse_chord_label(label)
        if p is not None:
            parsed_candidates[label] = p  # (root_pc, pcs)

    refined = []
    n_changed = 0

    for seg in chords:
        seg_dur = seg.end_time - seg.start_time
        label = seg.label

        # Skip N segments and very short segments
        if not label or label.upper() == "N" or seg_dur < min_segment_dur:
            refined.append(seg)
            continue

        # Collect overlapping notes
        bass_overlaps = _notes_overlapping_segment(bass_notes, seg.start_time, seg.end_time)
        vocal_overlaps = _notes_overlapping_segment(vocal_notes, seg.start_time, seg.end_time)

        if not bass_overlaps and not vocal_overlaps:
            refined.append(seg)
            continue

        # Normalize weights by total overlap duration per source
        total_bass_w = sum(w for _, w in bass_overlaps) or 1.0
        total_vocal_w = sum(w for _, w in vocal_overlaps) or 1.0

        def score_candidate(cand_label):
            p = parsed_candidates.get(cand_label)
            if p is None:
                return -999.0
            root_pc, pcs = p
            fifth_pc = (root_pc + 7) % 12
            s = 0.0

            # Bass evidence (strong)
            for b_pc, w in bass_overlaps:
                nw = w / total_bass_w  # normalized
                if b_pc == root_pc:
                    s += bass_root_weight * nw
                elif b_pc == fifth_pc:
                    s += bass_fifth_weight * nw
                elif b_pc in pcs:
                    s += bass_other_chord_tone * nw
                else:
                    s += bass_non_chord_penalty * nw

            # Vocal evidence (weaker)
            for v_pc, w in vocal_overlaps:
                nw = w / total_vocal_w
                if v_pc in pcs:
                    s += vocal_chord_tone_weight * nw
                else:
                    s += vocal_non_chord_penalty * nw

            return s

        # Score current prediction and all candidates
        current_score = score_candidate(label)
        best_label = label
        best_score = current_score

        for cand_label in parsed_candidates:
            s = score_candidate(cand_label)
            if s > best_score:
                best_score = s
                best_label = cand_label

        # Only replace if margin is sufficient
        if best_label != label and best_score > current_score + replacement_margin and best_score > 0:
            n_changed += 1
            refined.append(ChordSegment(
                start_time=seg.start_time,
                end_time=seg.end_time,
                label=best_label,
                confidence=best_score / (best_score + abs(current_score) + 1e-8),
            ))
        else:
            refined.append(seg)

    print(f"  SICR: {n_changed}/{len(chords)} segments refined "
          f"(bass={len(bass_notes)} notes, vocal={len(vocal_notes)} notes)")
    return refined
