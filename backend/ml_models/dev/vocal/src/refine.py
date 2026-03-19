"""
Analysis-by-Synthesis (AbS) Refinement Loop for Vocal Transcription.

Hypothesis: like human practice (transcribe → listen back → correct → repeat),
iterative comparison of synthesized transcription vs original audio can refine
onset timing, pitch, and note boundaries.

Pipeline:
  1. Quantize raw notes to musical grid (4th, 8th, 16th, ghost)
  2. Synthesize audio from quantized notes
  3. Compare synthesis vs original (spectral + onset energy)
  4. Perturb poorly-fitting notes (timing, pitch, remove)
  5. Keep improvements, repeat until convergence

Usage:
    from src.refine import refine_transcription
    refined = refine_transcription(notes, audio, sr=24000, bpm=120)
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from copy import deepcopy


@dataclass
class Note:
    onset: float      # seconds
    offset: float     # seconds
    pitch_hz: float   # Hz
    pitch_midi: float   # MIDI note number (float for sub-semitone precision)
    grid_level: str = 'raw'  # 'raw', '4th', '8th', '16th', 'ghost'

    @property
    def duration(self):
        return self.offset - self.onset

    def to_tuple(self):
        return (self.onset, self.offset, self.pitch_hz)


def hz_to_midi(hz, quantize=True):
    """Convert Hz to MIDI. Returns int if quantize=True (backward compat), float otherwise."""
    if hz <= 0:
        return 0.0
    midi = 69.0 + 12.0 * np.log2(hz / 440.0)
    return int(round(midi)) if quantize else midi


def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


# ─── Tempo Estimation ────────────────────────────────

def estimate_tempo(audio, sr=24000):
    """Estimate BPM from audio using onset strength autocorrelation."""
    try:
        import librosa
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr, units='time')
        if hasattr(tempo, '__len__'):
            tempo = tempo[0]
        return float(tempo)
    except Exception:
        return 120.0  # fallback


def estimate_tempo_from_notes(notes: List[Note]) -> float:
    """Estimate BPM from inter-onset intervals."""
    if len(notes) < 2:
        return 120.0
    iois = [notes[i+1].onset - notes[i].onset
            for i in range(len(notes) - 1)
            if notes[i+1].onset > notes[i].onset]
    if not iois:
        return 120.0
    median_ioi = np.median(iois)
    if median_ioi <= 0:
        return 120.0
    # Assume median IOI is an 8th note
    bpm = 60.0 / (median_ioi * 2)
    # Clamp to reasonable range
    while bpm < 60:
        bpm *= 2
    while bpm > 200:
        bpm /= 2
    return bpm


# ─── Quantization ────────────────────────────────────

def get_grid_durations(bpm: float) -> dict:
    """Get note durations in seconds for each grid level."""
    beat = 60.0 / bpm
    return {
        '4th': beat,
        '8th': beat / 2,
        '16th': beat / 4,
        'ghost': beat / 8,  # 32nd note or shorter
    }


def snap_to_grid(value: float, grid_step: float) -> float:
    """Snap a time value to nearest grid position."""
    return round(value / grid_step) * grid_step


def quantize_notes(notes: List[Note], bpm: float,
                   grid_levels=('4th', '8th', '16th', 'ghost')) -> List[Note]:
    """
    Quantize note onsets/offsets to the finest matching grid level.
    Each note gets assigned the grid level that best matches its duration.
    Onsets snap to the finest grid.
    """
    grids = get_grid_durations(bpm)
    finest_grid = grids[grid_levels[-1]]

    quantized = []
    for note in notes:
        n = deepcopy(note)

        # Snap onset to finest grid
        n.onset = snap_to_grid(n.onset, finest_grid)

        # Classify duration → grid level
        dur = note.duration
        best_level = grid_levels[-1]
        best_diff = float('inf')
        for level in grid_levels:
            grid_dur = grids[level]
            # Check multiples of this grid level (1x, 2x, 3x)
            for mult in [1, 2, 3]:
                diff = abs(dur - grid_dur * mult)
                if diff < best_diff:
                    best_diff = diff
                    best_level = level
                    best_dur = grid_dur * mult

        n.offset = n.onset + snap_to_grid(note.duration, grids[best_level])
        n.grid_level = best_level

        # Ensure minimum duration
        if n.offset <= n.onset:
            n.offset = n.onset + grids['ghost']

        quantized.append(n)

    return quantized


# ─── Synthesis ────────────────────────────────────────

def synthesize_notes(notes: List[Note], duration_sec: float, sr: int = 24000,
                     waveform='saw') -> np.ndarray:
    """
    Synthesize audio from note events.
    Uses simple waveforms (saw/sine) — fast and differentiable-friendly.
    """
    num_samples = int(duration_sec * sr)
    audio = np.zeros(num_samples, dtype=np.float32)

    for note in notes:
        start = int(note.onset * sr)
        end = min(int(note.offset * sr), num_samples)
        if start >= end or note.pitch_hz <= 0:
            continue

        t = np.arange(end - start) / sr
        freq = note.pitch_hz

        if waveform == 'sine':
            wave = np.sin(2 * np.pi * freq * t)
        elif waveform == 'saw':
            # Band-limited sawtooth (first 8 harmonics)
            wave = np.zeros_like(t)
            for k in range(1, 9):
                if k * freq > sr / 2:
                    break
                wave += ((-1) ** (k + 1)) * np.sin(2 * np.pi * k * freq * t) / k
            wave *= 2 / np.pi
        else:
            wave = np.sin(2 * np.pi * freq * t)

        # Apply envelope (attack=5ms, release=10ms)
        env = np.ones_like(wave)
        attack_samples = min(int(0.005 * sr), len(env) // 4)
        release_samples = min(int(0.010 * sr), len(env) // 4)
        if attack_samples > 0:
            env[:attack_samples] = np.linspace(0, 1, attack_samples)
        if release_samples > 0:
            env[-release_samples:] = np.linspace(1, 0, release_samples)
        wave *= env * 0.3  # amplitude

        audio[start:end] += wave.astype(np.float32)

    return audio


# ─── Chroma-Based Note Scoring ───────────────────────

def score_note_chroma(note: Note, orig_chroma: np.ndarray,
                      sr: int = 24000, hop: int = 512) -> float:
    """
    Score a note by how much chroma energy the original audio has at the note's
    pitch class during the note's time window.

    Returns a value in [0, 1]: higher = stronger pitch-class evidence in the
    original signal (note is likely correct). Returns 0.0 for silent windows.

    This replaces full-track synthesis + spectral comparison:
    - No synthesis needed → ~100x faster
    - No timbre mismatch (sawtooth vs vocal)
    - Looks directly at the original audio's harmonic content
    """
    start_frame = max(0, int(note.onset * sr / hop))
    end_frame = max(start_frame + 1, int(note.offset * sr / hop))
    end_frame = min(end_frame, orig_chroma.shape[1])
    if start_frame >= orig_chroma.shape[1]:
        return 0.0

    chroma_bin = int(round(note.pitch_midi)) % 12
    window = orig_chroma[:, start_frame:end_frame].mean(axis=1)  # (12,)
    total = window.sum()
    if total < 1e-6:
        return 0.0
    return float(window[chroma_bin] / total)


def score_note_harmonics(note: Note, stft_mag: np.ndarray,
                         sr: int = 24000, hop: int = 512,
                         n_fft: int = 4096, n_harmonics: int = 8) -> float:
    """
    Score a note by harmonic peak energy in the original audio's STFT.
    Unlike chroma, this distinguishes octaves and provides pitch-specific scoring.
    No synthesis needed — just look up energy at expected harmonic frequencies.

    Args:
        note: candidate note with pitch_hz
        stft_mag: pre-computed |STFT| magnitude, shape [freq_bins, frames]
        sr: sample rate
        hop: STFT hop length
        n_fft: STFT window size (determines frequency resolution)
        n_harmonics: number of harmonics to check

    Returns:
        score in [0, inf): higher = stronger harmonic evidence
    """
    start_frame = max(0, int(note.onset * sr / hop))
    end_frame = max(start_frame + 1, int(note.offset * sr / hop))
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
        harmonic_hz = note.pitch_hz * k
        if harmonic_hz > sr / 2:
            break
        # Look at +/-1 bin around expected harmonic for sub-bin precision
        center_bin = harmonic_hz / freq_resolution
        lo = max(0, int(center_bin) - 1)
        hi = min(stft_mag.shape[0] - 1, int(center_bin) + 1)
        if lo > hi:
            continue
        energy = window[lo:hi+1, :].max(axis=0).mean()

        weight = 1.0 / np.sqrt(k)
        score += weight * energy
        weight_sum += weight

    if weight_sum == 0:
        return 0.0

    # Normalize by total energy in window
    total_energy = window.mean() + 1e-10
    return (score / weight_sum) / total_energy


# ─── Perturbation Strategies ─────────────────────────

def perturb_note_timing(note: Note, bpm: float, direction: int = 0) -> List[Note]:
    """Generate timing perturbations for a note."""
    grids = get_grid_durations(bpm)
    candidates = []

    # Try shifting onset by ±1 grid step at each level
    for level in ['16th', '8th']:
        step = grids[level]
        for shift in [-step, step]:
            n = deepcopy(note)
            n.onset = max(0, n.onset + shift)
            n.offset = n.onset + note.duration
            candidates.append(n)

    # Try changing duration to adjacent grid levels
    levels = ['ghost', '16th', '8th', '4th']
    for level in levels:
        n = deepcopy(note)
        n.offset = n.onset + grids[level]
        n.grid_level = level
        candidates.append(n)

    return candidates


def perturb_note_pitch(note: Note) -> List[Note]:
    """Generate pitch perturbations: ±1 semitone, ±1 octave."""
    candidates = []
    for delta in [-1, 1, -12, 12]:
        n = deepcopy(note)
        n.pitch_midi = note.pitch_midi + delta
        n.pitch_hz = midi_to_hz(n.pitch_midi)
        candidates.append(n)
    return candidates


def perturb_note_pitch_continuous(note: Note, deltas=None) -> List[Note]:
    """Generate pitch perturbations in continuous space (sub-semitone)."""
    if deltas is None:
        deltas = [-12, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 12]
    candidates = []
    for delta in deltas:
        n = deepcopy(note)
        n.pitch_midi = note.pitch_midi + delta
        n.pitch_hz = midi_to_hz(n.pitch_midi)
        candidates.append(n)
    return candidates


# ─── Main Refinement Loop ────────────────────────────

def refine_transcription(
    notes: List[Tuple[float, float, float]],
    audio: np.ndarray,
    sr: int = 24000,
    bpm: Optional[float] = None,
    max_iterations: int = 3,
    note_confidences: Optional[List[float]] = None,
    confidence_threshold: float = 0.85,
    scoring: str = 'harmonics',
    verbose: bool = True,
) -> dict:
    """
    Two-pass Analysis-by-Synthesis refinement:
      Pass 1: Octave correction (+/-12 semitones)
      Pass 2: Fine-tuning (+/-0.25, +/-0.5, +/-1.0 semitones)

    Args:
        notes: raw transcription as (onset, offset, pitch_hz) tuples
        audio: original audio signal
        sr: sample rate
        bpm: beats per minute (auto-detected if None)
        max_iterations: max iterations per pass
        note_confidences: per-note softmax max (for gating)
        confidence_threshold: skip notes above this confidence
        scoring: 'harmonics' (new) or 'chroma' (legacy, for ablation)
        verbose: print progress

    Returns:
        dict with 'notes', 'notes_quantized', 'history', 'bpm', 'num_iterations'
    """
    import librosa

    note_objs = [Note(onset=n[0], offset=n[1], pitch_hz=n[2],
                      pitch_midi=hz_to_midi(n[2], quantize=False))
                 for n in notes]

    if not note_objs:
        return {'notes': [], 'history': [], 'bpm': bpm or 120.0}

    if bpm is None:
        bpm_audio = estimate_tempo(audio, sr)
        bpm_notes = estimate_tempo_from_notes(note_objs)
        bpm = (bpm_audio + bpm_notes) / 2
        if verbose:
            print(f"[AbS] Estimated BPM: {bpm:.1f}")

    # Pre-compute features once
    _hop = 512
    _n_fft = 4096
    if scoring == 'harmonics':
        stft = np.abs(librosa.stft(audio, n_fft=_n_fft, hop_length=_hop))
        score_fn = lambda note: score_note_harmonics(note, stft, sr, _hop, _n_fft)
    else:
        orig_chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=_hop)
        score_fn = lambda note: score_note_chroma(note, orig_chroma, sr, _hop)

    current = list(note_objs)
    history = []

    def should_skip(idx):
        if note_confidences is None or idx >= len(note_confidences):
            return False
        return note_confidences[idx] >= confidence_threshold

    # --- Pass 1: Octave correction ---
    if verbose:
        print("[AbS] Pass 1: Octave correction")

    for iteration in range(max_iterations):
        note_scores = [score_fn(n) for n in current]
        mean_score = float(np.mean(note_scores)) if note_scores else 0.0
        history.append({'pass': 1, 'iteration': iteration,
                        'mean_score': mean_score, 'num_notes': len(current)})

        indexed = sorted(enumerate(note_scores), key=lambda x: x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, _ in indexed[:n_to_fix]:
            if should_skip(idx):
                continue
            best = improved[idx]
            best_score = score_fn(best)
            for delta in [-12, 12]:
                cand = deepcopy(improved[idx])
                cand.pitch_midi = improved[idx].pitch_midi + delta
                cand.pitch_hz = midi_to_hz(cand.pitch_midi)
                s = score_fn(cand)
                if s > best_score:
                    best = cand
                    best_score = s
            if best is not improved[idx]:
                improved[idx] = best
                changes += 1

        if verbose:
            print(f"[AbS]   Pass 1 iter {iteration}: {changes} octave fixes")
        current = improved
        if changes == 0:
            break

    # --- Pass 2: Fine-tuning ---
    if verbose:
        print("[AbS] Pass 2: Fine pitch tuning")

    for iteration in range(max_iterations):
        note_scores = [score_fn(n) for n in current]
        mean_score = float(np.mean(note_scores)) if note_scores else 0.0
        history.append({'pass': 2, 'iteration': iteration,
                        'mean_score': mean_score, 'num_notes': len(current)})

        indexed = sorted(enumerate(note_scores), key=lambda x: x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, _ in indexed[:n_to_fix]:
            if should_skip(idx):
                continue
            best = improved[idx]
            best_score = score_fn(best)
            for cand in perturb_note_pitch_continuous(
                    improved[idx], deltas=[-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]):
                s = score_fn(cand)
                if s > best_score:
                    best = cand
                    best_score = s
            if best is not improved[idx]:
                improved[idx] = best
                changes += 1

        if verbose:
            print(f"[AbS]   Pass 2 iter {iteration}: {changes} pitch tweaks")
        current = improved
        if changes == 0:
            break

    refined_notes = [(n.onset, n.offset, n.pitch_hz) for n in current]
    quantized = quantize_notes(current, bpm)
    quantized_notes = [(n.onset, n.offset, n.pitch_hz) for n in quantized]

    return {
        'notes': refined_notes,
        'notes_quantized': quantized_notes,
        'notes_obj': current,
        'history': history,
        'bpm': bpm,
        'num_iterations': len(history),
    }


# ─── CLI for standalone testing ──────────────────────

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description="AbS Refinement")
    parser.add_argument('--audio', required=True, help='Path to audio file')
    parser.add_argument('--notes', required=True,
                        help='Path to notes JSON (list of [onset, offset, pitch_hz])')
    parser.add_argument('--bpm', type=float, default=None)
    parser.add_argument('--max-iter', type=int, default=5)
    parser.add_argument('--sr', type=int, default=24000)
    parser.add_argument('--output', default=None, help='Output refined notes JSON')
    args = parser.parse_args()

    import librosa
    audio, _ = librosa.load(args.audio, sr=args.sr, mono=True)

    with open(args.notes) as f:
        notes = json.load(f)

    result = refine_transcription(
        notes, audio, sr=args.sr, bpm=args.bpm,
        max_iterations=args.max_iter, verbose=True)

    print(f"\nRefined {len(notes)} → {len(result['notes'])} notes "
          f"over {result['num_iterations']} iterations")
    print(f"BPM: {result['bpm']:.1f}")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result['notes'], f, indent=2)
        print(f"Saved to {args.output}")
    else:
        out = args.notes.replace('.json', '_refined.json')
        with open(out, 'w') as f:
            json.dump(result['notes'], f, indent=2)
        print(f"Saved to {out}")
