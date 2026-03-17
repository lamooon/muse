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
    pitch_midi: int   # MIDI note number
    grid_level: str = 'raw'  # 'raw', '4th', '8th', '16th', 'ghost'

    @property
    def duration(self):
        return self.offset - self.onset

    def to_tuple(self):
        return (self.onset, self.offset, self.pitch_hz)


def hz_to_midi(hz):
    if hz <= 0:
        return 0
    return int(round(69 + 12 * np.log2(hz / 440.0)))


def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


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


# ─── Comparison Metrics ──────────────────────────────

def compute_spectral_distance(original: np.ndarray, synthesized: np.ndarray,
                              sr: int = 24000, hop: int = 512,
                              n_fft: int = 2048,
                              orig_mel_db=None, orig_onset=None,
                              orig_chroma=None) -> dict:
    """
    Compare original vs synthesized audio using multiple spectral metrics.
    Returns per-frame distances and aggregate scores.

    Pass orig_mel_db / orig_onset / orig_chroma (pre-computed from the original
    audio once per track) to skip recomputing them on every candidate call.
    """
    import librosa

    min_len = min(len(original), len(synthesized))
    synth = synthesized[:min_len]

    # ── Mel spectrogram ──────────────────────────────────────────────────────
    if orig_mel_db is None:
        S_orig = librosa.feature.melspectrogram(y=original[:min_len], sr=sr,
                                                n_fft=n_fft, hop_length=hop,
                                                n_mels=80)
        _orig_mel_db = librosa.power_to_db(S_orig + 1e-10)
    else:
        _orig_mel_db = orig_mel_db

    S_synth = librosa.feature.melspectrogram(y=synth, sr=sr, n_fft=n_fft,
                                             hop_length=hop, n_mels=80)
    S_synth_db = librosa.power_to_db(S_synth + 1e-10)
    min_mel = min(_orig_mel_db.shape[1], S_synth_db.shape[1])
    frame_dist = np.mean(np.abs(_orig_mel_db[:, :min_mel] - S_synth_db[:, :min_mel]),
                         axis=0)

    # ── Onset correlation ────────────────────────────────────────────────────
    if orig_onset is None:
        _orig_onset = librosa.onset.onset_strength(y=original[:min_len],
                                                   sr=sr, hop_length=hop)
    else:
        _orig_onset = orig_onset
    onset_synth = librosa.onset.onset_strength(y=synth, sr=sr, hop_length=hop)
    min_onset = min(len(_orig_onset), len(onset_synth))
    onset_corr = np.corrcoef(_orig_onset[:min_onset], onset_synth[:min_onset])[0, 1]

    # ── Chroma distance ───────────────────────────────────────────────────────
    if orig_chroma is None:
        _orig_chroma = librosa.feature.chroma_cqt(y=original[:min_len],
                                                  sr=sr, hop_length=hop)
    else:
        _orig_chroma = orig_chroma
    C_synth = librosa.feature.chroma_cqt(y=synth, sr=sr, hop_length=hop)
    min_chroma = min(_orig_chroma.shape[1], C_synth.shape[1])
    chroma_dist = np.mean(np.abs(_orig_chroma[:, :min_chroma] - C_synth[:, :min_chroma]))

    onset_corr_val = float(onset_corr) if not np.isnan(onset_corr) else 0.0
    return {
        'mel_l1': float(np.mean(frame_dist)),
        'mel_frame_dist': frame_dist,
        'onset_correlation': onset_corr_val,
        'chroma_distance': float(chroma_dist),
        'total_score': (float(np.mean(frame_dist))
                        - onset_corr_val * 10
                        + float(chroma_dist) * 5),
    }


def score_per_note(notes: List[Note], frame_dist: np.ndarray,
                   sr: int = 24000, hop: int = 512) -> List[float]:
    """Score each note by the spectral distance in its time region."""
    scores = []
    for note in notes:
        start_frame = int(note.onset * sr / hop)
        end_frame = int(note.offset * sr / hop)
        start_frame = max(0, min(start_frame, len(frame_dist) - 1))
        end_frame = max(start_frame + 1, min(end_frame, len(frame_dist)))
        scores.append(float(np.mean(frame_dist[start_frame:end_frame])))
    return scores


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


# ─── Main Refinement Loop ────────────────────────────

def refine_transcription(
    notes: List[Tuple[float, float, float]],  # (onset_sec, offset_sec, pitch_hz)
    audio: np.ndarray,
    sr: int = 24000,
    bpm: Optional[float] = None,
    max_iterations: int = 3,
    improvement_threshold: float = 0.5,
    note_confidences: Optional[List[float]] = None,
    confidence_threshold: float = 0.85,
    timing_perturbations: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Analysis-by-Synthesis refinement loop.

    Args:
        notes: raw transcription as (onset, offset, pitch_hz) tuples
        audio: original audio signal
        sr: sample rate
        bpm: beats per minute (auto-detected if None)
        max_iterations: maximum refinement iterations
        improvement_threshold: minimum score improvement to continue
        verbose: print progress

    Returns:
        dict with 'notes' (refined), 'history' (scores per iteration),
        'bpm', 'grid_levels'
    """
    # Convert to Note objects
    note_objs = [Note(onset=n[0], offset=n[1], pitch_hz=n[2],
                      pitch_midi=hz_to_midi(n[2]))
                 for n in notes]

    if not note_objs:
        return {'notes': [], 'history': [], 'bpm': bpm or 120.0}

    # Estimate tempo
    if bpm is None:
        bpm_audio = estimate_tempo(audio, sr)
        bpm_notes = estimate_tempo_from_notes(note_objs)
        bpm = (bpm_audio + bpm_notes) / 2
        if verbose:
            print(f"[AbS] Estimated BPM: {bpm:.1f} "
                  f"(audio={bpm_audio:.1f}, notes={bpm_notes:.1f})")

    # Start from raw model predictions — quantize after AbS (grid snap is for
    # sheet music / frontend, not for the refinement signal itself)
    current = list(note_objs)
    duration = len(audio) / sr

    # Pre-compute original audio features once; reused across all iterations
    # and all candidate evaluations (avoids O(iter × notes × candidates) recomputation)
    import librosa
    _hop = 512
    orig_mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(y=audio, sr=sr, hop_length=_hop, n_mels=80) + 1e-10)
    orig_onset = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=_hop)
    orig_chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=_hop)

    history = []

    for iteration in range(max_iterations):
        # Step 2: Synthesize
        synth = synthesize_notes(current, duration, sr)

        # Step 3: Compare (pass pre-computed original features)
        metrics = compute_spectral_distance(audio, synth, sr,
                                            orig_mel_db=orig_mel_db,
                                            orig_onset=orig_onset,
                                            orig_chroma=orig_chroma)
        score = metrics['total_score']
        history.append({
            'iteration': iteration,
            'score': score,
            'mel_l1': metrics['mel_l1'],
            'onset_corr': metrics['onset_correlation'],
            'chroma_dist': metrics['chroma_distance'],
            'num_notes': len(current),
        })

        if verbose:
            print(f"[AbS] Iter {iteration}: score={score:.3f} "
                  f"(mel={metrics['mel_l1']:.2f}, "
                  f"onset_corr={metrics['onset_correlation']:.3f}, "
                  f"chroma={metrics['chroma_distance']:.3f}), "
                  f"notes={len(current)}")

        # Check convergence
        if iteration > 0:
            prev_score = history[-2]['score']
            if prev_score - score < improvement_threshold:
                if verbose:
                    print(f"[AbS] Converged at iteration {iteration} "
                          f"(improvement {prev_score - score:.3f} < {improvement_threshold})")
                break

        # Step 4: Score each note
        note_scores = score_per_note(current, metrics['mel_frame_dist'], sr)

        # Step 5: Perturb worst-fitting notes
        # Sort by score (worst first), try to fix top 30%
        indexed = sorted(enumerate(note_scores), key=lambda x: -x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, note_score in indexed[:n_to_fix]:
            # Skip notes the model was already confident about — they're likely correct
            if (note_confidences is not None and idx < len(note_confidences)
                    and note_confidences[idx] >= confidence_threshold):
                continue

            best_candidate = improved[idx]
            best_score = note_score

            # Try timing perturbations (disabled by default — vocals are not grid-aligned)
            if timing_perturbations:
                for candidate in perturb_note_timing(improved[idx], bpm):
                    test = deepcopy(improved)
                    test[idx] = candidate
                    test_synth = synthesize_notes(test, duration, sr)
                    test_metrics = compute_spectral_distance(audio, test_synth, sr,
                                                             orig_mel_db=orig_mel_db,
                                                             orig_onset=orig_onset,
                                                             orig_chroma=orig_chroma)
                    if test_metrics['total_score'] < score:
                        local_scores = score_per_note(test, test_metrics['mel_frame_dist'], sr)
                        if local_scores[idx] < best_score:
                            best_candidate = candidate
                            best_score = local_scores[idx]

            # Try pitch perturbations
            for candidate in perturb_note_pitch(improved[idx]):
                test = deepcopy(improved)
                test[idx] = candidate
                test_synth = synthesize_notes(test, duration, sr)
                test_metrics = compute_spectral_distance(audio, test_synth, sr,
                                                         orig_mel_db=orig_mel_db,
                                                         orig_onset=orig_onset,
                                                         orig_chroma=orig_chroma)
                if test_metrics['total_score'] < score:
                    local_scores = score_per_note(test, test_metrics['mel_frame_dist'], sr)
                    if local_scores[idx] < best_score:
                        best_candidate = candidate
                        best_score = local_scores[idx]

            if best_candidate is not improved[idx]:
                improved[idx] = best_candidate
                changes += 1

        if verbose:
            print(f"[AbS]   → {changes} notes refined")

        if changes == 0:
            if verbose:
                print(f"[AbS] No improvements found, stopping.")
            break

        current = improved

    # Final output — raw refined notes for evaluation; quantized for sheet music
    refined_notes = [(n.onset, n.offset, n.pitch_hz) for n in current]
    quantized = quantize_notes(current, bpm)
    quantized_notes = [(n.onset, n.offset, n.pitch_hz) for n in quantized]

    return {
        'notes': refined_notes,           # use for evaluation metrics
        'notes_quantized': quantized_notes,  # use for sheet music / frontend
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
