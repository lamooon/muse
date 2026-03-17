"""
Analysis-by-Synthesis (AbS) Refinement Loop for Bass Transcription.

Hypothesis: like human practice (transcribe -> listen back -> correct -> repeat),
iterative comparison of synthesized transcription vs original audio can refine
onset timing, pitch, and note boundaries.

Pipeline:
  1. Quantize raw notes to musical grid (4th, 8th, 16th, ghost)
  2. Synthesize audio from quantized notes (bass-appropriate: saw + LPF + ADSR)
  3. Compare synthesis vs original (spectral + onset energy, bass freq focus)
  4. Perturb poorly-fitting notes (timing, pitch, remove)
  5. Keep improvements, repeat until convergence

Adapted from vocal AbS (src/refine.py) with bass-specific:
  - Velocity field on Note dataclass (bass dynamics matter more)
  - Bass synthesizer: band-limited saw + 2kHz LPF + ADSR envelope
  - Mel comparison focused on bass range (fmin=30Hz, fmax=2000Hz)
  - Chroma CQT with fmin=E1 (41.2Hz) for bass range
  - Per-note scoring normalized by note duration (bugfix from vocal)
  - Downbeat preference in quantization

Usage:
    from bass_refine import refine_bass_transcription
    refined = refine_bass_transcription(notes, audio, sr=22050, bpm=120)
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
    velocity: int = 100  # 0-127, bass dynamics matter more than vocal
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


# --- Tempo Estimation ----------------------------------------

def estimate_tempo(audio, sr=22050):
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


# --- Quantization --------------------------------------------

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


def _is_downbeat(onset: float, bpm: float) -> bool:
    """Check if an onset falls on a downbeat (beat 1 of a bar in 4/4)."""
    bar_duration = 4 * (60.0 / bpm)  # 4 beats per bar
    if bar_duration <= 0:
        return False
    position_in_bar = onset % bar_duration
    # Within 1/16th note of the downbeat counts
    tolerance = (60.0 / bpm) / 4
    return position_in_bar < tolerance or (bar_duration - position_in_bar) < tolerance


def quantize_notes(notes: List[Note], bpm: float,
                   grid_levels=('4th', '8th', '16th', 'ghost')) -> List[Note]:
    """
    Quantize note onsets/offsets to the finest matching grid level.
    Each note gets assigned the grid level that best matches its duration.
    Onsets snap to the finest grid.
    Bass-specific: prefer downbeat alignment (small bias toward beat boundaries).
    """
    grids = get_grid_durations(bpm)
    finest_grid = grids[grid_levels[-1]]
    beat_grid = grids['4th']

    quantized = []
    for note in notes:
        n = deepcopy(note)

        # Snap onset to finest grid
        snapped_fine = snap_to_grid(n.onset, finest_grid)

        # Bass preference: if close to a beat boundary, snap to beat instead
        snapped_beat = snap_to_grid(n.onset, beat_grid)
        beat_dist = abs(n.onset - snapped_beat)
        fine_dist = abs(n.onset - snapped_fine)

        # Prefer downbeat if within a 16th note of it
        sixteenth = grids['16th']
        if beat_dist < sixteenth and beat_dist <= fine_dist * 1.5:
            n.onset = snapped_beat
        else:
            n.onset = snapped_fine

        # Classify duration -> grid level
        dur = note.duration
        best_level = grid_levels[-1]
        best_diff = float('inf')
        best_dur = grids[grid_levels[-1]]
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


# --- Synthesis ------------------------------------------------

def _simple_lowpass(signal: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    """
    Apply a simple 1-pole IIR low-pass filter.
    Good enough for synthesis comparison; avoids scipy dependency.
    """
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    out = np.empty_like(signal)
    out[0] = alpha * signal[0]
    for i in range(1, len(signal)):
        out[i] = out[i - 1] + alpha * (signal[i] - out[i - 1])
    return out


def _make_adsr_envelope(num_samples: int, sr: int,
                        attack_sec: float = 0.010,
                        decay_sec: float = 0.050,
                        sustain_level: float = 0.7,
                        release_sec: float = 0.030) -> np.ndarray:
    """Generate an ADSR envelope for bass notes."""
    env = np.ones(num_samples, dtype=np.float32)

    attack_samples = min(int(attack_sec * sr), num_samples)
    decay_samples = min(int(decay_sec * sr), num_samples - attack_samples)
    release_samples = min(int(release_sec * sr), num_samples // 4)

    # Attack: 0 -> 1
    if attack_samples > 0:
        env[:attack_samples] = np.linspace(0, 1, attack_samples)

    # Decay: 1 -> sustain_level
    if decay_samples > 0:
        decay_start = attack_samples
        decay_end = decay_start + decay_samples
        env[decay_start:decay_end] = np.linspace(1, sustain_level, decay_samples)

    # Sustain: hold at sustain_level
    sustain_start = attack_samples + decay_samples
    if sustain_start < num_samples - release_samples:
        env[sustain_start:num_samples - release_samples] = sustain_level

    # Release: sustain_level -> 0
    if release_samples > 0:
        env[-release_samples:] = np.linspace(sustain_level, 0, release_samples)

    return env


def synthesize_notes(notes: List[Note], duration_sec: float,
                     sr: int = 22050) -> np.ndarray:
    """
    Synthesize audio from note events using a bass-appropriate synth.

    Bass synth: band-limited sawtooth (8 harmonics) with:
      - Low-pass filter at 2kHz (bass is lower register)
      - ADSR envelope: attack=10ms, decay=50ms, sustain=0.7, release=30ms
      - Amplitude 0.4
    """
    num_samples = int(duration_sec * sr)
    audio = np.zeros(num_samples, dtype=np.float32)

    for note in notes:
        start = int(note.onset * sr)
        end = min(int(note.offset * sr), num_samples)
        if start >= end or note.pitch_hz <= 0:
            continue

        n_samp = end - start
        t = np.arange(n_samp) / sr
        freq = note.pitch_hz

        # Band-limited sawtooth (first 8 harmonics)
        wave = np.zeros(n_samp, dtype=np.float64)
        for k in range(1, 9):
            if k * freq > sr / 2:
                break
            wave += ((-1) ** (k + 1)) * np.sin(2 * np.pi * k * freq * t) / k
        wave *= 2 / np.pi

        # Low-pass filter at 2kHz (bass-specific)
        wave = _simple_lowpass(wave, 2000.0, sr)

        # ADSR envelope (bass-specific: attack=10ms, decay=50ms, sustain=0.7, release=30ms)
        env = _make_adsr_envelope(n_samp, sr,
                                  attack_sec=0.010,
                                  decay_sec=0.050,
                                  sustain_level=0.7,
                                  release_sec=0.030)

        # Apply velocity scaling (0-127 -> 0.3-1.0 range)
        vel_scale = 0.3 + 0.7 * (note.velocity / 127.0)

        wave *= env * 0.4 * vel_scale  # amplitude 0.4

        audio[start:end] += wave.astype(np.float32)

    return audio


# --- Comparison Metrics ---------------------------------------

def compute_spectral_distance(original: np.ndarray, synthesized: np.ndarray,
                              sr: int = 22050, hop: int = 512,
                              n_fft: int = 2048) -> dict:
    """
    Compare original vs synthesized audio using multiple spectral metrics.
    Returns per-frame distances and aggregate scores.

    Bass-specific: mel range fmin=30Hz fmax=2000Hz, chroma fmin=E1 (41.2Hz).
    """
    import librosa

    # Align lengths
    min_len = min(len(original), len(synthesized))
    orig = original[:min_len]
    synth = synthesized[:min_len]

    # Mel spectrograms (bass-focused: fmin=30Hz, fmax=2000Hz)
    S_orig = librosa.feature.melspectrogram(y=orig, sr=sr, n_fft=n_fft,
                                            hop_length=hop, n_mels=80,
                                            fmin=30.0, fmax=2000.0)
    S_synth = librosa.feature.melspectrogram(y=synth, sr=sr, n_fft=n_fft,
                                             hop_length=hop, n_mels=80,
                                             fmin=30.0, fmax=2000.0)

    S_orig_db = librosa.power_to_db(S_orig + 1e-10)
    S_synth_db = librosa.power_to_db(S_synth + 1e-10)

    # L1 distance per frame
    frame_dist = np.mean(np.abs(S_orig_db - S_synth_db), axis=0)

    # Onset strength correlation
    onset_orig = librosa.onset.onset_strength(y=orig, sr=sr, hop_length=hop)
    onset_synth = librosa.onset.onset_strength(y=synth, sr=sr, hop_length=hop)
    min_frames = min(len(onset_orig), len(onset_synth))
    onset_corr = np.corrcoef(onset_orig[:min_frames],
                              onset_synth[:min_frames])[0, 1]

    # Pitch contour distance (chroma CQT with bass fmin=E1=41.2Hz)
    C_orig = librosa.feature.chroma_cqt(y=orig, sr=sr, hop_length=hop,
                                         fmin=41.2)
    C_synth = librosa.feature.chroma_cqt(y=synth, sr=sr, hop_length=hop,
                                          fmin=41.2)
    min_frames = min(C_orig.shape[1], C_synth.shape[1])
    chroma_dist = np.mean(np.abs(C_orig[:, :min_frames] - C_synth[:, :min_frames]))

    # Total score: mel_l1 - 10*onset_corr + 5*chroma_dist (same formula as vocal)
    onset_corr_safe = float(onset_corr) if not np.isnan(onset_corr) else 0.0

    return {
        'mel_l1': float(np.mean(frame_dist)),
        'mel_frame_dist': frame_dist,
        'onset_correlation': onset_corr_safe,
        'chroma_distance': float(chroma_dist),
        'total_score': float(np.mean(frame_dist)) - onset_corr_safe * 10 + float(chroma_dist) * 5,
    }


def score_per_note(notes: List[Note], frame_dist: np.ndarray,
                   sr: int = 22050, hop: int = 512) -> List[float]:
    """
    Score each note by the spectral distance in its time region.
    FIXED vs vocal: normalize by note duration in frames to avoid
    penalizing longer notes disproportionately.
    """
    scores = []
    for note in notes:
        start_frame = int(note.onset * sr / hop)
        end_frame = int(note.offset * sr / hop)
        start_frame = max(0, min(start_frame, len(frame_dist) - 1))
        end_frame = max(start_frame + 1, min(end_frame, len(frame_dist)))
        score = np.mean(frame_dist[start_frame:end_frame]) / max(end_frame - start_frame, 1)
        scores.append(float(score))
    return scores


# --- Perturbation Strategies ----------------------------------

def perturb_note_timing(note: Note, bpm: float, direction: int = 0) -> List[Note]:
    """Generate timing perturbations for a note."""
    grids = get_grid_durations(bpm)
    candidates = []

    # Try shifting onset by +/-1 grid step at each level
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
    """Generate pitch perturbations: +/-1 semitone, +/-1 octave."""
    candidates = []
    for delta in [-1, 1, -12, 12]:
        n = deepcopy(note)
        n.pitch_midi = note.pitch_midi + delta
        n.pitch_hz = midi_to_hz(n.pitch_midi)
        candidates.append(n)
    return candidates


# --- Main Refinement Loop -------------------------------------

def refine_bass_transcription(
    notes: List[Tuple[float, float, float]],  # (onset_sec, offset_sec, pitch_hz)
    audio: np.ndarray,
    sr: int = 22050,
    bpm: Optional[float] = None,
    max_iterations: int = 5,
    improvement_threshold: float = 0.5,
    verbose: bool = True,
) -> dict:
    """
    Analysis-by-Synthesis refinement loop for bass transcription.

    Args:
        notes: raw transcription as (onset, offset, pitch_hz) tuples
        audio: original audio signal
        sr: sample rate (default 22050Hz, matches bass HCQT processing)
        bpm: beats per minute (auto-detected if None)
        max_iterations: maximum refinement iterations
        improvement_threshold: minimum score improvement to continue
        verbose: print progress

    Returns:
        dict with 'notes' (refined), 'history' (scores per iteration),
        'bpm', 'num_iterations'
    """
    # Convert to Note objects
    note_objs = [Note(onset=n[0], offset=n[1], pitch_hz=n[2],
                      pitch_midi=hz_to_midi(n[2]))
                 for n in notes]

    if not note_objs:
        return {'notes': [], 'history': [], 'bpm': bpm or 120.0, 'num_iterations': 0}

    # Estimate tempo
    if bpm is None:
        bpm_audio = estimate_tempo(audio, sr)
        bpm_notes = estimate_tempo_from_notes(note_objs)
        bpm = (bpm_audio + bpm_notes) / 2
        if verbose:
            print(f"[Bass AbS] Estimated BPM: {bpm:.1f} "
                  f"(audio={bpm_audio:.1f}, notes={bpm_notes:.1f})")

    # Step 1: Initial quantization
    current = quantize_notes(note_objs, bpm)
    duration = len(audio) / sr

    history = []

    for iteration in range(max_iterations):
        # Step 2: Synthesize
        synth = synthesize_notes(current, duration, sr)

        # Step 3: Compare
        metrics = compute_spectral_distance(audio, synth, sr)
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
            print(f"[Bass AbS] Iter {iteration}: score={score:.3f} "
                  f"(mel={metrics['mel_l1']:.2f}, "
                  f"onset_corr={metrics['onset_correlation']:.3f}, "
                  f"chroma={metrics['chroma_distance']:.3f}), "
                  f"notes={len(current)}")

        # Check convergence
        if iteration > 0:
            prev_score = history[-2]['score']
            if prev_score - score < improvement_threshold:
                if verbose:
                    print(f"[Bass AbS] Converged at iteration {iteration} "
                          f"(improvement {prev_score - score:.3f} < {improvement_threshold})")
                break

        # Step 4: Score each note (normalized by duration -- bugfix from vocal)
        note_scores = score_per_note(current, metrics['mel_frame_dist'], sr)

        # Step 5: Perturb worst-fitting notes
        # Sort by score (worst first), try to fix top 30%
        indexed = sorted(enumerate(note_scores), key=lambda x: -x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, note_score in indexed[:n_to_fix]:
            best_candidate = improved[idx]
            best_score = note_score

            # Try timing perturbations
            for candidate in perturb_note_timing(improved[idx], bpm):
                test = deepcopy(improved)
                test[idx] = candidate
                test_synth = synthesize_notes(test, duration, sr)
                test_metrics = compute_spectral_distance(audio, test_synth, sr)
                if test_metrics['total_score'] < score:
                    # Also check this note's local score improved
                    local_scores = score_per_note(test, test_metrics['mel_frame_dist'], sr)
                    if local_scores[idx] < best_score:
                        best_candidate = candidate
                        best_score = local_scores[idx]

            # Try pitch perturbations
            for candidate in perturb_note_pitch(improved[idx]):
                test = deepcopy(improved)
                test[idx] = candidate
                test_synth = synthesize_notes(test, duration, sr)
                test_metrics = compute_spectral_distance(audio, test_synth, sr)
                if test_metrics['total_score'] < score:
                    local_scores = score_per_note(test, test_metrics['mel_frame_dist'], sr)
                    if local_scores[idx] < best_score:
                        best_candidate = candidate
                        best_score = local_scores[idx]

            if best_candidate is not improved[idx]:
                improved[idx] = best_candidate
                changes += 1

        if verbose:
            print(f"[Bass AbS]   -> {changes} notes refined")

        if changes == 0:
            if verbose:
                print(f"[Bass AbS] No improvements found, stopping.")
            break

        current = improved

    # Final output
    refined_notes = [(n.onset, n.offset, n.pitch_hz) for n in current]

    return {
        'notes': refined_notes,
        'notes_obj': current,
        'history': history,
        'bpm': bpm,
        'num_iterations': len(history),
    }


# --- CLI for standalone testing -------------------------------

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Bass AbS Refinement")
    parser.add_argument('--audio', required=True, help='Path to audio file')
    parser.add_argument('--notes', required=True,
                        help='Path to notes JSON (list of [onset, offset, pitch_hz])')
    parser.add_argument('--bpm', type=float, default=None)
    parser.add_argument('--max-iter', type=int, default=5)
    parser.add_argument('--sr', type=int, default=22050,
                        help='Sample rate (default 22050, also supports 16000/24000)')
    parser.add_argument('--output', default=None, help='Output refined notes JSON')
    args = parser.parse_args()

    import librosa
    audio, _ = librosa.load(args.audio, sr=args.sr, mono=True)

    with open(args.notes) as f:
        notes = json.load(f)

    result = refine_bass_transcription(
        notes, audio, sr=args.sr, bpm=args.bpm,
        max_iterations=args.max_iter, verbose=True)

    print(f"\nRefined {len(notes)} -> {len(result['notes'])} notes "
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
