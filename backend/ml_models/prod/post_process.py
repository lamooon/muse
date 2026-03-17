import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.spatial.distance import cosine
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F


# ============================================================
# STEP 1: TEMPO & BEAT DETECTION
# ============================================================

def detect_tempo_and_beats(audio_path: str) -> Dict:
    """
    Detect tempo, time signature, and beat grid.

    Returns:
        {
            'tempo': float (BPM),
            'beats': np.array (beat times in seconds),
            'downbeats': np.array (measure start times),
            'time_signature': tuple (numerator, denominator)
        }
    """
    print(f"\n{'=' * 70}")
    print("🎵 TEMPO & BEAT DETECTION")
    print(f"{'=' * 70}")

    # Load audio
    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    # 1. Estimate tempo
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
    print(f"  Tempo: {tempo:.1f} BPM")

    # 2. Estimate downbeats (measure boundaries)
    # Use onset strength for more accurate downbeat detection
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    pulse = librosa.beat.plp(onset_envelope=onset_env, sr=sr)

    # Find strong beats (likely downbeats)
    beats_samples = librosa.time_to_samples(beats, sr=sr)
    beat_strength = pulse[beats_samples]

    # Assume 4/4 time - every 4th beat is a downbeat
    # (You can make this smarter with actual time signature detection)
    downbeat_indices = np.arange(0, len(beats), 4)
    downbeats = beats[downbeat_indices]

    print(f"  Beats detected: {len(beats)}")
    print(f"  Downbeats: {len(downbeats)}")
    print(f"  Time signature: 4/4 (assumed)")

    return {
        'tempo': tempo,
        'beats': beats,
        'downbeats': downbeats,
        'time_signature': (4, 4),
        'sr': sr,
        'audio': y
    }


# ============================================================
# STEP 2: QUANTIZATION WITH MULTIPLE GRID SIZES
# ============================================================

def quantize_predictions_to_grid(
        predictions: Dict[str, np.ndarray],
        tempo_info: Dict,
        grids: List[str] = ['16th', '8th', 'quarter']
) -> Dict[str, pretty_midi.PrettyMIDI]:
    """
    Quantize model predictions to different musical grids.

    Args:
        predictions: {
            'bass': {
                'onset': (T, 40),  # Onset probabilities
                'frame': (T, 40),  # Frame probabilities
                'times': (T,)      # Time in seconds for each frame
            },
            'drums': {
                'onset': (T, 9),
                'frame': (T, 9),
                'times': (T,)
            }
        }
        tempo_info: Output from detect_tempo_and_beats()
        grids: Grid resolutions to try

    Returns:
        {'16th': PrettyMIDI, '8th': PrettyMIDI, ...}
    """
    print(f"\n{'=' * 70}")
    print("🎯 QUANTIZATION (Multi-Grid)")
    print(f"{'=' * 70}")

    tempo = tempo_info['tempo']
    beat_duration = 60.0 / tempo

    # Grid spacing in seconds
    grid_spacing = {
        '32nd': beat_duration / 8,
        '16th': beat_duration / 4,
        '8th': beat_duration / 2,
        'quarter': beat_duration,
        'half': beat_duration * 2
    }

    quantized_midis = {}

    for grid_name in grids:
        spacing = grid_spacing[grid_name]
        print(f"\n  Quantizing to {grid_name} notes ({spacing * 1000:.1f}ms grid)...")

        midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)

        # Bass track
        bass_program = 33  # Acoustic Bass
        bass_track = pretty_midi.Instrument(program=bass_program, name='Bass')

        bass_notes = extract_notes_from_predictions(
            onset_probs=predictions['bass']['onset'],
            frame_probs=predictions['bass']['frame'],
            times=predictions['bass']['times'],
            pitch_offset=28,  # MIDI_LOW
            onset_threshold=0.3,
            frame_threshold=0.4
        )

        quantized_bass = quantize_notes(bass_notes, spacing)
        for pitch, start, end, velocity in quantized_bass:
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start,
                end=end
            )
            bass_track.notes.append(note)

        print(f"    Bass: {len(quantized_bass)} notes")
        midi.instruments.append(bass_track)

        # Drum track
        drum_track = pretty_midi.Instrument(program=0, is_drum=True, name='Drums')

        drum_onset_probs = predictions['drums']['onset']
        drum_num_classes = drum_onset_probs.shape[-1]

        drum_notes = extract_drum_hits(
            onset_probs=drum_onset_probs,
            times=predictions['drums']['times'],
            threshold=0.4
        )

        quantized_drums = quantize_drum_hits(drum_notes, spacing)
        for drum_class, start, velocity in quantized_drums:
            # Map drum class to GM drum map
            pitch = map_drum_class_to_midi(drum_class, num_classes=drum_num_classes)
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start,
                end=start + 0.1  # Short duration for drums
            )
            drum_track.notes.append(note)

        print(f"    Drums: {len(quantized_drums)} hits")
        midi.instruments.append(drum_track)

        quantized_midis[grid_name] = midi

    return quantized_midis


def extract_notes_from_predictions(
        onset_probs: np.ndarray,
        frame_probs: np.ndarray,
        times: np.ndarray,
        pitch_offset: int,
        onset_threshold: float = 0.3,
        frame_threshold: float = 0.4
) -> List[Tuple[int, float, float, int]]:
    """
    Extract (pitch, start, end, velocity) tuples from model predictions.
    """
    notes = []
    T, num_pitches = onset_probs.shape

    for pitch_idx in range(num_pitches):
        # Find onset peaks
        onset_curve = onset_probs[:, pitch_idx]
        frame_curve = frame_probs[:, pitch_idx]

        # Simple peak detection
        is_onset = (onset_curve > onset_threshold) & \
                   (onset_curve > np.roll(onset_curve, 1)) & \
                   (onset_curve > np.roll(onset_curve, -1))

        onset_frames = np.where(is_onset)[0]

        for onset_frame in onset_frames:
            # Find note offset (where frame prob drops below threshold)
            offset_frame = onset_frame + 1
            while offset_frame < T and frame_curve[offset_frame] > frame_threshold:
                offset_frame += 1

            # Minimum note duration
            if offset_frame - onset_frame < 2:
                offset_frame = min(onset_frame + 2, T - 1)

            start_time = times[onset_frame]
            end_time = times[min(offset_frame, T - 1)]

            # Velocity from onset strength
            velocity = int(np.clip(onset_curve[onset_frame] * 127, 40, 127))

            pitch = pitch_offset + pitch_idx
            notes.append((pitch, start_time, end_time, velocity))

    return notes


def quantize_notes(
        notes: List[Tuple[int, float, float, int]],
        grid_size: float
) -> List[Tuple[int, float, float, int]]:
    """Snap note times to grid."""
    quantized = []

    for pitch, start, end, velocity in notes:
        # Snap start to grid
        q_start = round(start / grid_size) * grid_size

        # Snap duration to grid (minimum 1 subdivision)
        duration = max(end - start, grid_size)
        q_duration = round(duration / grid_size) * grid_size
        q_end = q_start + q_duration

        quantized.append((pitch, q_start, q_end, velocity))

    return quantized


def extract_drum_hits(
        onset_probs: np.ndarray,
        times: np.ndarray,
        threshold: float = 0.4
) -> List[Tuple[int, float, int]]:
    """Extract (drum_class, time, velocity) from predictions."""
    hits = []
    T, num_classes = onset_probs.shape

    for class_idx in range(num_classes):
        curve = onset_probs[:, class_idx]

        # Peak detection
        is_hit = (curve > threshold) & \
                 (curve > np.roll(curve, 1)) & \
                 (curve > np.roll(curve, -1))

        hit_frames = np.where(is_hit)[0]

        for frame in hit_frames:
            time = times[frame]
            velocity = int(np.clip(curve[frame] * 127, 40, 127))
            hits.append((class_idx, time, velocity))

    return hits


def quantize_drum_hits(
        hits: List[Tuple[int, float, int]],
        grid_size: float
) -> List[Tuple[int, float, int]]:
    """Snap drum hits to grid."""
    quantized = []

    for drum_class, time, velocity in hits:
        q_time = round(time / grid_size) * grid_size
        quantized.append((drum_class, q_time, velocity))

    return quantized


DRUM_MAP_9CLASS = {
    0: 36,  # Kick
    1: 38,  # Snare
    2: 42,  # Closed Hi-Hat
    3: 46,  # Open Hi-Hat
    4: 41,  # Low Tom
    5: 45,  # Mid Tom
    6: 48,  # High Tom
    7: 49,  # Crash
    8: 51,  # Ride
}

DRUM_MAP_5CLASS = {
    0: 36,  # kick
    1: 38,  # snare
    2: 42,  # hihat (closed)
    3: 45,  # tom (mid)
    4: 49,  # cymbal (crash)
}


def map_drum_class_to_midi(drum_class: int, num_classes: int = 9) -> int:
    """Map drum class index to GM MIDI pitch. Supports 9-class (v1) and 5-class (v2.2)."""
    if num_classes == 5:
        return DRUM_MAP_5CLASS.get(drum_class, 36)
    return DRUM_MAP_9CLASS.get(drum_class, 36)


# ============================================================
# STEP 3: FEATURE EXTRACTION FROM AUDIO
# ============================================================

def extract_audio_features(audio_path: str, sr: int = 22050) -> Dict:
    """
    Extract onset and pitch features from audio for comparison.
    No synthesis required - works directly on original audio.
    
    Returns:
        {
            'onsets': np.array of onset times in seconds,
            'pitches': np.array of (time, midi_pitch) tuples,
            'onset_envelope': onset strength envelope,
            'pitch_track': (times, frequencies, voiced_flag)
        }
    """
    print(f"  Extracting audio features...")
    
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    
    # 1. Onset detection
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr, onset_envelope=onset_env, backtrack=True
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)
    
    # 2. Pitch tracking using pyin (for melodic content like bass/vocals)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=librosa.note_to_hz('E1'),  # Bass low E
        fmax=librosa.note_to_hz('C5'),     # Upper range
        sr=sr
    )
    
    pitch_times = librosa.times_like(f0, sr=sr)
    
    # Convert Hz to MIDI pitches (only voiced frames)
    pitches = []
    for t, freq, voiced in zip(pitch_times, f0, voiced_flag):
        if voiced and freq > 0:
            midi_pitch = int(round(librosa.hz_to_midi(freq)))
            pitches.append((t, midi_pitch))
    
    print(f"    Onsets: {len(onset_times)}")
    print(f"    Pitched frames: {len(pitches)}")
    
    return {
        'onsets': onset_times,
        'pitches': pitches,
        'onset_envelope': onset_env,
        'pitch_track': (pitch_times, f0, voiced_flag),
        'sr': sr,
        'audio': y
    }


def extract_midi_features(midi: pretty_midi.PrettyMIDI) -> Dict:
    """
    Extract onset and pitch features from MIDI for comparison.
    
    Returns:
        {
            'onsets': np.array of note onset times,
            'pitches': list of (time, midi_pitch) tuples,
            'note_count': total notes
        }
    """
    onsets = []
    pitches = []
    
    for instrument in midi.instruments:
        for note in instrument.notes:
            onsets.append(note.start)
            pitches.append((note.start, note.pitch))
    
    onsets = np.array(sorted(onsets))
    pitches = sorted(pitches, key=lambda x: x[0])
    
    return {
        'onsets': onsets,
        'pitches': pitches,
        'note_count': len(pitches)
    }


# ============================================================
# STEP 4: FEATURE-BASED COMPARISON (NO SYNTHESIS REQUIRED)
# ============================================================

def compare_features_directly(
        audio_features: Dict,
        midi_features: Dict,
        onset_tolerance: float = 0.05,  # 50ms tolerance
        pitch_tolerance: int = 1        # ±1 semitone
) -> Dict[str, float]:
    """
    Compare audio features directly to MIDI features.
    No synthesis required - pure feature comparison.
    
    Returns metrics:
        - onset_precision: What fraction of MIDI onsets match audio onsets
        - onset_recall: What fraction of audio onsets are captured in MIDI
        - pitch_accuracy: How well MIDI pitches match audio pitch track
        - overall_score: Combined weighted score
    """
    audio_onsets = audio_features['onsets']
    midi_onsets = midi_features['onsets']
    audio_pitches = audio_features['pitches']
    midi_pitches = midi_features['pitches']
    
    # 1. Onset alignment (precision & recall)
    if len(midi_onsets) > 0 and len(audio_onsets) > 0:
        # Precision: MIDI onsets that match audio onsets
        matched_midi = 0
        for m_onset in midi_onsets:
            distances = np.abs(audio_onsets - m_onset)
            if distances.min() <= onset_tolerance:
                matched_midi += 1
        onset_precision = matched_midi / len(midi_onsets)
        
        # Recall: Audio onsets captured in MIDI
        matched_audio = 0
        for a_onset in audio_onsets:
            distances = np.abs(midi_onsets - a_onset)
            if distances.min() <= onset_tolerance:
                matched_audio += 1
        onset_recall = matched_audio / len(audio_onsets)
        
        # F1 score for onsets
        if onset_precision + onset_recall > 0:
            onset_f1 = 2 * (onset_precision * onset_recall) / (onset_precision + onset_recall)
        else:
            onset_f1 = 0.0
    else:
        onset_precision = 0.0
        onset_recall = 0.0
        onset_f1 = 0.0
    
    # 2. Pitch accuracy (for each MIDI note, check if audio has similar pitch nearby)
    if len(midi_pitches) > 0 and len(audio_pitches) > 0:
        audio_pitch_times = np.array([p[0] for p in audio_pitches])
        audio_pitch_values = np.array([p[1] for p in audio_pitches])
        
        pitch_matches = 0
        for m_time, m_pitch in midi_pitches:
            # Find nearby audio pitches (within 100ms)
            time_mask = np.abs(audio_pitch_times - m_time) < 0.1
            if time_mask.any():
                nearby_pitches = audio_pitch_values[time_mask]
                # Check if any nearby pitch is within tolerance
                if np.any(np.abs(nearby_pitches - m_pitch) <= pitch_tolerance):
                    pitch_matches += 1
        
        pitch_accuracy = pitch_matches / len(midi_pitches)
    else:
        pitch_accuracy = 0.0
    
    # 3. Rhythm correlation using onset envelopes
    onset_env = audio_features['onset_envelope']
    if len(midi_onsets) > 0:
        # Create a synthetic onset envelope from MIDI
        midi_onset_env = np.zeros_like(onset_env)
        hop_length = 512  # Default librosa hop
        sr = audio_features['sr']
        
        for onset_time in midi_onsets:
            frame = int(onset_time * sr / hop_length)
            if 0 <= frame < len(midi_onset_env):
                midi_onset_env[frame] = 1.0
        
        # Smooth MIDI envelope
        from scipy.ndimage import gaussian_filter1d
        midi_onset_env = gaussian_filter1d(midi_onset_env, sigma=2)
        
        # Normalize
        if onset_env.max() > 0:
            onset_env_norm = onset_env / onset_env.max()
        else:
            onset_env_norm = onset_env
        if midi_onset_env.max() > 0:
            midi_onset_env_norm = midi_onset_env / midi_onset_env.max()
        else:
            midi_onset_env_norm = midi_onset_env
        
        # Correlation
        rhythm_corr = np.corrcoef(onset_env_norm, midi_onset_env_norm)[0, 1]
        if np.isnan(rhythm_corr):
            rhythm_corr = 0.0
    else:
        rhythm_corr = 0.0
    
    # 4. Overall score (weighted combination)
    # Prioritize onset and pitch as requested
    overall_score = (
        0.35 * onset_f1 +
        0.40 * pitch_accuracy +
        0.25 * max(0, rhythm_corr)  # Clamp negative correlations
    )
    
    return {
        'onset_precision': onset_precision,
        'onset_recall': onset_recall,
        'onset_f1': onset_f1,
        'pitch_accuracy': pitch_accuracy,
        'rhythm_correlation': rhythm_corr,
        'overall_score': overall_score
    }


# ============================================================
# STEP 4B: ITERATIVE REFINEMENT LOOP
# ============================================================

# Default refinement configuration
REFINEMENT_CONFIG = {
    'score_threshold': 0.65,      # Target score to stop iterating
    'max_iterations': 5,          # Maximum refinement iterations
    'convergence_threshold': 0.02, # Stop if improvement is less than this
    
    # Threshold adjustment ranges
    'onset_threshold_range': (0.15, 0.5),   # Min/max onset threshold
    'frame_threshold_range': (0.2, 0.6),    # Min/max frame threshold
    'onset_step': 0.05,           # How much to adjust per iteration
    'frame_step': 0.05,
}


def iterative_refinement_loop(
        audio_path: str,
        transcribe_fn,  # Function that takes (audio_path, onset_thresh, frame_thresh) -> predictions
        initial_onset_threshold: float = 0.3,
        initial_frame_threshold: float = 0.4,
        config: Dict = None
) -> Dict:
    """
    Iteratively refine transcription by adjusting thresholds based on
    feature-based comparison scores.
    
    Args:
        audio_path: Path to original audio
        transcribe_fn: Function to call for transcription, signature:
                       transcribe_fn(audio_path, onset_thresh, frame_thresh) -> Dict with 'predictions'
        initial_onset_threshold: Starting onset threshold
        initial_frame_threshold: Starting frame threshold
        config: Override default REFINEMENT_CONFIG
    
    Returns:
        {
            'best_predictions': predictions from best iteration,
            'best_score': highest score achieved,
            'best_thresholds': (onset_thresh, frame_thresh),
            'iterations': list of iteration results,
            'converged': whether loop converged or hit max iterations
        }
    """
    if config is None:
        config = REFINEMENT_CONFIG.copy()
    
    print(f"\n{'=' * 70}")
    print("🔄 ITERATIVE REFINEMENT LOOP")
    print(f"{'=' * 70}")
    print(f"  Target score:     {config['score_threshold']:.2f}")
    print(f"  Max iterations:   {config['max_iterations']}")
    print(f"  Convergence:      {config['convergence_threshold']:.3f}")
    
    # Extract audio features once (expensive operation)
    audio_features = extract_audio_features(audio_path)
    
    # Track results
    iterations = []
    best_score = -1
    best_predictions = None
    best_thresholds = (initial_onset_threshold, initial_frame_threshold)
    
    onset_thresh = initial_onset_threshold
    frame_thresh = initial_frame_threshold
    prev_score = -1
    
    for i in range(config['max_iterations']):
        print(f"\n  Iteration {i + 1}/{config['max_iterations']}")
        print(f"    Thresholds: onset={onset_thresh:.2f}, frame={frame_thresh:.2f}")
        
        # Run transcription with current thresholds
        try:
            result = transcribe_fn(audio_path, onset_thresh, frame_thresh)
            predictions = result.get('predictions', result)
        except Exception as e:
            print(f"    ✗ Transcription failed: {e}")
            iterations.append({
                'iteration': i + 1,
                'thresholds': (onset_thresh, frame_thresh),
                'error': str(e)
            })
            continue
        
        # Create MIDI from predictions for comparison
        # (This assumes predictions has 'midi' or can be converted)
        if 'midi' in result:
            midi = result['midi']
        else:
            # Skip if no MIDI available
            print(f"    ⚠ No MIDI in result, skipping comparison")
            continue
        
        # Extract MIDI features and compare
        midi_features = extract_midi_features(midi)
        metrics = compare_features_directly(audio_features, midi_features)
        score = metrics['overall_score']
        
        print(f"    Score: {score:.3f} (onset_f1={metrics['onset_f1']:.3f}, pitch={metrics['pitch_accuracy']:.3f})")
        
        iterations.append({
            'iteration': i + 1,
            'thresholds': (onset_thresh, frame_thresh),
            'score': score,
            'metrics': metrics
        })
        
        # Track best
        if score > best_score:
            best_score = score
            best_predictions = predictions
            best_thresholds = (onset_thresh, frame_thresh)
        
        # Check stopping conditions
        if score >= config['score_threshold']:
            print(f"    ✓ Target score reached!")
            break
        
        improvement = score - prev_score
        if prev_score > 0 and improvement < config['convergence_threshold']:
            print(f"    ✓ Converged (improvement={improvement:.4f})")
            break
        
        prev_score = score
        
        # Adjust thresholds for next iteration
        # Strategy: If score is low, try both lowering thresholds (detect more)
        # and raising them (reduce false positives), keep the better one
        
        if metrics['onset_recall'] < 0.5:
            # Missing too many onsets - lower threshold
            onset_thresh = max(
                config['onset_threshold_range'][0],
                onset_thresh - config['onset_step']
            )
        elif metrics['onset_precision'] < 0.5:
            # Too many false positives - raise threshold
            onset_thresh = min(
                config['onset_threshold_range'][1],
                onset_thresh + config['onset_step']
            )
        
        if metrics['pitch_accuracy'] < 0.5:
            # Poor pitch accuracy - adjust frame threshold
            frame_thresh = max(
                config['frame_threshold_range'][0],
                frame_thresh - config['frame_step']
            )
    
    converged = (best_score >= config['score_threshold']) or (i > 0 and improvement < config['convergence_threshold'])
    
    print(f"\n  {'=' * 50}")
    print(f"  Best score: {best_score:.3f}")
    print(f"  Best thresholds: onset={best_thresholds[0]:.2f}, frame={best_thresholds[1]:.2f}")
    print(f"  Iterations: {len(iterations)}")
    print(f"  Converged: {converged}")
    print(f"  {'=' * 50}")
    
    return {
        'best_predictions': best_predictions,
        'best_score': best_score,
        'best_thresholds': best_thresholds,
        'iterations': iterations,
        'converged': converged,
        'audio_features': audio_features  # Cache for reuse
    }

def compare_audio(
        original: np.ndarray,
        synthesized: np.ndarray,
        sr: int = 22050
) -> Dict[str, float]:
    """
    Compare original and synthesized audio.

    Returns metrics:
        - spectral_similarity: Cosine similarity of mel spectrograms
        - onset_alignment: How well onsets match
        - rhythm_correlation: Correlation of onset envelopes
    """
    # Ensure same length
    min_len = min(len(original), len(synthesized))
    original = original[:min_len]
    synthesized = synthesized[:min_len]

    # 1. Mel spectrogram similarity
    mel_orig = librosa.feature.melspectrogram(y=original, sr=sr, n_mels=128)
    mel_synth = librosa.feature.melspectrogram(y=synthesized, sr=sr, n_mels=128)

    # Flatten and normalize
    mel_orig_flat = mel_orig.flatten()
    mel_synth_flat = mel_synth.flatten()

    spectral_sim = 1 - cosine(mel_orig_flat, mel_synth_flat)

    # 2. Onset detection correlation
    onset_orig = librosa.onset.onset_strength(y=original, sr=sr)
    onset_synth = librosa.onset.onset_strength(y=synthesized, sr=sr)

    # Align lengths
    min_onset_len = min(len(onset_orig), len(onset_synth))
    onset_orig = onset_orig[:min_onset_len]
    onset_synth = onset_synth[:min_onset_len]

    rhythm_corr = np.corrcoef(onset_orig, onset_synth)[0, 1]

    # 3. Onset alignment (DTW)
    try:
        _, wp = librosa.sequence.dtw(onset_orig, onset_synth)
        onset_alignment = 1.0 / (1.0 + np.std(np.diff(wp[:, 0] - wp[:, 1])))
    except:
        onset_alignment = 0.0

    return {
        'spectral_similarity': spectral_sim,
        'rhythm_correlation': rhythm_corr,
        'onset_alignment': onset_alignment,
        'overall_score': (spectral_sim + rhythm_corr + onset_alignment) / 3
    }


# ============================================================
# STEP 5: MAIN LOOP (FEATURE-BASED, NO SYNTHESIS)
# ============================================================

def analysis_by_synthesis_loop(
        audio_path: str,
        bass_predictions: Dict = None,
        drum_predictions: Dict = None,
        vocal_predictions: Dict = None,
        output_dir: str = "./synthesis_results"
) -> Dict:
    """
    Complete analysis-by-synthesis pipeline using FEATURE-BASED comparison.
    No synthesis required - compares extracted features directly.

    Args:
        audio_path: Path to original audio file
        bass_predictions: Bass predictions dict (optional)
        drum_predictions: Drum predictions dict (optional)
        vocal_predictions: Vocal predictions dict (optional)
        output_dir: Directory to save output files

    Returns:
        {
            'tempo': detected BPM,
            'best_grid': name of best quantization grid,
            'best_score': score of best grid,
            'grids': {
                '32nd': {'midi': ..., 'midi_path': ..., 'metrics': ...},
                '16th': {...},
                ...
            }
        }
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Collect available predictions (exclude missing stems)
    predictions = {}
    if bass_predictions is not None:
        predictions['bass'] = bass_predictions
    if drum_predictions is not None:
        predictions['drums'] = drum_predictions
    if vocal_predictions is not None:
        predictions['vocals'] = vocal_predictions

    if not predictions:
        print("⚠ No predictions provided, skipping analysis-by-synthesis")
        return {
            'tempo': 120,  # fallback
            'best_grid': None,
            'best_score': 0.0,
            'grids': {}
        }

    print(f"\n{'=' * 70}")
    print("🔬 ANALYSIS-BY-SYNTHESIS (Feature-Based)")
    print(f"{'=' * 70}")
    print(f"  Stems available: {list(predictions.keys())}")

    # Step 1: Tempo detection
    tempo_info = detect_tempo_and_beats(audio_path)
    detected_tempo = tempo_info['tempo']

    # Step 2: Extract audio features for comparison
    print(f"\n  Extracting reference features from original audio...")
    audio_features = extract_audio_features(audio_path)

    # Step 3: Quantize to multiple grids (including 32nd)
    quantized_midis = quantize_predictions_to_grid(
        predictions,
        tempo_info,
        grids=['32nd', '16th', '8th', 'quarter']
    )

    # Step 4: Compare each grid using feature-based metrics
    print(f"\n{'=' * 70}")
    print("📊 FEATURE-BASED COMPARISON")
    print(f"{'=' * 70}")

    results = {}

    for grid_name, midi in quantized_midis.items():
        print(f"\n  Grid: {grid_name}")

        # Save MIDI
        midi_path = os.path.join(output_dir, f"transcription_{grid_name}.mid")
        midi.write(midi_path)
        print(f"    MIDI saved: {midi_path}")

        # Extract MIDI features
        midi_features = extract_midi_features(midi)
        print(f"    MIDI notes: {midi_features['note_count']}")

        # Compare features directly (no synthesis!)
        metrics = compare_features_directly(audio_features, midi_features)

        print(f"    Metrics:")
        print(f"      Onset F1:           {metrics['onset_f1']:.3f}")
        print(f"      Pitch accuracy:     {metrics['pitch_accuracy']:.3f}")
        print(f"      Rhythm correlation: {metrics['rhythm_correlation']:.3f}")
        print(f"      Overall score:      {metrics['overall_score']:.3f}")

        results[grid_name] = {
            'midi': midi,
            'midi_path': midi_path,
            'metrics': metrics
        }

    # Find best grid
    best_grid = None
    best_score = -1

    if results:
        best_grid = max(results.keys(), key=lambda g: results[g]['metrics']['overall_score'])
        best_score = results[best_grid]['metrics']['overall_score']

        print(f"\n{'=' * 70}")
        print(f"🏆 BEST QUANTIZATION: {best_grid}")
        print(f"   Score: {best_score:.3f}")
        print(f"   Tempo: {detected_tempo:.1f} BPM")
        print(f"{'=' * 70}")

        # Save best as the primary output
        best_midi_path = os.path.join(output_dir, "transcription_BEST.mid")
        results[best_grid]['midi'].write(best_midi_path)
        print(f"   Saved: {best_midi_path}")

    return {
        'tempo': detected_tempo,
        'tempo_info': tempo_info,
        'best_grid': best_grid,
        'best_score': best_score,
        'grids': results,
        'audio_features': audio_features
    }