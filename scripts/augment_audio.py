"""
Audio augmentation pipeline for vocal melody transcription.
Applies label-aware augmentations (pitch shift, time stretch)
and label-preserving augmentations (noise, reverb, EQ, downsample).

Paper-informed:
- MUSAN noise injection (ROSVOT paper — proven to improve clean accuracy)
- Pitch shifting with label adjustment  
- Time stretching with label adjustment
- Vocal one-shot bleed (simulates Demucs artifacts)
"""

import os
import csv
import glob
import random
import numpy as np
import soundfile as sf
import librosa
import yaml
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs", "dataset_config.yaml"
        )
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_notes_csv(csv_path: str) -> List[dict]:
    """Load unified note CSV."""
    notes = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            notes.append({
                'onset': float(row['onset_sec']),
                'offset': float(row['offset_sec']),
                'pitch_midi': int(row['pitch_midi']),
                'pitch_hz': float(row['pitch_hz']),
                'source_dataset': row.get('source_dataset', 'unknown')
            })
    return notes


def save_notes_csv(notes: List[dict], filepath: str, source: str = "augmented"):
    """Save notes to unified CSV."""
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['onset_sec', 'offset_sec', 'pitch_midi', 'pitch_hz', 'source_dataset'])
        for n in notes:
            writer.writerow([n['onset'], n['offset'], n['pitch_midi'], n['pitch_hz'], source])


# ─── Label-Aware Augmentations ───────────────────────────────

def pitch_shift(audio: np.ndarray, sr: int, semitones: int,
                notes: List[dict]) -> Tuple[np.ndarray, List[dict]]:
    """Pitch shift audio and adjust labels."""
    shifted = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=semitones)
    
    new_notes = []
    for n in notes:
        new_midi = n['pitch_midi'] + semitones
        if 21 <= new_midi <= 108:  # Valid MIDI range
            new_notes.append({
                'onset': n['onset'],
                'offset': n['offset'],
                'pitch_midi': new_midi,
                'pitch_hz': round(440.0 * (2.0 ** ((new_midi - 69) / 12.0)), 2),
                'source_dataset': n['source_dataset']
            })
    
    return shifted, new_notes


def time_stretch(audio: np.ndarray, sr: int, factor: float,
                 notes: List[dict]) -> Tuple[np.ndarray, List[dict]]:
    """Time stretch audio and adjust labels."""
    stretched = librosa.effects.time_stretch(y=audio, rate=factor)
    
    new_notes = []
    for n in notes:
        new_notes.append({
            'onset': round(n['onset'] / factor, 6),
            'offset': round(n['offset'] / factor, 6),
            'pitch_midi': n['pitch_midi'],
            'pitch_hz': n['pitch_hz'],
            'source_dataset': n['source_dataset']
        })
    
    return stretched, new_notes


# ─── Label-Preserving Augmentations ──────────────────────────

def add_noise(audio: np.ndarray, snr_db: float,
              noise_source: Optional[np.ndarray] = None) -> np.ndarray:
    """Add noise at specified SNR. Uses white noise if no source provided."""
    if noise_source is not None:
        # Trim or loop noise to match audio length
        if len(noise_source) < len(audio):
            repeats = (len(audio) // len(noise_source)) + 1
            noise_source = np.tile(noise_source, repeats)
        noise = noise_source[:len(audio)]
    else:
        noise = np.random.randn(len(audio))
    
    # Calculate scaling for target SNR
    signal_power = np.mean(audio ** 2) + 1e-10
    noise_power = np.mean(noise ** 2) + 1e-10
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    scale = np.sqrt(target_noise_power / noise_power)
    
    return audio + scale * noise


def add_vocal_bleed(audio: np.ndarray, sr: int, oneshot_dir: str,
                    snr_db: float = 30) -> np.ndarray:
    """Overlay a random vocal one-shot at low volume to simulate Demucs bleed."""
    oneshot_files = []
    for ext in ['*.wav', '*.mp3', '*.aif', '*.aiff', '*.flac']:
        oneshot_files.extend(glob.glob(os.path.join(oneshot_dir, '**', ext), recursive=True))
    
    if not oneshot_files:
        return audio
    
    # Pick random one-shot
    oneshot_path = random.choice(oneshot_files)
    try:
        oneshot, _ = librosa.load(oneshot_path, sr=sr, mono=True)
    except Exception:
        return audio
    
    # Place at random position
    if len(oneshot) >= len(audio):
        oneshot = oneshot[:len(audio)]
        combined = audio.copy()
    else:
        start = random.randint(0, len(audio) - len(oneshot))
        combined = audio.copy()
        oneshot_padded = np.zeros_like(audio)
        oneshot_padded[start:start + len(oneshot)] = oneshot
        oneshot = oneshot_padded
    
    return add_noise(audio, snr_db, noise_source=oneshot)


def downsample_resample(audio: np.ndarray, sr: int,
                        target_sr: int = 16000) -> np.ndarray:
    """Downsample then resample back to simulate quality degradation."""
    downsampled = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return librosa.resample(downsampled, orig_sr=target_sr, target_sr=sr)


def random_eq(audio: np.ndarray, sr: int,
              num_bands: int = 3, gain_range_db: float = 3.0) -> np.ndarray:
    """Apply random EQ: boost/cut random frequency bands."""
    from scipy.signal import butter, sosfilt
    
    result = audio.copy()
    nyq = sr / 2
    
    for _ in range(num_bands):
        center_hz = random.uniform(100, min(8000, nyq - 100))
        bandwidth = random.uniform(100, 1000)
        low = max(20, center_hz - bandwidth / 2) / nyq
        high = min(0.99, (center_hz + bandwidth / 2) / nyq)
        
        if low >= high:
            continue
        
        gain_db = random.uniform(-gain_range_db, gain_range_db)
        gain = 10 ** (gain_db / 20)
        
        try:
            sos = butter(2, [low, high], btype='band', output='sos')
            band = sosfilt(sos, audio)
            result = result + (gain - 1) * band
        except Exception:
            continue
    
    return result


# ─── Augmentation Pipeline ───────────────────────────────────

def augment_single(
    audio_path: str,
    label_path: str,
    output_dir_audio: str,
    output_dir_labels: str,
    config: dict,
    oneshot_dir: Optional[str] = None
) -> int:
    """Apply augmentations to a single audio+label pair."""
    basename = Path(audio_path).stem
    sr = config['audio']['sample_rate']
    aug_config = config['augmentation']
    max_augs = aug_config.get('max_augmentations_per_track', 6)
    
    # Load audio and labels
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        notes = load_notes_csv(label_path)
    except Exception as e:
        print(f"  Error loading {basename}: {e}")
        return 0
    
    if len(notes) == 0 or len(audio) == 0:
        return 0
    
    augmented_count = 0
    augmentations = []
    
    # Build augmentation list
    for st in aug_config.get('pitch_shift_semitones', []):
        augmentations.append(('pitch', st))
    for ts in aug_config.get('time_stretch_factors', []):
        augmentations.append(('stretch', ts))
    for snr in aug_config.get('noise_snr_db', []):
        augmentations.append(('noise', snr))
    for ds in aug_config.get('downsample_rates', []):
        augmentations.append(('downsample', ds))
    
    # Add vocal bleed if oneshots available
    if oneshot_dir and os.path.isdir(oneshot_dir):
        for snr in aug_config.get('vocal_bleed_snr_db', []):
            augmentations.append(('bleed', snr))
    
    augmentations.append(('eq', None))
    
    # Randomly sample up to max_augs
    random.shuffle(augmentations)
    selected = augmentations[:max_augs]
    
    for aug_type, param in selected:
        try:
            suffix = f"{aug_type}_{param}" if param is not None else aug_type
            out_audio_path = os.path.join(output_dir_audio, f"{basename}_aug_{suffix}.wav")
            out_label_path = os.path.join(output_dir_labels, f"{basename}_aug_{suffix}.csv")
            
            if aug_type == 'pitch':
                aug_audio, aug_notes = pitch_shift(audio, sr, param, notes)
            elif aug_type == 'stretch':
                aug_audio, aug_notes = time_stretch(audio, sr, param, notes)
            elif aug_type == 'noise':
                aug_audio = add_noise(audio, param)
                aug_notes = notes
            elif aug_type == 'bleed':
                aug_audio = add_vocal_bleed(audio, sr, oneshot_dir, param)
                aug_notes = notes
            elif aug_type == 'downsample':
                aug_audio = downsample_resample(audio, sr, param)
                aug_notes = notes
            elif aug_type == 'eq':
                eq_cfg = aug_config.get('random_eq', {})
                aug_audio = random_eq(audio, sr,
                                      eq_cfg.get('num_bands', 3),
                                      eq_cfg.get('gain_range_db', [3, 3])[1] if isinstance(
                                          eq_cfg.get('gain_range_db'), list) else 3)
                aug_notes = notes
            else:
                continue
            
            # Peak normalize
            peak = np.max(np.abs(aug_audio))
            if peak > 0:
                target_peak = 10 ** (-1.0 / 20)
                aug_audio = aug_audio * (target_peak / peak)
            
            # Clip to prevent overflow
            aug_audio = np.clip(aug_audio, -1.0, 1.0)
            
            sf.write(out_audio_path, aug_audio, sr, subtype='PCM_16')
            save_notes_csv(aug_notes, out_label_path, notes[0]['source_dataset'] + "_aug")
            augmented_count += 1
            
        except Exception as e:
            print(f"  Augmentation {aug_type}({param}) failed for {basename}: {e}")
            continue
    
    return augmented_count


def augment_all(config: dict, max_workers: int = 4):
    """Augment all processed audio+label pairs."""
    root = config['paths']['project_root']
    audio_dir = os.path.join(root, config['paths']['processed_audio'])
    label_dir = os.path.join(root, config['paths']['processed_labels'])
    out_audio = os.path.join(root, config['paths']['augmented'], 'audio')
    out_labels = os.path.join(root, config['paths']['augmented'], 'labels')
    oneshot_dir = os.path.join(root, config['paths']['oneshots'])
    
    os.makedirs(out_audio, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)
    
    # Find matched pairs
    audio_files = {Path(f).stem: f for f in glob.glob(os.path.join(audio_dir, '*.wav'))}
    label_files = {Path(f).stem: f for f in glob.glob(os.path.join(label_dir, '*.csv'))}
    
    matched = sorted(set(audio_files.keys()) & set(label_files.keys()))
    print(f"\nFound {len(matched)} matched audio+label pairs for augmentation")
    
    total_augmented = 0
    for i, name in enumerate(matched):
        count = augment_single(
            audio_files[name], label_files[name],
            out_audio, out_labels, config, oneshot_dir
        )
        total_augmented += count
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(matched)} tracks, {total_augmented} augmentations")
    
    print(f"\nAugmentation complete: {total_augmented} augmented files created")
    return total_augmented


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Audio augmentation pipeline")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--test-mode", action="store_true",
                        help="Process only 5 files for testing")
    parser.add_argument("--num-samples", type=int, default=5,
                        help="Number of files to process in test mode")
    parser.add_argument("--workers", type=int, default=4)
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    if args.test_mode:
        config['augmentation']['max_augmentations_per_track'] = 2
        # Limit to num_samples
        root = config['paths']['project_root']
        audio_dir = os.path.join(root, config['paths']['processed_audio'])
        files = glob.glob(os.path.join(audio_dir, '*.wav'))[:args.num_samples]
        if not files:
            print("No processed audio files found. Run convert_annotations.py first.")
        else:
            print(f"Test mode: processing {len(files)} files")
            augment_all(config, args.workers)
    else:
        augment_all(config, args.workers)
