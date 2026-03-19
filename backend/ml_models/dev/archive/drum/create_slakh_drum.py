#!/usr/bin/env python3
"""
create_slakh_drum.py — Extract drum subset from Slakh2100

Mirrors create_slakh_bass.py but filters for drum tracks.
Uses fewer workers (4) to avoid thermal throttling on external SSDs.

Output structure:
  drum/slakh_drum/{train,validation,test}/TrackXXXXX/
    ├── mix.flac        # Full mix
    ├── drums.flac      # Isolated drum stem(s), mixed if multiple
    ├── drums.mid       # Drum MIDI (merged if multiple stems)
    └── metadata.yaml   # Original metadata
"""

import os
import shutil
import yaml
import soundfile as sf
import numpy as np
from multiprocessing import Pool, cpu_count
from mido import MidiFile, MidiTrack, merge_tracks
import time

SLAKH_DIR = '/Volumes/T7/dataset/slakh'
OUTPUT_DIR = '/Volumes/T7/dataset/drum/slakh_drum'
SUBSETS = ['train', 'validation', 'test']
# Fewer workers to be gentle on external SSD thermals
NUM_WORKERS = 4


def merge_midi_files(midi_paths, output_path):
    """Merge multiple MIDI files into one."""
    if len(midi_paths) == 1:
        shutil.copy2(midi_paths[0], output_path)
        return

    try:
        merged = MidiFile()
        # Use the ticks_per_beat from the first file
        first = MidiFile(midi_paths[0])
        merged.ticks_per_beat = first.ticks_per_beat

        for midi_path in midi_paths:
            mid = MidiFile(midi_path)
            for track in mid.tracks:
                merged.tracks.append(track)

        merged.save(output_path)
    except Exception as e:
        print(f"  Warning: MIDI merge failed, copying first file: {e}")
        shutil.copy2(midi_paths[0], output_path)


def process_track(args):
    subset, track_name, subset_dir, output_subset_dir = args
    track_path = os.path.join(subset_dir, track_name)

    if not os.path.isdir(track_path):
        return None

    # Skip macOS metadata directories
    if track_name.startswith('.'):
        return None

    metadata_path = os.path.join(track_path, 'metadata.yaml')
    if not os.path.exists(metadata_path):
        return None

    try:
        with open(metadata_path, 'r') as f:
            metadata = yaml.safe_load(f)
    except Exception as e:
        print(f"Error reading metadata for {track_name}: {e}")
        return None

    # Find drum stems
    drum_stems = []
    if 'stems' in metadata:
        for stem_name, stem_data in metadata['stems'].items():
            if stem_data.get('is_drum', False) or stem_data.get('inst_class') == 'Drums':
                if stem_data.get('audio_rendered', False):
                    drum_stems.append(stem_name)

    if not drum_stems:
        return None

    output_track_dir = os.path.join(output_subset_dir, track_name)
    os.makedirs(output_track_dir, exist_ok=True)

    # --- Copy mix.flac ---
    src_mix = os.path.join(track_path, 'mix.flac')
    dst_mix = os.path.join(output_track_dir, 'mix.flac')
    if os.path.exists(src_mix) and not os.path.exists(dst_mix):
        shutil.copy2(src_mix, dst_mix)

    # --- Process drum audio stems ---
    output_drums_path = os.path.join(output_track_dir, 'drums.flac')
    stems_dir = os.path.join(track_path, 'stems')

    if not os.path.exists(output_drums_path):
        if len(drum_stems) == 1:
            src_stem = os.path.join(stems_dir, drum_stems[0] + '.flac')
            if os.path.exists(src_stem):
                shutil.copy2(src_stem, output_drums_path)
        else:
            # Mix multiple drum stems
            mixed_audio = None
            sr = None
            for stem_name in drum_stems:
                src_stem = os.path.join(stems_dir, stem_name + '.flac')
                if not os.path.exists(src_stem):
                    continue
                try:
                    audio, samplerate = sf.read(src_stem)
                    if mixed_audio is None:
                        mixed_audio = audio.copy()
                        sr = samplerate
                    else:
                        if samplerate != sr:
                            continue
                        # Pad to match lengths
                        if len(audio) > len(mixed_audio):
                            pad = len(audio) - len(mixed_audio)
                            if mixed_audio.ndim > 1:
                                mixed_audio = np.pad(mixed_audio, ((0, pad), (0, 0)))
                            else:
                                mixed_audio = np.pad(mixed_audio, (0, pad))
                        elif len(audio) < len(mixed_audio):
                            pad = len(mixed_audio) - len(audio)
                            if audio.ndim > 1:
                                audio = np.pad(audio, ((0, pad), (0, 0)))
                            else:
                                audio = np.pad(audio, (0, pad))
                        mixed_audio += audio
                except Exception as e:
                    print(f"Error processing stem {stem_name} for {track_name}: {e}")

            if mixed_audio is not None and sr is not None:
                sf.write(output_drums_path, mixed_audio, sr)

    # --- Copy drum MIDI files ---
    output_midi_path = os.path.join(output_track_dir, 'drums.mid')
    midi_dir = os.path.join(track_path, 'MIDI')

    if not os.path.exists(output_midi_path):
        midi_paths = []
        for stem_name in drum_stems:
            midi_file = os.path.join(midi_dir, stem_name + '.mid')
            if os.path.exists(midi_file):
                midi_paths.append(midi_file)

        if midi_paths:
            merge_midi_files(midi_paths, output_midi_path)

    # --- Copy metadata ---
    dst_metadata = os.path.join(output_track_dir, 'metadata.yaml')
    if not os.path.exists(dst_metadata):
        shutil.copy2(metadata_path, dst_metadata)

    return track_name


def create_slakh_drum():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    tasks = []
    for subset in SUBSETS:
        subset_dir = os.path.join(SLAKH_DIR, subset)
        if not os.path.exists(subset_dir):
            print(f"Subset directory not found: {subset_dir}")
            continue

        output_subset_dir = os.path.join(OUTPUT_DIR, subset)
        os.makedirs(output_subset_dir, exist_ok=True)

        print(f"Scanning subset: {subset}")
        for track_name in sorted(os.listdir(subset_dir)):
            if track_name.startswith('.'):
                continue
            tasks.append((subset, track_name, subset_dir, output_subset_dir))

    print(f"Found {len(tasks)} tracks to scan.")
    print(f"Using {NUM_WORKERS} workers (gentle on SSD thermals)")

    start_time = time.time()
    found = 0

    with Pool(processes=NUM_WORKERS) as pool:
        for result in pool.imap_unordered(process_track, tasks):
            if result is not None:
                found += 1
                if found % 50 == 0:
                    print(f"  Processed {found} drum tracks so far...")

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Found {found} tracks with drums out of {len(tasks)} total")

    # Print summary
    for subset in SUBSETS:
        subset_path = os.path.join(OUTPUT_DIR, subset)
        if os.path.exists(subset_path):
            count = len([d for d in os.listdir(subset_path)
                        if os.path.isdir(os.path.join(subset_path, d))])
            print(f"  {subset}: {count} tracks")


if __name__ == '__main__':
    create_slakh_drum()
