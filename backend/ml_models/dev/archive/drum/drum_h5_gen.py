# drum_h5_multi_dataset.py
"""
Multi-dataset H5 generation with streaming (no memory overflow).
"""

import os
import sys
import torch
import torchaudio
import pretty_midi
import numpy as np
import h5py
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from curate_drum import (
    get_enabled_datasets,
    load_dataset_files,
    print_dataset_summary,
)

# ============================================================
# CONFIG
# ============================================================
SAMPLE_RATE = 16000
SEGMENT_SAMPLES = 48000  # 3.0 seconds
NUM_CLASSES = 9

OUTPUT_FILE = "processed_drums_multi.h5"
CHUNK_SIZE = 1000  # Write in chunks to avoid memory issues


# ============================================================
# WAVLM FRAME CALCULATION
# ============================================================
def compute_wavlm_output_frames(input_samples):
    """Compute exact number of frames WavLM will output"""
    length = input_samples

    # Layer 1: kernel=10, stride=5
    length = (length - 10) // 5 + 1

    # Layers 2-5: kernel=3, stride=2
    for _ in range(4):
        length = (length - 3) // 2 + 1

    # Layers 6-7: kernel=2, stride=2
    for _ in range(2):
        length = (length - 2) // 2 + 1

    return length


MAX_FRAMES = compute_wavlm_output_frames(SEGMENT_SAMPLES)

# ============================================================
# DRUM MAPPING
# ============================================================
DRUM_MAPPING = {
    35: 0, 36: 0,  # Kick
    38: 1, 40: 1, 37: 1,  # Snare
    42: 2, 22: 2, 44: 2,  # Closed HH
    46: 3, 26: 3,  # Open HH
    41: 4, 43: 4,  # Tom Low
    45: 5, 47: 5,  # Tom Mid
    48: 6, 50: 6,  # Tom High
    49: 7, 52: 7, 55: 7, 57: 7,  # Crash
    51: 8, 53: 8, 59: 8  # Ride
}


# ============================================================
# MIDI TO LABELS
# ============================================================
def midi_to_frame_labels(mid_path, start_time, duration, use_sustain=True):
    """Convert MIDI to frame-level labels with sustain"""
    try:
        pm = pretty_midi.PrettyMIDI(mid_path)
    except Exception as e:
        return torch.zeros((MAX_FRAMES, NUM_CLASSES)), False

    labels = torch.zeros((MAX_FRAMES, NUM_CLASSES), dtype=torch.float32)
    end_time = start_time + duration
    frame_duration = duration / MAX_FRAMES

    has_drums = False

    for inst in pm.instruments:
        if not inst.is_drum:
            continue

        has_drums = True

        for note in inst.notes:
            if note.end < start_time or note.start >= end_time:
                continue

            if note.pitch not in DRUM_MAPPING:
                continue

            cls = DRUM_MAPPING[note.pitch]

            note_start = max(note.start, start_time)
            note_end = min(note.end, end_time)

            start_frame = int((note_start - start_time) / frame_duration)
            end_frame = int((note_end - start_time) / frame_duration)

            start_frame = max(0, min(start_frame, MAX_FRAMES - 1))
            end_frame = max(0, min(end_frame, MAX_FRAMES))

            if use_sustain:
                for f in range(start_frame, end_frame):
                    labels[f, cls] = 1.0
            else:
                labels[start_frame, cls] = 1.0

    return labels, has_drums


# ============================================================
# AUDIO LOADING
# ============================================================
def load_audio(audio_path, target_sr=SAMPLE_RATE):
    """Load audio file (WAV or FLAC) and convert to mono"""
    try:
        audio_np, sr = sf.read(audio_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load {audio_path}: {e}")

    waveform = torch.from_numpy(audio_np).float()

    # Convert to mono
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1)

    # Resample if needed
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform.unsqueeze(0)).squeeze(0)

    return waveform


# ============================================================
# SEGMENT PROCESSING
# ============================================================
def process_file(audio_path, midi_path, segment_samples, dataset_name):
    """Process a single audio/MIDI pair into segments"""
    segments = []

    # Load audio
    try:
        waveform = load_audio(audio_path, SAMPLE_RATE)
    except Exception as e:
        return segments

    audio_len = waveform.shape[0]

    # Extract non-overlapping segments
    num_segments = audio_len // segment_samples

    for i in range(num_segments):
        start_sample = i * segment_samples
        end_sample = start_sample + segment_samples

        audio_segment = waveform[start_sample:end_sample]

        start_time = start_sample / SAMPLE_RATE
        duration = segment_samples / SAMPLE_RATE

        labels, has_drums = midi_to_frame_labels(midi_path, start_time, duration, use_sustain=True)

        if not has_drums or labels.sum() == 0:
            continue

        metadata = {
            'dataset': dataset_name,
            'file': str(Path(audio_path).name),
            'segment_idx': i
        }

        segments.append((audio_segment.numpy(), labels.numpy(), metadata))

    # Handle remainder
    if num_segments * segment_samples < audio_len:
        start_sample = num_segments * segment_samples
        audio_segment = waveform[start_sample:]

        pad_len = segment_samples - audio_segment.shape[0]
        audio_segment = torch.nn.functional.pad(audio_segment, (0, pad_len))

        start_time = start_sample / SAMPLE_RATE
        duration = segment_samples / SAMPLE_RATE

        labels, has_drums = midi_to_frame_labels(midi_path, start_time, duration, use_sustain=True)

        if has_drums and labels.sum() > 0:
            metadata = {
                'dataset': dataset_name,
                'file': str(Path(audio_path).name),
                'segment_idx': num_segments
            }
            segments.append((audio_segment.numpy(), labels.numpy(), metadata))

    return segments


# ============================================================
# STREAMING H5 WRITER
# ============================================================
def count_total_segments(dataset_files, datasets):
    """Pre-count total segments (fast scan)"""
    print("\n📊 Counting total segments (fast scan)...")

    total = 0

    for dataset in datasets:
        pairs = dataset_files[dataset.name]

        for audio_path, _ in tqdm(pairs, desc=f"Scanning {dataset.name}", leave=False):
            try:
                info = sf.info(audio_path)
                audio_len = int(info.duration * SAMPLE_RATE)
                num_segments = (audio_len // SEGMENT_SAMPLES) + 1
                total += num_segments * int(dataset.weight)
            except:
                continue

    return total


def extract_features():
    print("=" * 80)
    print("🥁 MULTI-DATASET H5 GENERATION (STREAMING)")
    print("=" * 80)

    print_dataset_summary()

    datasets = get_enabled_datasets()

    if len(datasets) == 0:
        raise RuntimeError("❌ No datasets enabled!")

    print(f"\n{'=' * 80}")
    print("📂 LOADING FILE LISTS")
    print(f"{'=' * 80}\n")

    dataset_files = {}
    total_files = 0

    for dataset in datasets:
        print(f"Loading {dataset.name}... ", end="", flush=True)
        pairs = load_dataset_files(dataset)
        dataset_files[dataset.name] = pairs
        print(f"✓ {len(pairs)} files")
        total_files += len(pairs)

    print(f"\nTotal files to process: {total_files:,}")

    # Estimate total segments
    estimated_segments = count_total_segments(dataset_files, datasets)
    print(f"Estimated segments: ~{estimated_segments:,}")

    # Create H5 file with pre-allocated datasets
    print(f"\n{'=' * 80}")
    print(f"💾 CREATING {OUTPUT_FILE}")
    print(f"{'=' * 80}\n")

    with h5py.File(OUTPUT_FILE, "w") as hf:
        # Create resizable datasets
        audio_ds = hf.create_dataset(
            "audio",
            shape=(0, SEGMENT_SAMPLES),
            maxshape=(None, SEGMENT_SAMPLES),
            dtype=np.float32,
            chunks=(100, SEGMENT_SAMPLES),
            compression="gzip",
            compression_opts=4
        )

        label_ds = hf.create_dataset(
            "labels",
            shape=(0, MAX_FRAMES, NUM_CLASSES),
            maxshape=(None, MAX_FRAMES, NUM_CLASSES),
            dtype=np.float32,
            chunks=(100, MAX_FRAMES, NUM_CLASSES),
            compression="gzip",
            compression_opts=4
        )

        # Metadata datasets (variable length strings)
        dt = h5py.string_dtype(encoding='utf-8')

        dataset_names_ds = hf.create_dataset(
            "metadata/dataset",
            shape=(0,),
            maxshape=(None,),
            dtype=dt,
            chunks=(1000,)
        )

        file_names_ds = hf.create_dataset(
            "metadata/file",
            shape=(0,),
            maxshape=(None,),
            dtype=dt,
            chunks=(1000,)
        )

        segment_idx_ds = hf.create_dataset(
            "metadata/segment_idx",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int32,
            chunks=(1000,)
        )

        # Attributes
        hf.attrs["sample_rate"] = SAMPLE_RATE
        hf.attrs["segment_samples"] = SEGMENT_SAMPLES
        hf.attrs["num_frames"] = MAX_FRAMES
        hf.attrs["num_classes"] = NUM_CLASSES

        # Process and write in chunks
        dataset_stats = defaultdict(int)
        current_idx = 0

        chunk_audio = []
        chunk_labels = []
        chunk_datasets = []
        chunk_files = []
        chunk_segments = []

        def flush_chunk():
            """Write accumulated chunk to H5"""
            nonlocal current_idx

            if len(chunk_audio) == 0:
                return

            # Resize datasets
            new_size = current_idx + len(chunk_audio)
            audio_ds.resize((new_size, SEGMENT_SAMPLES))
            label_ds.resize((new_size, MAX_FRAMES, NUM_CLASSES))
            dataset_names_ds.resize((new_size,))
            file_names_ds.resize((new_size,))
            segment_idx_ds.resize((new_size,))

            # Write data
            audio_ds[current_idx:new_size] = np.array(chunk_audio)
            label_ds[current_idx:new_size] = np.array(chunk_labels)
            dataset_names_ds[current_idx:new_size] = chunk_datasets
            file_names_ds[current_idx:new_size] = chunk_files
            segment_idx_ds[current_idx:new_size] = chunk_segments

            current_idx = new_size

            # Clear chunk
            chunk_audio.clear()
            chunk_labels.clear()
            chunk_datasets.clear()
            chunk_files.clear()
            chunk_segments.clear()

        # Process all datasets
        for dataset in datasets:
            pairs = dataset_files[dataset.name]

            if len(pairs) == 0:
                continue

            print(f"\n{'=' * 80}")
            print(f"Processing {dataset.name} ({len(pairs):,} files)")
            print(f"{'=' * 80}")

            for audio_path, midi_path in tqdm(pairs, desc=f"{dataset.name}"):
                segments = process_file(audio_path, midi_path, SEGMENT_SAMPLES, dataset.name)

                for audio, labels, metadata in segments:
                    num_copies = int(dataset.weight)

                    for _ in range(num_copies):
                        chunk_audio.append(audio)
                        chunk_labels.append(labels)
                        chunk_datasets.append(metadata['dataset'])
                        chunk_files.append(metadata['file'])
                        chunk_segments.append(metadata['segment_idx'])
                        dataset_stats[dataset.name] += 1

                        # Flush if chunk is full
                        if len(chunk_audio) >= CHUNK_SIZE:
                            flush_chunk()

        # Flush remaining
        flush_chunk()

        # Update attributes
        hf.attrs["total_files"] = total_files
        hf.attrs["total_segments"] = current_idx

    # Print statistics
    print(f"\n{'=' * 80}")
    print("📊 DATASET STATISTICS")
    print(f"{'=' * 80}")
    print(f"\n{'Dataset':<20} {'Segments':<15} {'Percentage':<15}")
    print("-" * 50)

    for dataset_name, count in sorted(dataset_stats.items()):
        pct = 100 * count / current_idx
        print(f"{dataset_name:<20} {count:<15,} {pct:>6.2f}%")

    print("-" * 50)
    print(f"{'TOTAL':<20} {current_idx:<15,} {'100.00%':>15}")

    file_size_gb = os.path.getsize(OUTPUT_FILE) / 1e9

    print(f"\n✅ SUCCESS!")
    print(f"   File: {OUTPUT_FILE}")
    print(f"   Size: {file_size_gb:.2f} GB")
    print(f"   Segments: {current_idx:,}")
    print("=" * 80)


# ============================================================
if __name__ == "__main__":
    extract_features()