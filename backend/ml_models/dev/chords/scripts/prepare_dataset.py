#!/usr/bin/env python3
"""
Prepare a pre-extracted dataset for HuggingFace upload and cluster training.

This script:
  1. Builds a manifest by pairing audio files with annotations
  2. Extracts features and frame-level labels for each song
  3. Saves everything as .npy files organized by split

Usage:
    # Log-mel features for CRNN
    python scripts/prepare_dataset.py \
        --audio_dir data/audio \
        --ann_dir data/annotations \
        --output_dir data/prepared

    # Waveforms for MERT fine-tuning (resampled to 24kHz)
    python scripts/prepare_dataset.py \
        --audio_dir data/audio \
        --ann_dir data/annotations \
        --output_dir data/prepared_mert \
        --feature waveform

Output structure (logmel):
    data/prepared/
      features/{train,val,test}/*.npy   # (T, 128) float32
      labels/{train,val,test}/*.npy     # (T,) int64

Output structure (waveform):
    data/prepared_mert/
      waveforms/{train,val,test}/*.npy  # (n_samples,) float32 at 24kHz
      labels/{train,val,test}/*.npy     # (T,) int64 at 75 fps
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.prepare import build_manifest
from src.features.extract import extract_from_file, fps_from_config, load_audio
from src.data.annotations import load_annotation
from src.vocab import Vocabulary

# MERT constants
MERT_SAMPLE_RATE = 24000
MERT_STRIDE = 320
MERT_FPS = MERT_SAMPLE_RATE / MERT_STRIDE  # 75 Hz


def sanitize_stem(stem: str) -> str:
    """Create a filesystem-safe stem for .npy filenames."""
    s = stem.lower().replace(' ', '_')
    for ch in ['/', '\\', ':', '*', '?', '"', '<', '>', '|', "'"]:
        s = s.replace(ch, '')
    return s


def prepare_dataset(
    audio_dir: str,
    ann_dir: str,
    output_dir: str,
    feature: str = 'logmel',
    config_path: str = 'config/default.yaml',
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
    download_annotations: bool = False,
) -> None:
    # --- Optionally download annotations ---
    if download_annotations:
        script = os.path.join(os.path.dirname(__file__), 'download_isophonics.sh')
        if os.path.exists(script):
            print("Downloading Isophonics annotations...")
            subprocess.run(['bash', script], check=True)
        else:
            print(f"[WARNING] Download script not found: {script}")

    # --- Load config ---
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    audio_cfg = cfg['audio']
    vocab = Vocabulary(cfg['vocab']['type'])

    # FPS depends on feature type
    if feature == 'waveform':
        fps = MERT_FPS
        data_subdir = 'waveforms'
        print(f"Feature mode: WAVEFORM (24kHz, MERT fps={fps:.0f})")
    else:
        fps = fps_from_config(audio_cfg)
        data_subdir = 'features'
        print(f"Feature mode: LOG-MEL (fps={fps:.1f})")

    # --- Build manifest ---
    print(f"Scanning audio: {audio_dir}")
    print(f"Scanning annotations: {ann_dir}")
    df = build_manifest(audio_dir, ann_dir, val_ratio, test_ratio, seed)
    print(f"Manifest: {len(df)} entries")
    print(df['split'].value_counts().to_string())

    # --- Create output directories ---
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, data_subdir, split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)

    # --- Extract features and labels ---
    used_stems: set[str] = set()
    success, skipped = 0, 0

    for _, row in df.iterrows():
        audio_path = row['audio_path']
        ann_path = row['annotation_path']
        split = row['split']

        if not os.path.exists(audio_path):
            print(f"  [SKIP] Audio not found: {audio_path}")
            skipped += 1
            continue

        if not ann_path or not os.path.exists(ann_path):
            print(f"  [SKIP] Annotation not found: {ann_path}")
            skipped += 1
            continue

        # Create a unique stem
        raw_stem = os.path.splitext(os.path.basename(audio_path))[0]
        stem = sanitize_stem(raw_stem)

        if stem in used_stems:
            counter = 2
            while f"{stem}_{counter}" in used_stems:
                counter += 1
            stem = f"{stem}_{counter}"
        used_stems.add(stem)

        try:
            if feature == 'waveform':
                # Load and resample to MERT's 24kHz
                y, sr = load_audio(audio_path, sample_rate=MERT_SAMPLE_RATE)
                duration = len(y) / sr
                data_out = y.astype(np.float32)
                n_frames = len(y) // MERT_STRIDE
            else:
                # Extract log-mel spectrogram
                feats, duration = extract_from_file(audio_path, audio_cfg, feature='logmel')
                data_out = feats
                n_frames = len(feats)
        except Exception as e:
            print(f"  [SKIP] Feature extraction failed for {audio_path}: {e}")
            skipped += 1
            continue

        # Extract labels at the appropriate fps
        try:
            labels = load_annotation(ann_path, vocab, fps, total_duration=duration)
        except Exception as e:
            print(f"  [SKIP] Annotation loading failed for {ann_path}: {e}")
            skipped += 1
            continue

        # Pad/truncate labels to match features
        if len(labels) < n_frames:
            labels = np.pad(labels, (0, n_frames - len(labels)))
        else:
            labels = labels[:n_frames]

        # Save
        data_path = os.path.join(output_dir, data_subdir, split, f'{stem}.npy')
        label_path = os.path.join(output_dir, 'labels', split, f'{stem}.npy')
        np.save(data_path, data_out)
        np.save(label_path, labels)

        success += 1
        print(f"  [OK] {stem} → {split} ({n_frames} frames, {duration:.1f}s)")

    # --- Save metadata ---
    shutil.copy2(config_path, os.path.join(output_dir, 'config.yaml'))

    vocab_info = {
        'type': vocab.vocab_type,
        'n_classes': vocab.n_classes,
        'idx2chord': [vocab.idx_to_chord(i) for i in range(vocab.n_classes)],
    }
    meta = {
        'feature': feature,
        'sample_rate': MERT_SAMPLE_RATE if feature == 'waveform' else audio_cfg['sample_rate'],
        'fps': fps,
    }
    vocab_info.update(meta)
    with open(os.path.join(output_dir, 'vocab.json'), 'w') as f:
        json.dump(vocab_info, f, indent=2)

    df.to_csv(os.path.join(output_dir, 'manifest.csv'), index=False)

    # --- Summary ---
    print(f"\nDone! {success} songs extracted, {skipped} skipped.")
    print(f"Output: {output_dir}/")

    for split in ['train', 'val', 'test']:
        d = os.path.join(output_dir, data_subdir, split)
        n = len([f for f in os.listdir(d) if f.endswith('.npy')]) if os.path.exists(d) else 0
        print(f"  {split}: {n} files")


def main():
    parser = argparse.ArgumentParser(description='Prepare pre-extracted dataset.')
    parser.add_argument('--audio_dir', required=True, help='Root directory of audio files.')
    parser.add_argument('--ann_dir', required=True, help='Root directory of annotation files.')
    parser.add_argument('--output_dir', default='data/prepared', help='Output directory.')
    parser.add_argument('--config', default='config/default.yaml', help='Config file.')
    parser.add_argument('--feature', default='logmel', choices=['logmel', 'waveform'],
                        help='Feature type: logmel (for CRNN) or waveform (for MERT).')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--download', action='store_true',
                        help='Download Isophonics annotations first.')
    args = parser.parse_args()

    prepare_dataset(
        audio_dir=args.audio_dir,
        ann_dir=args.ann_dir,
        output_dir=args.output_dir,
        feature=args.feature,
        config_path=args.config,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        download_annotations=args.download,
    )


if __name__ == '__main__':
    main()
