"""
Data preparation utilities.

Usage:
    python -m src.data.prepare --audio_dir data/audio --ann_dir data/annotations \
        --output data/manifest.csv --val_ratio 0.15 --test_ratio 0.1

This script:
  1. Scans audio_dir for supported audio files.
  2. Looks for a matching annotation file (same stem) in ann_dir.
  3. Assigns train/val/test splits.
  4. Writes a manifest CSV.

Expected dataset folder structures
-----------------------------------
Isophonics (pair annotations with audio yourself):
    data/
      audio/beatles/        ← .flac/.mp3 ripped from CDs
      annotations/beatles/  ← .lab files from https://isophonics.net

McGill Billboard (free annotations, pair audio yourself):
    data/
      audio/billboard/      ← .mp3 files (source: your collection)
      annotations/billboard/ ← .lab files from
          https://ddmal.music.mcgill.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/

File pairing rule:
    audio/foo/bar.wav  ↔  annotations/foo/bar.lab  (same relative path, different extension)
    OR flat:
    audio/bar.wav      ↔  annotations/bar.lab

TODO: add download helpers for public datasets once audio licensing is resolved.
"""

from __future__ import annotations

import argparse
import os
import random
import pandas as pd

AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aiff'}
ANNOTATION_EXTENSIONS = ['.lab', '.txt', '.chords']


def _normalize_stem(stem: str) -> str:
    """
    Normalize a filename stem for fuzzy matching.

    Handles the common mismatch between CD-rip filenames and Isophonics
    annotation filenames:
      Audio:      '01 - I Saw Her Standing There'
      Annotation: '01_-_I_Saw_Her_Standing_There'

    Both normalize to: '01 - i saw her standing there'
    """
    s = stem.lower()
    s = s.replace('_', ' ')
    s = ' '.join(s.split())  # collapse multiple spaces
    return s


def find_annotation(audio_path: str, ann_dir: str) -> str | None:
    """
    Locate an annotation file for a given audio file.

    Matching strategy (in order):
      1. Exact stem match in ann_dir root
      2. Exact stem match, recursive
      3. Normalized stem match, recursive (handles underscore/space differences)
    """
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    # 1. Exact match in ann_dir root
    for ext in ANNOTATION_EXTENSIONS:
        candidate = os.path.join(ann_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    # 2. Exact match, recursive
    for root, _, files in os.walk(ann_dir):
        for fname in files:
            if os.path.splitext(fname)[0] == stem:
                _, fext = os.path.splitext(fname)
                if fext in ANNOTATION_EXTENSIONS:
                    return os.path.join(root, fname)
    # 3. Normalized fuzzy match, recursive
    norm_stem = _normalize_stem(stem)
    for root, _, files in os.walk(ann_dir):
        for fname in files:
            fstem, fext = os.path.splitext(fname)
            if fext in ANNOTATION_EXTENSIONS and _normalize_stem(fstem) == norm_stem:
                return os.path.join(root, fname)
    return None


def scan_audio(audio_dir: str) -> list[str]:
    """Return a sorted list of audio file paths under audio_dir."""
    paths = []
    for root, _, files in os.walk(audio_dir):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext in AUDIO_EXTENSIONS:
                paths.append(os.path.join(root, fname))
    return paths


def build_manifest(
    audio_dir: str,
    ann_dir: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Scan directories and return a manifest DataFrame."""
    audio_paths = scan_audio(audio_dir)
    if not audio_paths:
        raise FileNotFoundError(f"No audio files found under '{audio_dir}'.")

    rows = []
    missing_ann = 0
    for ap in audio_paths:
        ann = find_annotation(ap, ann_dir)
        if ann is None:
            missing_ann += 1
            ann = ''  # will be skipped during training
        rows.append({'audio_path': ap, 'annotation_path': ann})

    if missing_ann > 0:
        print(f"[WARNING] {missing_ann}/{len(audio_paths)} audio files have no matching annotation.")

    df = pd.DataFrame(rows)

    # Shuffle and assign splits
    n = len(df)
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    if n < 3:
        # Too few files for a proper split — put everything in train
        splits = ['train'] * n
    else:
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_val - n_test
        splits = ['train'] * n_train + ['val'] * n_val + ['test'] * n_test

    df_shuffled = df.iloc[indices].copy()
    df_shuffled['split'] = splits
    df_shuffled = df_shuffled.sort_values('audio_path').reset_index(drop=True)

    return df_shuffled


def main():
    parser = argparse.ArgumentParser(description='Build dataset manifest CSV.')
    parser.add_argument('--audio_dir', required=True, help='Root directory of audio files.')
    parser.add_argument('--ann_dir', required=True, help='Root directory of annotation files.')
    parser.add_argument('--output', default='data/manifest.csv', help='Output CSV path.')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    df = build_manifest(args.audio_dir, args.ann_dir, args.val_ratio, args.test_ratio, args.seed)
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Manifest written to {args.output}")
    print(df['split'].value_counts().to_string())


if __name__ == '__main__':
    main()
