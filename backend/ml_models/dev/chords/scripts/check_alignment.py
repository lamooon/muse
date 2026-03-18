#!/usr/bin/env python3
"""
Sanity-check alignment between audio files and their annotations.

This script verifies that:
  1. Audio and annotation files are correctly paired (filename matching).
  2. Audio duration roughly matches annotation time span.
  3. The annotation contains valid chord labels for the configured vocabulary.
  4. Chord distribution is plausible (not all N, not all one chord).

Run this BEFORE training to catch data problems early.

Usage:
    # Check all pairs in a manifest
    python scripts/check_alignment.py --manifest data/manifest.csv

    # Check a single audio+annotation pair
    python scripts/check_alignment.py --audio data/audio/song.wav \
        --annotation data/annotations/song.lab

    # Check and also print chord distribution per file
    python scripts/check_alignment.py --manifest data/manifest.csv --verbose
"""

from __future__ import annotations

import argparse
import os
import sys

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv

import numpy as np
import torchaudio
import yaml

from src.vocab import Vocabulary
from src.data.annotations import parse_lab, parse_billboard, intervals_to_frames
from src.features.extract import fps_from_config


def get_audio_duration(path: str, sr: int = 22050) -> float:
    """Get audio duration in seconds without loading the full waveform."""
    info = torchaudio.info(path)
    return info.num_frames / info.sample_rate


def check_pair(
    audio_path: str,
    ann_path: str,
    vocab: Vocabulary,
    fps: float,
    verbose: bool = False,
) -> dict:
    """
    Check alignment of one audio+annotation pair.

    Returns a dict with:
      ok:             bool — overall pass/fail
      audio_dur:      float — audio duration in seconds
      ann_dur:        float — annotation span end time
      dur_diff:       float — absolute difference in seconds
      n_intervals:    int — number of chord intervals
      n_classes_used: int — distinct chord classes present
      pct_N:          float — fraction of frames labelled N
      warnings:       list[str] — specific issues found
    """
    result = {
        'audio_path': audio_path,
        'ann_path': ann_path,
        'ok': True,
        'warnings': [],
    }

    # --- Audio duration ---
    if not os.path.exists(audio_path):
        result['ok'] = False
        result['warnings'].append(f"Audio file not found: {audio_path}")
        return result

    try:
        audio_dur = get_audio_duration(audio_path)
    except Exception as e:
        result['ok'] = False
        result['warnings'].append(f"Cannot read audio: {e}")
        return result
    result['audio_dur'] = audio_dur

    # --- Annotation ---
    if not ann_path or not os.path.exists(ann_path):
        result['ok'] = False
        result['warnings'].append(f"Annotation file not found: {ann_path}")
        return result

    intervals = parse_lab(ann_path)
    if not intervals:
        intervals = parse_billboard(ann_path)
    if not intervals:
        result['ok'] = False
        result['warnings'].append("Annotation file is empty or unparseable.")
        return result

    ann_dur = intervals[-1][1]
    result['ann_dur'] = ann_dur
    result['n_intervals'] = len(intervals)

    # --- Duration mismatch ---
    dur_diff = abs(audio_dur - ann_dur)
    result['dur_diff'] = dur_diff
    if dur_diff > 5.0:
        result['ok'] = False
        result['warnings'].append(
            f"Duration mismatch: audio={audio_dur:.1f}s, annotation={ann_dur:.1f}s "
            f"(diff={dur_diff:.1f}s). Files may be mismatched."
        )
    elif dur_diff > 2.0:
        result['warnings'].append(
            f"Minor duration difference: {dur_diff:.1f}s (acceptable but check if intentional)."
        )

    # --- Convert to frame labels and analyze ---
    labels = intervals_to_frames(intervals, vocab, fps, total_duration=audio_dur)
    if len(labels) == 0:
        result['ok'] = False
        result['warnings'].append("Frame labels are empty.")
        return result

    unique_classes = np.unique(labels)
    result['n_classes_used'] = len(unique_classes)

    pct_N = np.mean(labels == 0)
    result['pct_N'] = pct_N

    if pct_N > 0.8:
        result['warnings'].append(
            f"80%+ of frames are N (no chord): {pct_N*100:.0f}%. "
            "Annotation may be sparse or misaligned."
        )

    if len(unique_classes) == 1:
        chord = vocab.idx_to_chord(unique_classes[0])
        result['warnings'].append(
            f"Only one chord class present: {chord}. Annotation may be corrupt."
        )
        result['ok'] = False

    # --- Chord distribution ---
    if verbose:
        from collections import Counter
        counts = Counter(labels.tolist())
        total = len(labels)
        dist = []
        for cls_idx, count in sorted(counts.items(), key=lambda x: -x[1]):
            chord = vocab.idx_to_chord(cls_idx)
            dist.append(f"    {chord:<10} {count:6d}  ({count/total*100:5.1f}%)")
        result['distribution'] = '\n'.join(dist)

    return result


def main():
    parser = argparse.ArgumentParser(description='Check audio-annotation alignment.')
    parser.add_argument('--manifest', default=None, help='Manifest CSV to check.')
    parser.add_argument('--audio', default=None, help='Single audio file.')
    parser.add_argument('--annotation', default=None, help='Single annotation file.')
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--verbose', action='store_true', help='Print chord distributions.')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    vocab = Vocabulary(cfg['vocab']['type'])
    fps = fps_from_config(cfg['audio'])

    pairs = []
    if args.audio and args.annotation:
        pairs.append((args.audio, args.annotation))
    elif args.manifest:
        with open(args.manifest) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pairs.append((row['audio_path'], row.get('annotation_path', '')))
    else:
        parser.error("Provide --manifest or (--audio and --annotation).")

    print(f"Checking {len(pairs)} audio-annotation pairs...")
    print(f"Vocabulary: {vocab}")
    print(f"Frame rate: {fps:.2f} fps")
    print()

    n_ok = 0
    n_warn = 0
    n_fail = 0

    for audio_path, ann_path in pairs:
        res = check_pair(audio_path, ann_path, vocab, fps, verbose=args.verbose)
        stem = os.path.basename(audio_path)

        if not res['ok']:
            status = "FAIL"
            n_fail += 1
        elif res['warnings']:
            status = "WARN"
            n_warn += 1
        else:
            status = " OK "
            n_ok += 1

        dur_info = ""
        if 'audio_dur' in res and 'ann_dur' in res:
            dur_info = f" audio={res['audio_dur']:.1f}s ann={res['ann_dur']:.1f}s"
            if 'n_intervals' in res:
                dur_info += f" chords={res['n_intervals']}"
            if 'n_classes_used' in res:
                dur_info += f" classes={res['n_classes_used']}"
            if 'pct_N' in res:
                dur_info += f" N={res['pct_N']*100:.0f}%"

        print(f"[{status}] {stem}{dur_info}")

        for w in res.get('warnings', []):
            print(f"       {w}")

        if args.verbose and 'distribution' in res:
            print("       Chord distribution:")
            print(res['distribution'])

        if res['warnings'] or not res['ok']:
            print()

    print(f"\n{'='*60}")
    print(f"Results: {n_ok} OK, {n_warn} warnings, {n_fail} failures out of {len(pairs)} pairs")

    if n_fail > 0:
        print("\nFAILURES found. Fix these before training:")
        print("  - Duration mismatch >5s usually means the audio and annotation are for different songs.")
        print("  - Missing files need to be located or removed from the manifest.")
        sys.exit(1)
    elif n_warn > 0:
        print("\nWarnings present but no critical failures. Proceed with caution.")
        sys.exit(0)
    else:
        print("\nAll pairs look good. Safe to train.")
        sys.exit(0)


if __name__ == '__main__':
    main()
