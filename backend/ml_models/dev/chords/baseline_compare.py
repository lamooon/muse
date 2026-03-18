#!/usr/bin/env python3
"""
Run the classical chroma template matching baseline and evaluate it.

This is NOT the main model. Its purpose is to give a reference floor
that the CRNN must clearly beat to demonstrate the value of deep learning.

Usage:
    python baseline_compare.py \
        --manifest data/manifest.csv \
        --split test \
        --output_dir predictions/baseline/

    python baseline_compare.py \
        --audio audio/song.wav \
        --output predictions/baseline/song.lab

Then evaluate with:
    python evaluate.py \
        --predictions predictions/baseline/ \
        --ground_truth data/annotations/
"""

from __future__ import annotations

import argparse
import os

import csv

import numpy as np
import yaml

from src.vocab import Vocabulary
from src.features.extract import extract_from_file, fps_from_config
from src.models.baseline import ChromaTemplateBaseline
from src.utils.smooth import median_filter, labels_to_intervals
from src.data.annotations import load_annotation

AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aiff'}


def run_baseline_on_file(
    audio_path: str,
    baseline: ChromaTemplateBaseline,
    cfg: dict,
    smooth_window: int = 9,
) -> list[tuple[float, float, str]]:
    """Extract chroma, run baseline, return intervals."""
    feats, duration = extract_from_file(audio_path, cfg['audio'], feature='chroma')
    fps = fps_from_config(cfg['audio'])

    labels = baseline.predict(feats)
    labels = median_filter(labels, window=smooth_window)

    min_dur = cfg['inference']['min_chord_duration']
    intervals = labels_to_intervals(labels, fps, min_duration=min_dur)
    vocab = baseline.vocab
    return [(s, e, vocab.idx_to_chord(c)) for s, e, c in intervals]


def save_lab(intervals, path: str):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        for start, end, chord in intervals:
            f.write(f"{start:.6f}\t{end:.6f}\t{chord}\n")


def frame_accuracy_file(
    audio_path: str,
    ann_path: str,
    baseline: ChromaTemplateBaseline,
    cfg: dict,
) -> tuple[float, int]:
    """Return (frame_accuracy, n_frames) for a single file."""
    audio_cfg = cfg['audio']
    fps = fps_from_config(audio_cfg)
    vocab = baseline.vocab

    feats_c, duration = extract_from_file(audio_path, audio_cfg, feature='chroma')
    n_frames = len(feats_c)
    gt_labels = load_annotation(ann_path, vocab, fps, total_duration=duration)
    gt_labels = gt_labels[:n_frames]

    pred_labels = baseline.predict(feats_c)
    pred_labels = median_filter(pred_labels)

    correct = (pred_labels == gt_labels).sum()
    return float(correct) / n_frames, n_frames


def main():
    parser = argparse.ArgumentParser(description='Classical baseline evaluation.')
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--manifest', default=None,
                        help='Manifest CSV. If provided, processes split.')
    parser.add_argument('--split', default='test', help='Split to evaluate: train/val/test.')
    parser.add_argument('--audio', default=None, help='Single audio file.')
    parser.add_argument('--output_dir', default='predictions/baseline',
                        help='Directory to write .lab prediction files.')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Cosine similarity threshold for N classification.')
    parser.add_argument('--vocab_type', default=None,
                        help='Override vocab type (default: from config).')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    vocab_type = args.vocab_type or cfg['vocab']['type']
    vocab = Vocabulary(vocab_type)
    baseline = ChromaTemplateBaseline(vocab, threshold=args.threshold)
    print(f"Baseline: chroma template matching | vocab={vocab} | threshold={args.threshold}")

    if args.audio:
        intervals = run_baseline_on_file(args.audio, baseline, cfg)
        stem = os.path.splitext(os.path.basename(args.audio))[0]
        out_path = os.path.join(args.output_dir, stem + '.lab')
        save_lab(intervals, out_path)
        print(f"Saved → {out_path}")
        return

    if args.manifest is None:
        parser.error("Provide --manifest or --audio.")

    with open(args.manifest) as f:
        reader = csv.DictReader(f)
        subset = [row for row in reader if row['split'] == args.split]
    print(f"Files in '{args.split}': {len(subset)}")

    total_frames = 0
    total_correct = 0
    skipped = 0

    for row in subset:
        audio_path = row['audio_path']
        ann_path   = row['annotation_path']

        if not os.path.exists(audio_path):
            skipped += 1
            continue

        intervals = run_baseline_on_file(audio_path, baseline, cfg)
        stem = os.path.splitext(os.path.basename(audio_path))[0]
        out_path = os.path.join(args.output_dir, stem + '.lab')
        save_lab(intervals, out_path)

        if os.path.exists(ann_path):
            acc, nf = frame_accuracy_file(audio_path, ann_path, baseline, cfg)
            total_correct += acc * nf
            total_frames += nf
            print(f"  {stem:<40} frame_acc={acc:.3f}")

    if total_frames > 0:
        overall_acc = total_correct / total_frames
        print(f"\nOverall frame accuracy ({args.split}): {overall_acc:.4f} ({overall_acc*100:.1f}%)")

    if skipped:
        print(f"Skipped (audio not found): {skipped}")

    print(f"\nPredictions saved to: {args.output_dir}")
    print("Run evaluate.py on these predictions to get WCSR scores.")


if __name__ == '__main__':
    main()
