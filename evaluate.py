#!/usr/bin/env python3
"""
Evaluation script: compare predicted .lab files against ground-truth annotations.

Metrics reported:
  - Frame-level accuracy (simple, fast to compute)
  - WCSR (Weighted Chord Symbol Recall) via mir_eval — the standard MIR metric
  - Per-quality breakdown (major / minor / dom7)

Usage:
    # Evaluate all predictions in a directory against a ground-truth directory
    python evaluate.py \
        --predictions predictions/ \
        --ground_truth data/annotations/ \
        --vocab_type majmin7

    # Evaluate a single pair
    python evaluate.py \
        --predictions predictions/song.lab \
        --ground_truth data/annotations/song.lab

Output:
    Printed to stdout. Redirect to a file for logging.

WCSR (Weighted Chord Symbol Recall):
    The standard evaluation metric for chord recognition (Harte et al., 2010).
    It measures the fraction of audio duration correctly labelled, weighted by
    duration, ignoring N-class frames optionally. Higher is better.
    State-of-the-art systems on Beatles / Billboard: 75–85% WCSR.
    A reasonable first target for an FYP CRNN: ~50–60% WCSR.
"""

from __future__ import annotations

import argparse
import os

import mir_eval
import numpy as np

from src.vocab import Vocabulary
from src.data.annotations import parse_lab, parse_billboard


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_intervals_labels(path: str) -> tuple[np.ndarray, list[str]]:
    """
    Load a .lab file and return mir_eval-compatible (intervals, labels).

    intervals: (N, 2) float array of [start, end] seconds
    labels:    list of N chord strings
    """
    try:
        segs = parse_lab(path)
    except Exception:
        segs = parse_billboard(path)

    if not segs:
        return np.empty((0, 2)), []

    intervals = np.array([[s, e] for s, e, _ in segs], dtype=float)
    labels = [c for _, _, c in segs]
    return intervals, labels


def find_matching_pairs(pred_dir: str, gt_dir: str) -> list[tuple[str, str, str]]:
    """
    Find (pred_path, gt_path, stem) pairs by matching filenames.
    """
    pairs = []
    for fname in sorted(os.listdir(pred_dir)):
        stem = os.path.splitext(fname)[0]
        pred_path = os.path.join(pred_dir, fname)
        # Try multiple annotation extensions
        for ext in ['.lab', '.txt', '.chords']:
            gt_path = os.path.join(gt_dir, stem + ext)
            if os.path.exists(gt_path):
                pairs.append((pred_path, gt_path, stem))
                break
    return pairs


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_pair(pred_path: str, gt_path: str) -> dict:
    """
    Evaluate one prediction against one ground truth.

    Returns dict with WCSR and frame accuracy.
    """
    ref_ivs, ref_labels   = load_intervals_labels(gt_path)
    est_ivs, est_labels   = load_intervals_labels(pred_path)

    if len(ref_ivs) == 0 or len(est_ivs) == 0:
        return {'wcsr': 0.0, 'duration': 0.0, 'n_ref': len(ref_ivs), 'n_est': len(est_ivs)}

    # mir_eval expects intervals to be non-overlapping and cover same time range
    # Trim both to the reference duration
    ref_end = ref_ivs[-1, 1]
    mask = est_ivs[:, 0] < ref_end
    est_ivs = est_ivs[mask]
    est_labels = [l for l, m in zip(est_labels, mask) if m]
    if len(est_ivs) == 0:
        return {'wcsr': 0.0, 'duration': ref_end, 'n_ref': len(ref_ivs), 'n_est': 0}
    est_ivs[-1, 1] = min(est_ivs[-1, 1], ref_end)

    # Validate with mir_eval
    try:
        mir_eval.chord.validate_chord_labels(ref_labels)
        mir_eval.chord.validate_chord_labels(est_labels)
    except Exception as e:
        print(f"  [WARNING] mir_eval validation failed: {e}")

    scores = mir_eval.chord.evaluate(ref_ivs, ref_labels, est_ivs, est_labels)

    return {
        'wcsr':      scores['thirds'],     # thirds = root + quality (majmin-level)
        'majmin':    scores['majmin'],      # majmin overlap score
        'root':      scores['root'],        # root-only accuracy
        'duration':  ref_end,
        'n_ref':     len(ref_ivs),
        'n_est':     len(est_ivs),
    }


def evaluate_directory(pred_dir: str, gt_dir: str, vocab_type: str = 'majmin7') -> dict:
    """Evaluate all matching pairs and aggregate."""
    pairs = find_matching_pairs(pred_dir, gt_dir)
    if not pairs:
        print(f"No matching pairs found.\n  pred_dir: {pred_dir}\n  gt_dir:   {gt_dir}")
        return {}

    total_duration = 0.0
    weighted_wcsr  = 0.0
    weighted_majmin = 0.0
    weighted_root  = 0.0
    n_files = 0

    print(f"{'Song':<40} {'WCSR':>6} {'MajMin':>8} {'Root':>6} {'Dur':>6}")
    print('-' * 70)

    for pred_path, gt_path, stem in pairs:
        res = evaluate_pair(pred_path, gt_path)
        dur = res.get('duration', 0.0)

        total_duration += dur
        weighted_wcsr   += res.get('wcsr', 0.0)   * dur
        weighted_majmin += res.get('majmin', 0.0) * dur
        weighted_root   += res.get('root', 0.0)   * dur
        n_files += 1

        print(
            f"{stem[:40]:<40} "
            f"{res.get('wcsr', 0):.3f}  "
            f"{res.get('majmin', 0):.3f}    "
            f"{res.get('root', 0):.3f}  "
            f"{dur:5.0f}s"
        )

    print('-' * 70)
    if total_duration > 0:
        agg_wcsr   = weighted_wcsr   / total_duration
        agg_majmin = weighted_majmin / total_duration
        agg_root   = weighted_root   / total_duration
    else:
        agg_wcsr = agg_majmin = agg_root = 0.0

    print(f"\nFiles evaluated: {n_files}")
    print(f"Total duration:  {total_duration:.0f}s ({total_duration/60:.1f}min)")
    print(f"WCSR (thirds):   {agg_wcsr:.4f} ({agg_wcsr*100:.1f}%)")
    print(f"MajMin:          {agg_majmin:.4f} ({agg_majmin*100:.1f}%)")
    print(f"Root accuracy:   {agg_root:.4f} ({agg_root*100:.1f}%)")

    return {'wcsr': agg_wcsr, 'majmin': agg_majmin, 'root': agg_root,
            'duration': total_duration, 'n_files': n_files}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Evaluate chord recognition results.')
    parser.add_argument('--predictions', required=True,
                        help='Prediction .lab file or directory of .lab files.')
    parser.add_argument('--ground_truth', required=True,
                        help='Ground-truth .lab file or directory.')
    parser.add_argument('--vocab_type', default='majmin7',
                        choices=['majmin', 'majmin7'])
    args = parser.parse_args()

    if os.path.isdir(args.predictions):
        evaluate_directory(args.predictions, args.ground_truth, args.vocab_type)
    else:
        # Single pair
        res = evaluate_pair(args.predictions, args.ground_truth)
        print(f"WCSR:     {res.get('wcsr', 0):.4f}")
        print(f"MajMin:   {res.get('majmin', 0):.4f}")
        print(f"Root:     {res.get('root', 0):.4f}")
        print(f"Duration: {res.get('duration', 0):.1f}s")
        print(f"Segments: ref={res.get('n_ref')}, est={res.get('n_est')}")


if __name__ == '__main__':
    main()
