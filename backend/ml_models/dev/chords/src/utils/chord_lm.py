"""
Chord progression language model for improved decoding.

Learns chord transition probabilities from training annotations
and uses them to build a transition matrix for Viterbi decoding.
This acts like a "spell-checker" for chord sequences — common
progressions (e.g., I-IV-V-I) get boosted, unlikely transitions
(e.g., N → G#:min → N → G#:min) get penalized.

Usage:
    # Train the language model from annotations
    python -m src.utils.chord_lm \
        --annotations data/annotations \
        --output data/chord_lm.json \
        --vocab_type majmin7

    # The resulting transition matrix can be used by inference.py
    # for Viterbi decoding with learned transitions instead of uniform.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.vocab import Vocabulary
from src.data.annotations import parse_lab


def build_transition_matrix(
    annotation_dir: str,
    vocab: Vocabulary,
    smoothing: float = 1.0,
) -> np.ndarray:
    """
    Build a chord transition probability matrix from .lab annotation files.

    Args:
        annotation_dir: Directory containing .lab files (searched recursively).
        vocab: Vocabulary instance for chord-to-index mapping.
        smoothing: Laplace smoothing count (1.0 = add-one smoothing).

    Returns:
        (n_classes, n_classes) transition probability matrix where
        trans[i, j] = P(chord_j | chord_i).
    """
    n = vocab.n_classes
    counts = np.full((n, n), smoothing, dtype=np.float64)

    n_files = 0
    n_transitions = 0

    for root, _, files in os.walk(annotation_dir):
        for fname in sorted(files):
            if not fname.endswith('.lab'):
                continue

            path = os.path.join(root, fname)
            intervals = parse_lab(path)
            if len(intervals) < 2:
                continue

            n_files += 1
            for i in range(len(intervals) - 1):
                curr_chord = intervals[i][2]
                next_chord = intervals[i + 1][2]
                curr_idx = vocab.chord_to_idx(curr_chord)
                next_idx = vocab.chord_to_idx(next_chord)
                counts[curr_idx, next_idx] += 1
                n_transitions += 1

    # Normalize rows to probabilities
    row_sums = counts.sum(axis=1, keepdims=True)
    trans = counts / row_sums

    print(f"Built transition matrix from {n_files} files, {n_transitions} transitions")
    return trans


def save_chord_lm(
    trans: np.ndarray,
    vocab: Vocabulary,
    output_path: str,
    annotation_dir: str,
):
    """Save transition matrix and metadata as JSON."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    data = {
        'vocab_type': vocab.vocab_type,
        'n_classes': vocab.n_classes,
        'idx2chord': [vocab.idx_to_chord(i) for i in range(vocab.n_classes)],
        'transition_matrix': trans.tolist(),
        'source': annotation_dir,
    }

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Saved chord LM to {output_path}")


def load_chord_lm(path: str) -> tuple[np.ndarray, dict]:
    """
    Load a saved chord LM.

    Returns:
        (transition_matrix, metadata_dict)
    """
    with open(path) as f:
        data = json.load(f)

    trans = np.array(data['transition_matrix'], dtype=np.float64)
    return trans, data


def top_transitions(trans: np.ndarray, vocab: Vocabulary, top_k: int = 5):
    """Print the most common chord transitions (for debugging)."""
    n = vocab.n_classes
    print(f"\nTop {top_k} transitions per chord:")
    print("-" * 50)

    for i in range(n):
        chord = vocab.idx_to_chord(i)
        top_indices = np.argsort(trans[i])[::-1][:top_k]
        transitions = []
        for j in top_indices:
            prob = trans[i, j]
            if prob > 0.01:
                transitions.append(f"{vocab.idx_to_chord(j)} ({prob:.2f})")
        if transitions:
            print(f"  {chord:>8} → {', '.join(transitions)}")


def main():
    parser = argparse.ArgumentParser(description='Build chord progression language model.')
    parser.add_argument('--annotations', required=True, help='Directory of .lab annotation files.')
    parser.add_argument('--output', default='data/chord_lm.json', help='Output JSON file.')
    parser.add_argument('--vocab_type', default='majmin7', choices=['majmin', 'majmin7'])
    parser.add_argument('--smoothing', type=float, default=1.0, help='Laplace smoothing count.')
    parser.add_argument('--show_top', type=int, default=5, help='Show top N transitions per chord.')
    args = parser.parse_args()

    vocab = Vocabulary(args.vocab_type)
    trans = build_transition_matrix(args.annotations, vocab, smoothing=args.smoothing)
    save_chord_lm(trans, vocab, args.output, args.annotations)

    if args.show_top > 0:
        top_transitions(trans, vocab, top_k=args.show_top)


if __name__ == '__main__':
    main()
