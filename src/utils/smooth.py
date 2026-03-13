"""
Temporal smoothing and post-processing for frame-level chord predictions.

Two methods are provided:

1. median_filter  — simple, fast, no training required.
   Useful for removing single-frame blips. A window of 5–11 frames (~0.1–0.25s)
   works well in practice.

2. viterbi_decode  — Hidden Markov Model decoding with a learned or fixed
   transition matrix. Encourages chord segments to persist for a minimum
   duration. Requires probabilities (not just argmax labels).

Start with median_filter (it is free). Graduate to Viterbi once you have
a transition matrix estimated from your training annotations.

TODO: estimate HMM transition matrix from training chord distributions.
TODO: add minimum segment duration enforcement as a post-processing step.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter as scipy_median_filter


def median_filter(labels: np.ndarray, window: int = 9) -> np.ndarray:
    """
    Apply a 1D median filter over frame-level predictions.

    Args:
        labels: (n_frames,) integer class indices.
        window: Filter window size in frames. Must be odd; will be made odd
                automatically.

    Returns:
        Smoothed labels of the same shape.
    """
    if window % 2 == 0:
        window += 1
    return scipy_median_filter(labels, size=window).astype(np.int64)


def viterbi_decode(
    log_probs: np.ndarray,
    transition_log: np.ndarray,
) -> np.ndarray:
    """
    Viterbi decoding over frame-level log-probabilities.

    Args:
        log_probs:      (n_frames, n_classes) log-softmax probabilities.
        transition_log: (n_classes, n_classes) log transition matrix.
                        transition_log[i, j] = log P(chord_j | chord_i).

    Returns:
        labels: (n_frames,) integer class indices.
    """
    T, K = log_probs.shape
    # dp[t, k] = log P of best path ending at class k at time t
    dp = np.full((T, K), -np.inf, dtype=np.float64)
    backpointer = np.zeros((T, K), dtype=np.int32)

    dp[0] = log_probs[0]

    for t in range(1, T):
        # (K_prev, K_next): from each prev state, to each next state
        scores = dp[t - 1, :, None] + transition_log  # (K, K)
        backpointer[t] = np.argmax(scores, axis=0)
        dp[t] = scores[backpointer[t], np.arange(K)] + log_probs[t]

    # Traceback
    labels = np.zeros(T, dtype=np.int32)
    labels[T - 1] = np.argmax(dp[T - 1])
    for t in range(T - 2, -1, -1):
        labels[t] = backpointer[t + 1, labels[t + 1]]

    return labels.astype(np.int64)


def make_uniform_transition(n_classes: int, self_loop: float = 0.9) -> np.ndarray:
    """
    Build a simple transition matrix with a strong self-loop prior.

    self_loop probability stays in the same chord.
    Remaining probability is distributed uniformly over all other chords.

    This is a reasonable starting point before you have empirical statistics.

    Args:
        n_classes:  Number of chord classes.
        self_loop:  Probability of staying in the same chord. Try 0.8–0.95.

    Returns:
        log_transition: (n_classes, n_classes) log-probability matrix.
    """
    off_diag = (1.0 - self_loop) / max(n_classes - 1, 1)
    trans = np.full((n_classes, n_classes), off_diag)
    np.fill_diagonal(trans, self_loop)
    return np.log(trans + 1e-10)


def labels_to_intervals(
    labels: np.ndarray,
    fps: float,
    min_duration: float = 0.1,
) -> list[tuple[float, float, int]]:
    """
    Convert frame-level labels to a list of (start_sec, end_sec, class_idx) intervals.

    Consecutive identical labels are merged. Segments shorter than min_duration
    are absorbed into the neighbouring segment with more frames.

    Args:
        labels:       (n_frames,) integer class indices.
        fps:          Frames per second.
        min_duration: Minimum segment duration in seconds.

    Returns:
        List of (start_sec, end_sec, class_idx) sorted by start time.
    """
    if len(labels) == 0:
        return []

    # Step 1: run-length encode
    segments: list[tuple[int, int, int]] = []  # (start_frame, end_frame, class)
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            segments.append((start, i, int(labels[start])))
            start = i
    segments.append((start, len(labels), int(labels[start])))

    # Step 2: merge short segments (simple greedy approach)
    min_frames = int(min_duration * fps)
    merged = True
    while merged and len(segments) > 1:
        merged = False
        new_segs = []
        i = 0
        while i < len(segments):
            s, e, c = segments[i]
            if (e - s) < min_frames and len(segments) > 1:
                # Merge into longer neighbour
                merged = True
                if i == 0:
                    # merge forward
                    ns, ne, nc = segments[i + 1]
                    new_segs.append((s, ne, nc))
                    i += 2
                elif i == len(segments) - 1:
                    # merge backward
                    prev_s, prev_e, prev_c = new_segs[-1]
                    new_segs[-1] = (prev_s, e, prev_c)
                    i += 1
                else:
                    # merge into longer neighbour
                    prev_len = segments[i - 1][1] - segments[i - 1][0]
                    next_len = segments[i + 1][1] - segments[i + 1][0]
                    if prev_len >= next_len:
                        prev_s, prev_e, prev_c = new_segs[-1]
                        new_segs[-1] = (prev_s, e, prev_c)
                        i += 1
                    else:
                        ns, ne, nc = segments[i + 1]
                        new_segs.append((s, ne, nc))
                        i += 2
            else:
                new_segs.append((s, e, c))
                i += 1
        segments = new_segs

    return [(s / fps, e / fps, c) for s, e, c in segments]
