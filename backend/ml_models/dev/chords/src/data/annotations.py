"""
Annotation file parsers.

Supports:
  - MIREX/Isophonics .lab format:
      0.000 1.234 C:maj
      1.234 3.100 A:min

  - McGill Billboard .txt format (tab-separated, '#' comment lines):
      # title
      # artist
      0.000000	N
      3.718594	C:maj

Both are parsed into a list of (start_sec, end_sec, chord_str) tuples,
then converted to frame-level integer label arrays via the Vocabulary.
"""

from __future__ import annotations

import numpy as np


def parse_lab(path: str) -> list[tuple[float, float, str]]:
    """
    Parse a .lab file into a list of (start, end, chord) intervals.

    Lines starting with '#' or empty lines are ignored.
    """
    intervals = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start = float(parts[0])
                end = float(parts[1])
                chord = parts[2]
                intervals.append((start, end, chord))
            except ValueError:
                continue
    return intervals


def parse_billboard(path: str) -> list[tuple[float, float, str]]:
    """
    Parse a McGill Billboard annotation file.

    Billboard files use tab-separated onset+chord with no explicit end time.
    The end time of each segment is the start time of the next.
    Lines starting with '#' are metadata comments.
    """
    onsets: list[tuple[float, str]] = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            try:
                onset = float(parts[0])
                chord = parts[1].strip()
                onsets.append((onset, chord))
            except ValueError:
                continue

    intervals = []
    for i, (start, chord) in enumerate(onsets):
        end = onsets[i + 1][0] if i + 1 < len(onsets) else start + 0.5
        intervals.append((start, end, chord))
    return intervals


def intervals_to_frames(
    intervals: list[tuple[float, float, str]],
    vocab,
    fps: float,
    total_duration: float | None = None,
) -> np.ndarray:
    """
    Convert a list of (start, end, chord) intervals to a frame-level label array.

    Args:
        intervals:       List of (start_sec, end_sec, chord_str).
        vocab:           Vocabulary instance for chord_to_idx conversion.
        fps:             Frames per second (sample_rate / hop_length).
        total_duration:  Total audio duration in seconds. If None, inferred from
                         the last interval end time.

    Returns:
        np.ndarray of shape (n_frames,) with integer class indices.
    """
    if not intervals:
        return np.array([], dtype=np.int64)

    if total_duration is None:
        total_duration = intervals[-1][1]

    n_frames = int(np.ceil(total_duration * fps))
    labels = np.zeros(n_frames, dtype=np.int64)  # default: class 0 = N

    for start, end, chord in intervals:
        s = int(start * fps)
        e = min(int(end * fps), n_frames)
        if s < e:
            labels[s:e] = vocab.chord_to_idx(chord)

    return labels


def load_annotation(path: str, vocab, fps: float, total_duration: float | None = None) -> np.ndarray:
    """
    Auto-detect annotation format and return frame-level labels.

    Heuristic: if the file has tab-separated onsets without explicit end times
    (Billboard style), use parse_billboard; otherwise use parse_lab.
    """
    # Read first non-comment line to detect format
    fmt = 'lab'
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) == 2:
                fmt = 'billboard'
            break

    if fmt == 'billboard':
        intervals = parse_billboard(path)
    else:
        intervals = parse_lab(path)

    return intervals_to_frames(intervals, vocab, fps, total_duration)
