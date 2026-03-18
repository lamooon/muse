"""
Classical chroma template matching baseline.

This is NOT the main model — it is a non-DL comparison point.
It gives a rough lower bound that the CRNN must beat convincingly.

Method:
  1. Extract a 12-bin chroma feature per frame.
  2. Build ideal major / minor / dom7 chord templates (binary or cosine).
  3. For each frame, compute cosine similarity to all templates.
  4. Assign the best-matching chord label.

References:
  Fujishima (1999) "Realtime Chord Recognition of Musical Sound" — original idea.
  Müller (2015) "Fundamentals of Music Processing", Springer — good textbook treatment.
"""

from __future__ import annotations

import numpy as np

from src.vocab import NOTE_NAMES, Vocabulary


# Semitone positions for each chord quality relative to the root
_MAJOR_INTERVALS = [0, 4, 7]
_MINOR_INTERVALS = [0, 3, 7]
_DOM7_INTERVALS  = [0, 4, 7, 10]


def _build_template(intervals: list[int], root: int, binary: bool = False) -> np.ndarray:
    """
    Build a 12-dim chroma template for a chord.

    binary=False: weight notes by their perceptual salience
      root=1.0, fifth=0.5, third/7th=0.25 (mimics partial masking)
    binary=True: 1.0 for chord tones, 0.0 elsewhere
    """
    template = np.zeros(12, dtype=np.float32)
    weights = [1.0, 0.25, 0.5, 0.2]  # root, third, fifth, 7th
    for k, interval in enumerate(intervals):
        pc = (root + interval) % 12
        template[pc] = 1.0 if binary else weights[min(k, len(weights) - 1)]
    return template


def build_all_templates(vocab: Vocabulary) -> np.ndarray:
    """
    Build a template matrix for all chords in the vocabulary.

    Returns:
        templates: (n_classes, 12) float32 array, L2-normalised rows.
    """
    n = vocab.n_classes
    templates = np.zeros((n, 12), dtype=np.float32)

    for root_idx, root_name in enumerate(NOTE_NAMES):
        maj_idx = vocab.chord_to_idx(f'{root_name}:maj')
        if maj_idx != 0:
            templates[maj_idx] = _build_template(_MAJOR_INTERVALS, root_idx)

        min_idx = vocab.chord_to_idx(f'{root_name}:min')
        if min_idx != 0:
            templates[min_idx] = _build_template(_MINOR_INTERVALS, root_idx)

        if vocab.vocab_type == 'majmin7':
            d7_idx = vocab.chord_to_idx(f'{root_name}:7')
            if d7_idx != 0:
                templates[d7_idx] = _build_template(_DOM7_INTERVALS, root_idx)

    # L2-normalise each template (except index 0 = N, which stays zero)
    norms = np.linalg.norm(templates, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    templates = templates / norms

    return templates


class ChromaTemplateBaseline:
    """
    Frame-wise chord classifier via cosine similarity to chroma templates.

    A frame is classified as N (no chord) when the best cosine similarity
    falls below `threshold`.
    """

    def __init__(self, vocab: Vocabulary, threshold: float = 0.5):
        self.vocab = vocab
        self.threshold = threshold
        self.templates = build_all_templates(vocab)  # (n_classes, 12)

    def predict(self, chroma: np.ndarray) -> np.ndarray:
        """
        Args:
            chroma: (n_frames, 12) L2-normalised chroma features.

        Returns:
            labels: (n_frames,) integer class indices.
        """
        # (n_frames, n_classes) similarity matrix
        # templates[0] (N) is all zeros → similarity always 0 → N wins only if
        # all chord similarities are below threshold
        sims = chroma @ self.templates.T  # (T, n_classes)

        best_idx = np.argmax(sims, axis=1)          # (T,)
        best_sim = sims[np.arange(len(sims)), best_idx]

        labels = np.where(best_sim >= self.threshold, best_idx, 0)
        return labels.astype(np.int64)

    def predict_file(self, chroma: np.ndarray) -> np.ndarray:
        """Alias for predict()."""
        return self.predict(chroma)
