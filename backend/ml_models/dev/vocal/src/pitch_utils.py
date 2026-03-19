"""Pitch utilities for V9: continuous F0, Viterbi decoding, RPA/RCA metrics."""

import numpy as np
import torch
import torch.nn.functional as F


def compute_rpa(pred_hz, ref_hz, voiced_pred, voiced_ref, tolerance_cents=50):
    """Compute Raw Pitch Accuracy over mutually voiced frames.

    Parameters
    ----------
    pred_hz : np.ndarray
        Predicted fundamental frequency in Hz, shape (N,).
    ref_hz : np.ndarray
        Reference fundamental frequency in Hz, shape (N,).
    voiced_pred : np.ndarray of bool
        Boolean mask of voiced frames in prediction, shape (N,).
    voiced_ref : np.ndarray of bool
        Boolean mask of voiced frames in reference, shape (N,).
    tolerance_cents : float
        Tolerance in cents for a frame to be counted as correct (default 50).

    Returns
    -------
    rpa : float
        Fraction of mutually voiced frames within tolerance.
    correct_count : int
        Number of correct frames.
    total_count : int
        Number of mutually voiced frames.
    """
    pred_hz = np.asarray(pred_hz, dtype=np.float64)
    ref_hz = np.asarray(ref_hz, dtype=np.float64)
    voiced_pred = np.asarray(voiced_pred, dtype=bool)
    voiced_ref = np.asarray(voiced_ref, dtype=bool)

    mutual = voiced_pred & voiced_ref
    total_count = int(np.sum(mutual))

    if total_count == 0:
        return 0.0, 0, 0

    p = pred_hz[mutual]
    r = ref_hz[mutual]

    ratio = np.clip(p / (r + 1e-8), 1e-8, 1e8)
    cents = 1200.0 * np.log2(ratio)

    correct_count = int(np.sum(np.abs(cents) <= tolerance_cents))
    rpa = correct_count / total_count

    return rpa, correct_count, total_count


def compute_rca(pred_hz, ref_hz, voiced_pred, voiced_ref, tolerance_cents=50):
    """Compute Raw Chroma Accuracy over mutually voiced frames.

    Like RPA but ignores octave errors by folding cents into [0, 1200).

    Parameters
    ----------
    pred_hz : np.ndarray
        Predicted fundamental frequency in Hz, shape (N,).
    ref_hz : np.ndarray
        Reference fundamental frequency in Hz, shape (N,).
    voiced_pred : np.ndarray of bool
        Boolean mask of voiced frames in prediction, shape (N,).
    voiced_ref : np.ndarray of bool
        Boolean mask of voiced frames in reference, shape (N,).
    tolerance_cents : float
        Tolerance in cents for a frame to be counted as correct (default 50).

    Returns
    -------
    rca : float
        Fraction of mutually voiced frames within chroma tolerance.
    """
    pred_hz = np.asarray(pred_hz, dtype=np.float64)
    ref_hz = np.asarray(ref_hz, dtype=np.float64)
    voiced_pred = np.asarray(voiced_pred, dtype=bool)
    voiced_ref = np.asarray(voiced_ref, dtype=bool)

    mutual = voiced_pred & voiced_ref
    total_count = int(np.sum(mutual))

    if total_count == 0:
        return 0.0

    p = pred_hz[mutual]
    r = ref_hz[mutual]

    ratio = np.clip(p / (r + 1e-8), 1e-8, 1e8)
    cents = 1200.0 * np.log2(ratio)

    # Fold into [0, 1200) then measure distance from 0 or 1200
    cents_mod = cents % 1200.0
    chroma_dist = np.minimum(cents_mod, 1200.0 - cents_mod)

    correct_count = int(np.sum(chroma_dist <= tolerance_cents))
    rca = correct_count / total_count

    return rca


def voicing_metrics(voiced_pred, voiced_ref):
    """Compute voicing confusion matrix counts.

    Parameters
    ----------
    voiced_pred : np.ndarray of bool
        Boolean mask of voiced frames in prediction, shape (N,).
    voiced_ref : np.ndarray of bool
        Boolean mask of voiced frames in reference, shape (N,).

    Returns
    -------
    dict with keys:
        voicing_tp : int  -- predicted voiced, reference voiced
        voicing_tn : int  -- predicted unvoiced, reference unvoiced
        voicing_fp : int  -- predicted voiced, reference unvoiced
        voicing_fn : int  -- predicted unvoiced, reference voiced
    """
    voiced_pred = np.asarray(voiced_pred, dtype=bool)
    voiced_ref = np.asarray(voiced_ref, dtype=bool)

    tp = int(np.sum(voiced_pred & voiced_ref))
    tn = int(np.sum(~voiced_pred & ~voiced_ref))
    fp = int(np.sum(voiced_pred & ~voiced_ref))
    fn = int(np.sum(~voiced_pred & voiced_ref))

    return {
        "voicing_tp": tp,
        "voicing_tn": tn,
        "voicing_fp": fp,
        "voicing_fn": fn,
    }


def expected_value_f0(pitch_logits, frame_probs, frame_thresh=0.25, min_pitch=21):
    """
    Compute continuous F0 from pitch softmax using expected value.

    Args:
        pitch_logits: [T, 89] raw logits from pitch head
        frame_probs: [T] sigmoid output from frame head
        frame_thresh: voicing threshold for frame head
        min_pitch: lowest MIDI note (bin 1 = this MIDI note)

    Returns:
        expected_hz: [T] continuous F0 in Hz (0.0 for unvoiced)
        expected_midi: [T] continuous MIDI (0.0 for unvoiced)
        is_voiced: [T] boolean voicing decision
    """
    softmax_probs = F.softmax(pitch_logits, dim=-1)  # [T, 89]
    unvoiced_prob = softmax_probs[:, 0]

    voiced_probs = softmax_probs[:, 1:]  # [T, 88]
    voiced_probs = voiced_probs / (voiced_probs.sum(-1, keepdim=True) + 1e-8)

    midi_bins = torch.arange(88, dtype=torch.float32, device=pitch_logits.device) + float(min_pitch)
    expected_midi = (voiced_probs * midi_bins).sum(-1)
    expected_hz = 440.0 * (2.0 ** ((expected_midi - 69.0) / 12.0))

    # Gate: unvoiced bin dominates OR frame head says unvoiced
    is_voiced = (unvoiced_prob < 0.5) & (frame_probs > frame_thresh)
    expected_hz = torch.where(is_voiced, expected_hz, torch.zeros_like(expected_hz))
    expected_midi = torch.where(is_voiced, expected_midi, torch.zeros_like(expected_midi))

    return expected_hz, expected_midi, is_voiced
