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


def viterbi_decode_pitch(pitch_logits, frame_probs, frame_thresh=0.25,
                         min_pitch=21, transition_lambda=5.0,
                         jump_penalty=20.0, voicing_cost=8.0):
    """
    Viterbi pitch tracking with 89 states (88 pitch + 1 unvoiced).

    Args:
        pitch_logits: [T, 89] raw logits
        frame_probs: [T] sigmoid frame probabilities
        transition_lambda: cost multiplier for pitch transitions
        jump_penalty: extra cost per semitone beyond 1 for large jumps
        voicing_cost: fixed cost for transitioning between voiced/unvoiced

    Returns:
        decoded_midi: [T] float numpy array of continuous MIDI values (0 = unvoiced)
        decoded_hz: [T] float numpy array of Hz (0 = unvoiced)
        is_voiced: [T] boolean numpy array
    """
    T, num_classes = pitch_logits.shape
    assert num_classes == 89

    softmax = F.softmax(pitch_logits, dim=-1).cpu().numpy()
    frame_p = frame_probs.cpu().numpy()

    N = 89  # 88 pitch + 1 unvoiced

    # Observation costs: symmetric formulation combining pitch head + frame head
    obs_cost = np.zeros((T, N), dtype=np.float32)
    voiced_sum = softmax[:, 1:].sum(axis=1, keepdims=True)
    voiced_norm = softmax[:, 1:] / (voiced_sum + 1e-10)

    # Pitched: -log(P_pitch_bin * P_frame_voiced)
    obs_cost[:, :88] = -np.log(voiced_norm + 1e-10) - np.log(frame_p[:, None] + 1e-10)
    # Unvoiced: -log(P_pitch_unvoiced * P_frame_unvoiced)
    obs_cost[:, 88] = -np.log(softmax[:, 0] + 1e-10) - np.log(1.0 - frame_p + 1e-10)

    # Transition costs (precomputed)
    trans = np.zeros((N, N), dtype=np.float32)
    for i in range(88):
        for j in range(88):
            delta = abs(i - j)
            if delta <= 1:
                trans[i, j] = transition_lambda * (delta ** 2)
            else:
                trans[i, j] = transition_lambda * 1.0 + jump_penalty * (delta - 1)
        trans[i, 88] = voicing_cost
        trans[88, i] = voicing_cost
    trans[88, 88] = 0.0

    # Viterbi forward pass (vectorized over states)
    V = np.full((T, N), np.inf, dtype=np.float32)
    backptr = np.zeros((T, N), dtype=np.int32)
    V[0] = obs_cost[0]

    for t in range(1, T):
        cost_matrix = V[t-1, :, None] + trans  # [from_state, to_state]
        V[t] = cost_matrix.min(axis=0) + obs_cost[t]
        backptr[t] = cost_matrix.argmin(axis=0)

    # Backtrace
    states = np.zeros(T, dtype=np.int32)
    states[-1] = np.argmin(V[-1])
    for t in range(T - 2, -1, -1):
        states[t] = backptr[t + 1, states[t + 1]]

    # Convert to continuous MIDI using expected-value in +/-1 bin neighborhood
    decoded_midi = np.zeros(T, dtype=np.float32)
    decoded_hz = np.zeros(T, dtype=np.float32)
    is_voiced = states < 88

    for t in range(T):
        if not is_voiced[t]:
            continue
        center = states[t]
        lo = max(0, center - 1)
        hi = min(87, center + 1)
        local_probs = softmax[t, lo+1:hi+2]  # +1 because idx 0 is unvoiced
        local_probs = local_probs / (local_probs.sum() + 1e-10)
        local_midi = np.arange(lo, hi + 1, dtype=np.float32) + min_pitch
        decoded_midi[t] = (local_probs * local_midi).sum()
        decoded_hz[t] = 440.0 * (2.0 ** ((decoded_midi[t] - 69.0) / 12.0))

    return decoded_midi, decoded_hz, is_voiced
