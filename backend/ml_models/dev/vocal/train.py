#!/usr/bin/env python3
"""
Vocal Melody Transcription — Training Script
ROSVOT-style Conformer + U-Net with MERT pretrained encoder.

Usage:
    python train.py                          # Train with defaults
    python train.py --epochs 30 --batch_size 4
    python train.py --eval_only --checkpoint outputs/best.pt
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from collections import defaultdict


def get_device():
    """Auto-detect best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from model import VocalTranscriptionModel, TranscriptionLoss
from dataset import VocalTranscriptionDataset, collate_fn
from pitch_utils import expected_value_f0, viterbi_decode_pitch, compute_rpa, compute_rca, voicing_metrics


# ─── Config (replaces YAML) ─────────────────────────

def get_config():
    p = argparse.ArgumentParser(description="Vocal Melody Transcription Training")

    # Model
    p.add_argument("--encoder", default="m-a-p/MERT-v1-95M")
    p.add_argument("--encoder_hidden", type=int, default=768)
    p.add_argument("--unet_channels", type=int, nargs='+', default=[256, 512, 512])
    p.add_argument("--conformer_layers", type=int, default=4)
    p.add_argument("--conformer_heads", type=int, default=8)
    p.add_argument("--conformer_ff_dim", type=int, default=2048)
    p.add_argument("--conformer_conv_kernel", type=int, default=31)
    p.add_argument("--num_pitches", type=int, default=88)  # MIDI 21-108
    p.add_argument("--dropout", type=float, default=0.1)

    # Audio
    p.add_argument("--sample_rate", type=int, default=24000)
    p.add_argument("--hop_length", type=int, default=240)  # 100fps
    p.add_argument("--segment_length", type=float, default=10.0)

    # Training
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accumulate_grad", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--encoder_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no_fp16", dest="fp16", action="store_false")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    # Loss weights
    p.add_argument("--w_onset", type=float, default=1.0)
    p.add_argument("--w_pitch", type=float, default=1.0)
    p.add_argument("--w_frame", type=float, default=0.5)
    p.add_argument("--focal_alpha", type=float, default=0.85)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--pitch_sigma", type=float, default=0.0,
                   help="Gaussian pitch label smoothing sigma (semitones). 0=uniform smoothing.")

    # Eval thresholds
    p.add_argument("--onset_threshold", type=float, default=0.45)
    p.add_argument("--frame_threshold", type=float, default=0.25)
    p.add_argument("--onset_tolerance_ms", type=float, default=50)
    p.add_argument("--pitch_tolerance_cents", type=float, default=50)

    # Paths
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--checkpoint", default=None, help="Resume from checkpoint")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--per_dataset", action="store_true",
                   help="Report per-dataset metrics breakdown in eval")
    p.add_argument("--datasets", nargs='+', default=None,
                   help="Train on subset of datasets for ablation (e.g. --datasets mir_st500 dali)")
    p.add_argument("--augment", action="store_true",
                   help="Enable on-the-fly augmentation (no pre-stored aug files needed)")
    p.add_argument("--refine", action="store_true",
                   help="Run analysis-by-synthesis refinement on eval output")
    p.add_argument("--refine_bpm", type=float, default=None,
                   help="BPM for AbS refinement (auto-detect if not set)")
    p.add_argument("--refine_iter", type=int, default=5,
                   help="Max AbS refinement iterations")
    p.add_argument("--device", default=None,
                   help="Force device (cuda/mps/cpu). Auto-detects if not set.")

    # V9 ablation flags
    p.add_argument("--no_viterbi", action="store_true",
                   help="Disable Viterbi decoding (ablation A1)")
    p.add_argument("--no_expected_value", action="store_true",
                   help="Disable expected-value F0 (ablation A2)")
    p.add_argument("--refine_scoring", default="harmonics",
                   choices=["harmonics", "chroma"],
                   help="AbS scoring method (default: harmonics)")

    return p.parse_args()


# ─── Frame-Level Metrics (training monitoring) ──────

def compute_metrics(onset_logits, frame_logits, pitch_logits,
                    onset_targets, frame_targets, pitch_targets,
                    lengths, onset_thresh=0.45, frame_thresh=0.25):
    """Compute frame-level onset F1, pitch accuracy, frame F1."""
    results = {'onset_tp': 0, 'onset_fp': 0, 'onset_fn': 0,
               'frame_tp': 0, 'frame_fp': 0, 'frame_fn': 0,
               'pitch_correct': 0, 'pitch_total': 0}

    onset_probs = torch.sigmoid(onset_logits.squeeze(-1))
    frame_probs = torch.sigmoid(frame_logits.squeeze(-1))
    pitch_preds = pitch_logits.argmax(dim=-1)

    B, T = onset_targets.shape
    for b in range(B):
        L = lengths[b].item() if lengths is not None else T

        # Onset F1 (binarize soft targets at 0.5 for metric computation)
        onset_pred = (onset_probs[b, :L] > onset_thresh).float()
        onset_gt = (onset_targets[b, :L] > 0.5).float()
        results['onset_tp'] += (onset_pred * onset_gt).sum().item()
        results['onset_fp'] += (onset_pred * (1 - onset_gt)).sum().item()
        results['onset_fn'] += ((1 - onset_pred) * onset_gt).sum().item()

        # Frame F1
        frame_pred = (frame_probs[b, :L] > frame_thresh).float()
        frame_gt = frame_targets[b, :L]
        results['frame_tp'] += (frame_pred * frame_gt).sum().item()
        results['frame_fp'] += (frame_pred * (1 - frame_gt)).sum().item()
        results['frame_fn'] += ((1 - frame_pred) * frame_gt).sum().item()

        # Pitch accuracy (only on voiced frames)
        voiced = frame_gt > 0.5
        if voiced.any():
            results['pitch_correct'] += (pitch_preds[b, :L][voiced] == pitch_targets[b, :L][voiced]).sum().item()
            results['pitch_total'] += voiced.sum().item()

    return results


def aggregate_metrics(all_results):
    """Aggregate batch metrics into F1 scores."""
    def f1(tp, fp, fn):
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        return 2 * p * r / (p + r + 1e-8), p, r

    onset_f1, onset_p, onset_r = f1(
        all_results['onset_tp'], all_results['onset_fp'], all_results['onset_fn'])
    frame_f1, frame_p, frame_r = f1(
        all_results['frame_tp'], all_results['frame_fp'], all_results['frame_fn'])
    pitch_acc = (all_results['pitch_correct'] / (all_results['pitch_total'] + 1e-8))

    return {
        'onset_f1': onset_f1, 'onset_precision': onset_p, 'onset_recall': onset_r,
        'frame_f1': frame_f1, 'frame_precision': frame_p, 'frame_recall': frame_r,
        'pitch_accuracy': pitch_acc,
    }


# ─── Note-Level Metrics (mir_eval, for reporting) ───

def _midi_to_hz(midi_note):
    """Convert MIDI note number to Hz."""
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _gaussian_smooth(arr, sigma=1.0):
    """1D Gaussian smoothing."""
    if sigma <= 0:
        return arr
    radius = int(3 * sigma)
    kernel = np.array([np.exp(-0.5 * (x / sigma) ** 2)
                        for x in range(-radius, radius + 1)])
    kernel /= kernel.sum()
    return np.convolve(arr, kernel, mode='same')


def _median_filter(arr, window=5):
    """1D median filter for pitch predictions."""
    half = window // 2
    out = arr.copy()
    for t in range(len(arr)):
        lo = max(0, t - half)
        hi = min(len(arr), t + half + 1)
        vals = arr[lo:hi]
        nonzero = vals[vals > 0]
        if len(nonzero) > 0:
            out[t] = int(np.median(nonzero))
    return out


def _voicing_hysteresis(frame_probs, enter_thresh=0.5, exit_thresh=0.2):
    """Two-threshold voicing: high to enter, low to exit. Prevents flickering."""
    voiced = np.zeros(len(frame_probs), dtype=bool)
    in_voiced = False
    for t in range(len(frame_probs)):
        if in_voiced:
            if frame_probs[t] < exit_thresh:
                in_voiced = False
            else:
                voiced[t] = True
        else:
            if frame_probs[t] >= enter_thresh:
                in_voiced = True
                voiced[t] = True
    return voiced


def _peak_pick(probs, threshold, nms_window=9):
    """Find onset peaks via local-max NMS. Returns list of frame indices."""
    peaks = []
    half = nms_window // 2
    for t in range(len(probs)):
        if probs[t] < threshold:
            continue
        lo = max(0, t - half)
        hi = min(len(probs), t + half + 1)
        if probs[t] >= max(probs[lo:hi]):
            peaks.append(t)
    return peaks


def _merge_short_gaps(notes, min_gap_sec=0.05):
    """Merge consecutive notes of same pitch separated by <min_gap_sec."""
    if len(notes) <= 1:
        return notes
    merged = [notes[0]]
    for note in notes[1:]:
        prev = merged[-1]
        same_pitch = abs(note[2] - prev[2]) < 0.01  # same Hz
        short_gap = note[0] - prev[1] < min_gap_sec
        if same_pitch and short_gap:
            merged[-1] = (prev[0], note[1], prev[2])  # extend previous note
        else:
            merged.append(note)
    return merged


def frames_to_notes(onset_probs, frame_probs, pitch_preds,
                    num_frames, fps, min_pitch=21,
                    onset_thresh=0.45, frame_thresh=0.25,
                    min_note_dur_sec=0.05, continuous_pitch=False):
    """
    Convert frame-level predictions to note events with full post-processing:
    1. Gaussian smooth onset probs
    2. Median filter pitch predictions
    3. Voicing hysteresis (two thresholds)
    4. Peak-pick onsets (NMS)
    5. Note construction with pitch voting
    6. Short gap merging
    7. Min duration filter

    Returns list of (onset_sec, offset_sec, pitch_hz).
    """
    # Scale post-processing params to temporal resolution (calibrated at 50fps)
    scale = fps / 50
    sigma = 1.0 * scale
    median_window = max(3, int(5 * scale) | 1)  # ensure odd
    nms_window = max(5, int(9 * scale) | 1)      # ensure odd

    # 1. Smooth onset probabilities
    onset_smooth = _gaussian_smooth(onset_probs[:num_frames], sigma=sigma)

    # 2. Median filter pitch predictions (reduce isolated errors)
    #    Skip for continuous_pitch — Viterbi output is already smooth
    if continuous_pitch:
        pitch_filtered = pitch_preds[:num_frames].copy()
    else:
        pitch_filtered = _median_filter(pitch_preds[:num_frames], window=median_window)

    # 3. Voicing hysteresis
    voiced = _voicing_hysteresis(frame_probs[:num_frames],
                                  enter_thresh=frame_thresh + 0.15,
                                  exit_thresh=max(frame_thresh - 0.1, 0.1))

    # 4. Peak-pick onsets
    onset_frames = _peak_pick(onset_smooth, onset_thresh, nms_window=nms_window)

    # 5. Note construction with pitch voting
    notes = []
    for i, t in enumerate(onset_frames):
        if not voiced[t]:
            continue
        if pitch_filtered[t] <= 0:
            continue

        # Find offset: next onset, or first unvoiced frame
        next_onset = onset_frames[i + 1] if i + 1 < len(onset_frames) else num_frames
        end = t + 1
        while end < min(next_onset, num_frames):
            if not voiced[end]:
                break
            end += 1

        if end <= t + 1:
            continue

        # Pitch voting: median pitch across all frames in this note
        note_pitches = pitch_filtered[t:end]
        nonzero = note_pitches[note_pitches > 0]
        if len(nonzero) == 0:
            continue
        voted_pitch = np.median(nonzero)
        if not continuous_pitch:
            voted_pitch = int(voted_pitch)

        onset_sec = t / fps
        offset_sec = end / fps
        duration = offset_sec - onset_sec
        if duration >= min_note_dur_sec:
            if continuous_pitch:
                midi = voted_pitch  # already absolute MIDI from Viterbi
            else:
                midi = voted_pitch + min_pitch - 1  # bin index to MIDI
            notes.append((onset_sec, offset_sec, _midi_to_hz(midi)))

    # 6. Merge short gaps (same pitch, <50ms apart)
    notes = _merge_short_gaps(notes, min_gap_sec=0.05)

    return notes


def get_note_confidences(notes, pitch_max_probs, fps):
    """Return mean max-pitch-probability for each note's frame span."""
    confs = []
    for (onset, offset, _) in notes:
        start_f = int(onset * fps)
        end_f = int(offset * fps)
        start_f = max(0, min(start_f, len(pitch_max_probs) - 1))
        end_f = max(start_f + 1, min(end_f, len(pitch_max_probs)))
        confs.append(float(np.mean(pitch_max_probs[start_f:end_f])))
    return confs


def gt_frames_to_notes(onset_targets, frame_targets, pitch_targets,
                       num_frames, fps, min_pitch=21):
    """
    Convert ground-truth frame-level targets to note events.

    Returns list of (onset_sec, offset_sec, pitch_hz).
    """
    notes = []
    in_note = False
    note_onset = 0
    note_pitch = 0

    for t in range(num_frames):
        is_onset = onset_targets[t] > 0.5
        is_voiced = frame_targets[t] > 0.5
        pitch = pitch_targets[t]

        if is_onset and is_voiced and pitch > 0:
            if in_note:
                onset_sec = note_onset / fps
                offset_sec = t / fps
                if offset_sec > onset_sec:
                    midi = note_pitch + min_pitch - 1
                    notes.append((onset_sec, offset_sec, _midi_to_hz(midi)))
            in_note = True
            note_onset = t
            note_pitch = pitch
        elif in_note and (not is_voiced or pitch != note_pitch):
            onset_sec = note_onset / fps
            offset_sec = t / fps
            if offset_sec > onset_sec:
                midi = note_pitch + min_pitch - 1
                notes.append((onset_sec, offset_sec, _midi_to_hz(midi)))
            in_note = False

    if in_note:
        onset_sec = note_onset / fps
        offset_sec = num_frames / fps
        if offset_sec > onset_sec:
            midi = note_pitch + min_pitch - 1
            notes.append((onset_sec, offset_sec, _midi_to_hz(midi)))

    return notes


def compute_note_metrics_single(pred_notes, ref_notes, onset_tol=0.05, pitch_tol=50.0):
    """
    Compute note-level precision/recall/F1 for a SINGLE track using mir_eval.

    Args:
        pred_notes: list of (onset_sec, offset_sec, pitch_hz) for one track
        ref_notes: list of (onset_sec, offset_sec, pitch_hz) for one track
        onset_tol: onset tolerance in seconds (default 50ms)
        pitch_tol: pitch tolerance in cents (default 50)

    Returns dict with note_precision, note_recall, note_f1.
    """
    import mir_eval

    if len(ref_notes) == 0 and len(pred_notes) == 0:
        return {'note_precision': 1.0, 'note_recall': 1.0, 'note_f1': 1.0}
    if len(ref_notes) == 0:
        return {'note_precision': 0.0, 'note_recall': 1.0, 'note_f1': 0.0}
    if len(pred_notes) == 0:
        return {'note_precision': 1.0, 'note_recall': 0.0, 'note_f1': 0.0}

    ref_intervals = np.array([(n[0], n[1]) for n in ref_notes])
    ref_pitches = np.array([n[2] for n in ref_notes])
    est_intervals = np.array([(n[0], n[1]) for n in pred_notes])
    est_pitches = np.array([n[2] for n in pred_notes])

    precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_pitches,
        est_intervals, est_pitches,
        onset_tolerance=onset_tol,
        pitch_tolerance=pitch_tol,
        offset_ratio=None,  # onset-only (no offset matching)
    )

    return {
        'note_precision': precision,
        'note_recall': recall,
        'note_f1': f1,
    }


def aggregate_note_metrics(all_pred_notes, all_ref_notes,
                           onset_tol=0.05, pitch_tol=50.0):
    """
    Compute note-level metrics per track, then macro-average.

    Matching is done independently per track (as mir_eval requires),
    then precision/recall/F1 are averaged across tracks.

    Args:
        all_pred_notes: list of lists, one per track
        all_ref_notes: list of lists, one per track

    Returns dict with note_precision, note_recall, note_f1.
    """
    precisions, recalls, f1s = [], [], []

    for pred, ref in zip(all_pred_notes, all_ref_notes):
        m = compute_note_metrics_single(pred, ref,
                                        onset_tol=onset_tol,
                                        pitch_tol=pitch_tol)
        precisions.append(m['note_precision'])
        recalls.append(m['note_recall'])
        f1s.append(m['note_f1'])

    if not f1s:
        return {'note_precision': 0.0, 'note_recall': 0.0, 'note_f1': 0.0}

    return {
        'note_precision': float(np.mean(precisions)),
        'note_recall': float(np.mean(recalls)),
        'note_f1': float(np.mean(f1s)),
    }


# ─── Training Loop ───────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, scheduler, cfg, epoch, device):
    model.train()
    total_loss = 0
    loss_components = {'onset': 0, 'pitch': 0, 'frame': 0}
    num_batches = 0
    optimizer.zero_grad()

    for i, batch in enumerate(loader):
        audio = batch['audio'].to(device)
        onset_t = batch['onset'].to(device)
        frame_t = batch['frame'].to(device)
        pitch_t = batch['pitch'].to(device)
        lengths = batch['lengths'].to(device)
        target_frames = onset_t.shape[1]

        with autocast(enabled=cfg.fp16):
            onset_out, frame_out, pitch_out = model(audio, target_frames=target_frames)

            # Align predictions to target length
            T_pred = onset_out.shape[1]
            T_tgt = onset_t.shape[1]
            if T_pred != T_tgt:
                onset_out = nn.functional.interpolate(
                    onset_out.transpose(1, 2), size=T_tgt, mode='linear', align_corners=False
                ).transpose(1, 2)
                frame_out = nn.functional.interpolate(
                    frame_out.transpose(1, 2), size=T_tgt, mode='linear', align_corners=False
                ).transpose(1, 2)
                pitch_out = nn.functional.interpolate(
                    pitch_out.transpose(1, 2), size=T_tgt, mode='linear', align_corners=False
                ).transpose(1, 2)

            losses = criterion(onset_out, frame_out, pitch_out,
                               onset_t, frame_t, pitch_t, lengths)
            loss = losses['total'] / cfg.accumulate_grad

        scaler.scale(loss).backward()

        if (i + 1) % cfg.accumulate_grad == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        total_loss += losses['total'].item()
        for k in ['onset', 'pitch', 'frame']:
            loss_components[k] += losses[k].item()
        num_batches += 1

        if (i + 1) % 50 == 0:
            avg = total_loss / num_batches
            print(f"  [{i+1}/{len(loader)}] loss={avg:.4f} "
                  f"onset={loss_components['onset']/num_batches:.4f} "
                  f"pitch={loss_components['pitch']/num_batches:.4f} "
                  f"frame={loss_components['frame']/num_batches:.4f}")

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, cfg, device, note_level=False, per_dataset=False):
    """
    Evaluate model on a dataset.

    Args:
        note_level: if True, also compute mir_eval note-level metrics
        per_dataset: if True, also compute per-source-dataset breakdowns
    """
    model.eval()
    total_loss = 0
    all_metrics = {'onset_tp': 0, 'onset_fp': 0, 'onset_fn': 0,
                   'frame_tp': 0, 'frame_fp': 0, 'frame_fn': 0,
                   'pitch_correct': 0, 'pitch_total': 0}
    num_batches = 0

    # For note-level metrics
    all_note_pred = []
    all_note_ref = []
    all_note_conf = []  # per-note pitch confidence (for AbS gating)
    all_rpa_data = []   # V9: per-batch RPA/RCA/voicing accumulator
    fps = cfg.sample_rate // cfg.hop_length
    min_pitch = 21

    # For per-dataset metrics
    per_ds_metrics = defaultdict(lambda: {
        'onset_tp': 0, 'onset_fp': 0, 'onset_fn': 0,
        'frame_tp': 0, 'frame_fp': 0, 'frame_fn': 0,
        'pitch_correct': 0, 'pitch_total': 0,
    })
    per_ds_notes_pred = defaultdict(list)
    per_ds_notes_ref = defaultdict(list)

    for batch in loader:
        audio = batch['audio'].to(device)
        onset_t = batch['onset'].to(device)
        frame_t = batch['frame'].to(device)
        pitch_t = batch['pitch'].to(device)
        lengths = batch['lengths'].to(device)
        sources = batch.get('sources', ['unknown'] * audio.shape[0])
        target_frames = onset_t.shape[1]

        with autocast(enabled=cfg.fp16):
            onset_out, frame_out, pitch_out = model(audio, target_frames=target_frames)

            T_pred = onset_out.shape[1]
            T_tgt = onset_t.shape[1]
            if T_pred != T_tgt:
                onset_out = nn.functional.interpolate(
                    onset_out.transpose(1, 2), size=T_tgt, mode='linear', align_corners=False
                ).transpose(1, 2)
                frame_out = nn.functional.interpolate(
                    frame_out.transpose(1, 2), size=T_tgt, mode='linear', align_corners=False
                ).transpose(1, 2)
                pitch_out = nn.functional.interpolate(
                    pitch_out.transpose(1, 2), size=T_tgt, mode='linear', align_corners=False
                ).transpose(1, 2)

            losses = criterion(onset_out, frame_out, pitch_out,
                               onset_t, frame_t, pitch_t, lengths)

        total_loss += losses['total'].item()

        batch_metrics = compute_metrics(
            onset_out, frame_out, pitch_out,
            onset_t, frame_t, pitch_t, lengths,
            cfg.onset_threshold, cfg.frame_threshold
        )
        for k, v in batch_metrics.items():
            all_metrics[k] += v
        num_batches += 1

        # Per-dataset frame metrics
        if per_dataset:
            onset_probs = torch.sigmoid(onset_out.squeeze(-1))
            frame_probs = torch.sigmoid(frame_out.squeeze(-1))
            pitch_preds = pitch_out.argmax(dim=-1)
            B, T = onset_t.shape
            for b in range(B):
                src = sources[b]
                L = lengths[b].item()
                op = (onset_probs[b, :L] > cfg.onset_threshold).float()
                og = onset_t[b, :L]
                per_ds_metrics[src]['onset_tp'] += (op * og).sum().item()
                per_ds_metrics[src]['onset_fp'] += (op * (1 - og)).sum().item()
                per_ds_metrics[src]['onset_fn'] += ((1 - op) * og).sum().item()
                fp = (frame_probs[b, :L] > cfg.frame_threshold).float()
                fg = frame_t[b, :L]
                per_ds_metrics[src]['frame_tp'] += (fp * fg).sum().item()
                per_ds_metrics[src]['frame_fp'] += (fp * (1 - fg)).sum().item()
                per_ds_metrics[src]['frame_fn'] += ((1 - fp) * fg).sum().item()
                voiced = fg > 0.5
                if voiced.any():
                    per_ds_metrics[src]['pitch_correct'] += (pitch_preds[b, :L][voiced] == pitch_t[b, :L][voiced]).sum().item()
                    per_ds_metrics[src]['pitch_total'] += voiced.sum().item()

        # Note-level conversion
        if note_level:
            onset_probs_np = torch.sigmoid(onset_out.squeeze(-1)).cpu().numpy()
            frame_probs_np = torch.sigmoid(frame_out.squeeze(-1)).cpu().numpy()
            pitch_preds_np = pitch_out.argmax(dim=-1).cpu().numpy()
            pitch_conf_np = torch.softmax(pitch_out, dim=-1).max(dim=-1).values.cpu().numpy()

            # V9: continuous F0 via Viterbi or expected-value
            use_viterbi = not getattr(cfg, 'no_viterbi', False)
            use_ev = not getattr(cfg, 'no_expected_value', False)

            if use_viterbi or use_ev:
                frame_probs_t = torch.sigmoid(frame_out.squeeze(-1))  # [B, T]
                for b in range(pitch_out.shape[0]):
                    L = lengths[b].item()
                    logits_b = pitch_out[b, :L]  # [L, 89]
                    fprobs_b = frame_probs_t[b, :L]  # [L]

                    if use_viterbi:
                        midi_b, hz_b, voiced_b = viterbi_decode_pitch(
                            logits_b, fprobs_b, cfg.frame_threshold)
                    elif use_ev:
                        hz_b_t, midi_b_t, voiced_b_t = expected_value_f0(
                            logits_b, fprobs_b, cfg.frame_threshold)
                        midi_b = midi_b_t.cpu().numpy()
                        hz_b = hz_b_t.cpu().numpy()
                        voiced_b = voiced_b_t.cpu().numpy()

                    # Compute RPA/RCA against ground truth
                    ref_pitch_bins = pitch_t[b, :L].cpu().numpy()
                    ref_voiced = ref_pitch_bins > 0
                    ref_midi = np.where(ref_voiced, ref_pitch_bins.astype(float) + 20.0, 0.0)
                    ref_hz = np.where(ref_voiced, 440.0 * (2.0 ** ((ref_midi - 69.0) / 12.0)), 0.0)

                    pred_voiced = voiced_b if isinstance(voiced_b, np.ndarray) else voiced_b
                    rpa_val, rpa_correct, rpa_total = compute_rpa(
                        hz_b if isinstance(hz_b, np.ndarray) else hz_b,
                        ref_hz, pred_voiced, ref_voiced)
                    rca_val = compute_rca(
                        hz_b if isinstance(hz_b, np.ndarray) else hz_b,
                        ref_hz, pred_voiced, ref_voiced)
                    vm = voicing_metrics(pred_voiced, ref_voiced)

                    all_rpa_data.append({
                        'correct': rpa_correct, 'total': rpa_total,
                        'rca_val': rca_val, 'rca_correct': int(rca_val * rpa_total),
                        **vm
                    })

                    # Overwrite argmax bins with continuous MIDI for note extraction
                    if use_viterbi:
                        pitch_preds_np[b, :L] = midi_b

            # Median-filter pitch within voiced regions (fallback for non-Viterbi)
            if not use_viterbi:
                _k = 5
                _half = _k // 2
                for b in range(pitch_preds_np.shape[0]):
                    voiced_mask = frame_probs_np[b] > cfg.frame_threshold
                    seq = pitch_preds_np[b].astype(np.int32)
                    smoothed = seq.copy()
                    idxs = np.where(voiced_mask)[0]
                    for i in idxs:
                        window = seq[max(0, i - _half): i + _half + 1]
                        smoothed[i] = int(np.median(window))
                    pitch_preds_np[b] = smoothed

            B = onset_t.shape[0]
            for b in range(B):
                L = lengths[b].item()
                pred_notes = frames_to_notes(
                    onset_probs_np[b], frame_probs_np[b], pitch_preds_np[b],
                    L, fps, min_pitch, cfg.onset_threshold, cfg.frame_threshold,
                    continuous_pitch=use_viterbi
                )
                ref_notes = gt_frames_to_notes(
                    onset_t[b].cpu().numpy(), frame_t[b].cpu().numpy(),
                    pitch_t[b].cpu().numpy(), L, fps, min_pitch
                )
                all_note_pred.append(pred_notes)
                all_note_ref.append(ref_notes)
                all_note_conf.append(get_note_confidences(pred_notes, pitch_conf_np[b, :L], fps))

                if per_dataset:
                    src = sources[b]
                    per_ds_notes_pred[src].append(pred_notes)
                    per_ds_notes_ref[src].append(ref_notes)

    # Aggregate frame-level metrics
    metrics = aggregate_metrics(all_metrics)
    metrics['loss'] = total_loss / max(num_batches, 1)

    # Aggregate note-level metrics (macro-average: per-track then mean)
    if note_level and all_note_ref:
        onset_tol = cfg.onset_tolerance_ms / 1000.0
        note_m = aggregate_note_metrics(all_note_pred, all_note_ref,
                                        onset_tol=onset_tol,
                                        pitch_tol=cfg.pitch_tolerance_cents)
        metrics.update(note_m)

    # RPA/RCA metrics (v9)
    if all_rpa_data:
        rpa_correct = sum(d['correct'] for d in all_rpa_data)
        rpa_total = sum(d['total'] for d in all_rpa_data)
        metrics['rpa'] = rpa_correct / (rpa_total + 1e-8)
        rca_correct = sum(d['rca_correct'] for d in all_rpa_data)
        metrics['rca'] = rca_correct / (rpa_total + 1e-8)
        voicing = {}
        for k in ['voicing_tp', 'voicing_tn', 'voicing_fp', 'voicing_fn']:
            voicing[k] = sum(d.get(k, 0) for d in all_rpa_data)
        metrics['voicing'] = voicing

    # Per-dataset breakdown
    if per_dataset:
        ds_results = {}
        for src in sorted(per_ds_metrics.keys()):
            ds_frame = aggregate_metrics(per_ds_metrics[src])
            ds_results[src] = ds_frame

            if note_level and src in per_ds_notes_pred:
                onset_tol = cfg.onset_tolerance_ms / 1000.0
                ds_note = aggregate_note_metrics(
                    per_ds_notes_pred[src], per_ds_notes_ref[src],
                    onset_tol=onset_tol,
                    pitch_tol=cfg.pitch_tolerance_cents)
                ds_results[src].update(ds_note)

        metrics['per_dataset'] = ds_results

    # Return note predictions and confidences for AbS refinement
    if note_level:
        metrics['_note_pred'] = all_note_pred
        metrics['_note_ref'] = all_note_ref
        metrics['_note_conf'] = all_note_conf

    return metrics


# ─── Main ────────────────────────────────────────────

def main():
    cfg = get_config()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Device selection
    device = get_device()
    if cfg.fp16 and device.type != 'cuda':
        print(f"[WARNING] fp16 not supported on {device.type}, using float32")
        cfg.fp16 = False
    print(f"Using device: {device}")

    os.makedirs(cfg.output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as f:
        json.dump(vars(cfg), f, indent=2)
    print("Config:", json.dumps(vars(cfg), indent=2))

    # Build config dict for dataset (compatibility)
    ds_config = {
        'audio': {
            'sample_rate': cfg.sample_rate,
            'hop_length': cfg.hop_length,
            'segment_length': cfg.segment_length,
        },
        'model': {
            'pitch_decoder': {
                'min_pitch': 21,
                'max_pitch': 108,
            }
        },
        'paths': {'data_dir': cfg.data_dir},
    }

    # Datasets
    print("\nLoading datasets...")
    train_ds = VocalTranscriptionDataset(ds_config, 'train', cfg.data_dir,
                                          augment=cfg.augment, datasets=cfg.datasets)
    val_ds = VocalTranscriptionDataset(ds_config, 'val', cfg.data_dir,
                                        datasets=cfg.datasets)

    if len(train_ds) == 0:
        raise RuntimeError(f"FATAL: 0 training samples loaded from {cfg.data_dir}/splits/train.json")
    if len(val_ds) == 0:
        raise RuntimeError(f"FATAL: 0 validation samples loaded from {cfg.data_dir}/splits/val.json")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=(device.type == 'cuda'),
        collate_fn=collate_fn, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=(device.type == 'cuda'),
        collate_fn=collate_fn
    )

    # Model
    print(f"\nBuilding model with encoder: {cfg.encoder}")
    model = VocalTranscriptionModel(
        encoder_name=cfg.encoder,
        encoder_hidden=cfg.encoder_hidden,
        unet_channels=tuple(cfg.unet_channels),
        conformer_layers=cfg.conformer_layers,
        conformer_heads=cfg.conformer_heads,
        conformer_ff_dim=cfg.conformer_ff_dim,
        conformer_conv_kernel=cfg.conformer_conv_kernel,
        num_pitches=cfg.num_pitches,
        dropout=cfg.dropout,
    ).to(device)

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params/1e6:.1f}M total, {trainable/1e6:.1f}M trainable")

    # Optimizer with differential LR
    encoder_params = list(model.encoder.parameters())
    if hasattr(model, 'layer_weights'):
        encoder_params.append(model.layer_weights)
    encoder_ids = set(id(p) for p in encoder_params)
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]

    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': cfg.encoder_lr},
        {'params': head_params, 'lr': cfg.lr},
    ], weight_decay=cfg.weight_decay)

    # Scheduler: linear warmup + cosine decay
    total_steps = len(train_loader) * cfg.epochs
    warmup_steps = len(train_loader) * cfg.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss
    criterion = TranscriptionLoss(
        w_onset=cfg.w_onset, w_pitch=cfg.w_pitch, w_frame=cfg.w_frame,
        onset_alpha=cfg.focal_alpha, onset_gamma=cfg.focal_gamma,
        pitch_sigma=cfg.pitch_sigma,
    ).to(device)

    scaler = GradScaler(enabled=cfg.fp16)

    # Resume from checkpoint
    start_epoch = 0
    best_f1 = 0.0
    if cfg.checkpoint and os.path.exists(cfg.checkpoint):
        print(f"\nResuming from {cfg.checkpoint}")
        ckpt = torch.load(cfg.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        if not cfg.eval_only:
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            start_epoch = ckpt['epoch'] + 1
            best_f1 = ckpt.get('best_f1', 0.0)

    # Eval only mode
    if cfg.eval_only:
        test_ds = VocalTranscriptionDataset(ds_config, 'test', cfg.data_dir)
        test_loader = DataLoader(
            test_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=(device.type == 'cuda'), collate_fn=collate_fn
        )
        metrics = evaluate(model, test_loader, criterion, cfg, device,
                           note_level=True, per_dataset=cfg.per_dataset)

        print("\n=== Test Results (Frame-Level) ===")
        for k, v in metrics.items():
            if k.startswith('_') or k in ('per_dataset',) or not isinstance(v, (int, float)):
                continue
            print(f"  {k}: {v:.4f}")

        if 'note_f1' in metrics:
            print("\n=== Test Results (Note-Level, mir_eval) ===")
            print(f"  note_precision: {metrics['note_precision']:.4f}")
            print(f"  note_recall:    {metrics['note_recall']:.4f}")
            print(f"  note_f1:        {metrics['note_f1']:.4f}")

        if 'rpa' in metrics:
            print("\n=== Pitch Accuracy (V9, continuous F0) ===")
            print(f"  RPA (50c):      {metrics['rpa']:.4f}")
            print(f"  RCA (50c):      {metrics['rca']:.4f}")
            v = metrics.get('voicing', {})
            v_tp = v.get('voicing_tp', 0)
            v_tn = v.get('voicing_tn', 0)
            v_fp = v.get('voicing_fp', 0)
            v_fn = v.get('voicing_fn', 0)
            v_total = v_tp + v_tn + v_fp + v_fn
            vr_recall = v_tp / (v_tp + v_fn + 1e-8)
            vr_fa = v_fp / (v_fp + v_tn + 1e-8)
            print(f"  Voicing recall:  {vr_recall:.4f}")
            print(f"  Voicing FA:      {vr_fa:.4f}")
            print(f"  Voicing (TP/TN/FP/FN): {v_tp}/{v_tn}/{v_fp}/{v_fn}")

        if 'per_dataset' in metrics:
            print("\n=== Per-Dataset Breakdown ===")
            for src, dm in metrics['per_dataset'].items():
                parts = ', '.join(f"{k}={v:.4f}" for k, v in dm.items())
                print(f"  [{src}] {parts}")

        # Save test results
        results_path = os.path.join(cfg.output_dir, 'test_results.json')
        with open(results_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nResults saved to {results_path}")

        # Analysis-by-Synthesis refinement
        all_note_pred = metrics.get('_note_pred', [])
        all_note_ref = metrics.get('_note_ref', [])
        all_note_conf = metrics.get('_note_conf', [])
        if cfg.refine and all_note_pred:
            print("\n=== Analysis-by-Synthesis Refinement ===")
            try:
                from refine import refine_transcription
                import librosa

                abs_ckpt_path = os.path.join(cfg.output_dir, 'abs_checkpoint.json')
                refined_pred = []
                resume_from = 0

                # Resume from checkpoint if it exists
                if os.path.exists(abs_ckpt_path):
                    with open(abs_ckpt_path) as f:
                        ckpt = json.load(f)
                    refined_pred = ckpt['refined_pred']
                    resume_from = ckpt['n_done']
                    print(f"  Resuming AbS from track {resume_from}/{len(all_note_pred)}")

                n_tracks = min(len(all_note_pred), len(test_ds))

                for i in range(n_tracks):
                    if i < resume_from:
                        continue

                    pred = all_note_pred[i]
                    if not pred:
                        refined_pred.append(pred)
                    else:
                        entry = test_ds.manifest[i]
                        audio_np, _ = librosa.load(entry['_audio_path'],
                                                   sr=cfg.sample_rate, mono=True)

                        note_confs = all_note_conf[i] if i < len(all_note_conf) else None
                        result = refine_transcription(
                            pred, audio_np, sr=cfg.sample_rate,
                            bpm=cfg.refine_bpm,
                            max_iterations=cfg.refine_iter,
                            note_confidences=note_confs,
                            scoring=getattr(cfg, 'refine_scoring', 'harmonics'),
                            verbose=(i < 3),
                        )
                        refined_pred.append(result['notes'])

                        if i < 3:
                            print(f"  Track {i}: {len(pred)} -> {len(result['notes'])} notes, "
                                  f"{result['num_iterations']} iterations")

                    # Save checkpoint after every track
                    with open(abs_ckpt_path, 'w') as f:
                        json.dump({'refined_pred': refined_pred, 'n_done': i + 1}, f)

                onset_tol = cfg.onset_tolerance_ms / 1000.0
                refined_m = aggregate_note_metrics(
                    refined_pred, all_note_ref,
                    onset_tol=onset_tol, pitch_tol=cfg.pitch_tolerance_cents)

                print(f"\n=== Refined Note Metrics (AbS) ===")
                print(f"  note_precision: {refined_m['note_precision']:.4f} "
                      f"(was {metrics.get('note_precision', 0):.4f})")
                print(f"  note_recall:    {refined_m['note_recall']:.4f} "
                      f"(was {metrics.get('note_recall', 0):.4f})")
                print(f"  note_f1:        {refined_m['note_f1']:.4f} "
                      f"(was {metrics.get('note_f1', 0):.4f})")

                delta = refined_m['note_f1'] - metrics.get('note_f1', 0)
                print(f"  delta note_f1:  {delta:+.4f}")

                # Clean up checkpoint on success
                if os.path.exists(abs_ckpt_path):
                    os.remove(abs_ckpt_path)

            except Exception as e:
                import traceback
                print(f"  AbS refinement failed: {e}")
                traceback.print_exc()

        return

    # Training loop
    patience_counter = 0
    print(f"\nStarting training for {cfg.epochs} epochs...")
    print(f"  Effective batch size: {cfg.batch_size * cfg.accumulate_grad}")
    print(f"  Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{cfg.epochs}")
        print(f"{'='*60}")

        # Train
        train_loss = train_one_epoch(model, train_loader, criterion,
                                      optimizer, scaler, scheduler, cfg, epoch, device)

        # Validate (note-level every epoch for model selection by note F1)
        is_last = (epoch + 1 == cfg.epochs) or (patience_counter >= cfg.patience - 1)
        val_metrics = evaluate(model, val_loader, criterion, cfg, device,
                               note_level=True,
                               per_dataset=(is_last and cfg.per_dataset))
        elapsed = time.time() - t0

        print(f"\n  Train loss: {train_loss:.4f}")
        print(f"  Val loss:   {val_metrics['loss']:.4f}")
        print(f"  Onset F1:   {val_metrics['onset_f1']:.4f} "
              f"(P={val_metrics['onset_precision']:.4f} R={val_metrics['onset_recall']:.4f})")
        print(f"  Frame F1:   {val_metrics['frame_f1']:.4f}")
        print(f"  Pitch Acc:  {val_metrics['pitch_accuracy']:.4f}")
        if 'note_f1' in val_metrics:
            print(f"  Note F1:    {val_metrics['note_f1']:.4f} "
                  f"(P={val_metrics['note_precision']:.4f} R={val_metrics['note_recall']:.4f})")
        if 'rpa' in val_metrics:
            print(f"  RPA (50c):  {val_metrics['rpa']:.4f}  "
                  f"RCA: {val_metrics['rca']:.4f}")
        print(f"  Time:       {elapsed:.1f}s")
        print(f"  LR:         encoder={optimizer.param_groups[0]['lr']:.2e} "
              f"heads={optimizer.param_groups[1]['lr']:.2e}")

        if 'per_dataset' in val_metrics:
            print("  Per-dataset:")
            for src, dm in val_metrics['per_dataset'].items():
                onset = dm.get('onset_f1', 0)
                note = dm.get('note_f1', 0)
                print(f"    [{src}] onset_f1={onset:.4f} note_f1={note:.4f}")

        # Save checkpoint
        ckpt = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'val_metrics': {k: v for k, v in val_metrics.items() if k != 'per_dataset'},
            'best_f1': best_f1,
            'config': vars(cfg),
        }
        torch.save(ckpt, os.path.join(cfg.output_dir, 'last.pt'))

        # Best model (select by note F1)
        current_f1 = val_metrics.get('note_f1', val_metrics['onset_f1'])
        if current_f1 > best_f1:
            best_f1 = current_f1
            ckpt['best_f1'] = best_f1
            torch.save(ckpt, os.path.join(cfg.output_dir, 'best.pt'))
            print(f"  * New best note F1: {best_f1:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{cfg.patience})")

        # Log to file
        log_path = os.path.join(cfg.output_dir, 'training_log.jsonl')
        with open(log_path, 'a') as f:
            log_entry = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                **{f'val_{k}': v for k, v in val_metrics.items() if k != 'per_dataset'},
                'best_f1': best_f1,
                'elapsed': elapsed,
            }
            f.write(json.dumps(log_entry) + '\n')

        # Early stopping
        if patience_counter >= cfg.patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print(f"\n{'='*60}")
    print(f"Training complete! Best note F1: {best_f1:.4f}")
    print(f"Best model: {os.path.join(cfg.output_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
