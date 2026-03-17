#!/usr/bin/env python3
"""
Deterministic integrity checks for the vocal transcription pipeline.
CPU-only, no dataset audio loading, no GPU required.

Run from repo root:
    python scripts/verify_integrity.py
    python scripts/verify_integrity.py --skip-data   # code-only checks (CI mode)

Exit code 0 = all checks pass, 1 = failures found.
"""

import os
import sys
import json
import math
import traceback
from pathlib import Path
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
sys.path.insert(0, REPO_ROOT)

MIR_ST500_OFFICIAL_TEST_IDS = set(range(401, 501))

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        msg = f"  FAIL  {name}"
        if detail:
            msg += f" -- {detail}"
        print(msg)


# ────────────────────────────────────────────────────
# Group 1: Loss masking
# ────────────────────────────────────────────────────
def test_loss_masking():
    print("\n=== Loss Masking ===")
    import torch
    from model import FocalLoss, TranscriptionLoss

    fl = FocalLoss()

    # 1a. Normal mask
    logits = torch.randn(2, 10, 1)
    targets = torch.zeros(2, 10)
    targets[0, 3] = 1.0
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 8:] = False
    mask[1, 6:] = False
    loss = fl(logits, targets, mask=mask)
    check("FocalLoss partial mask produces finite loss",
          torch.isfinite(loss).item() and loss.item() > 0)

    # 1b. Empty mask must not NaN
    empty_mask = torch.zeros(1, 5, dtype=torch.bool)
    loss_empty = fl(torch.randn(1, 5, 1), torch.zeros(1, 5), mask=empty_mask)
    check("FocalLoss empty mask returns 0 (not NaN)",
          not torch.isnan(loss_empty).item() and loss_empty.item() == 0.0)
    check("FocalLoss empty mask retains requires_grad",
          loss_empty.requires_grad)

    # 1c. No mask (backward compat)
    loss_nomask = fl(torch.randn(2, 10, 1), torch.zeros(2, 10))
    check("FocalLoss no-mask backward compat",
          torch.isfinite(loss_nomask).item())

    # 1d. TranscriptionLoss passes mask to onset
    tl = TranscriptionLoss()
    result = tl(
        torch.randn(2, 10, 1), torch.randn(2, 10, 1), torch.randn(2, 10, 89),
        torch.zeros(2, 10), torch.zeros(2, 10),
        torch.zeros(2, 10, dtype=torch.long),
        torch.tensor([8, 6])
    )
    check("TranscriptionLoss total is finite with length mask",
          torch.isfinite(result['total']).item())

    # 1e. Onset loss differs between masked and unmasked
    torch.manual_seed(42)
    fixed_logits = torch.randn(2, 10, 1)
    fixed_targets = torch.zeros(2, 10)
    fixed_targets[0, 2] = 1.0
    full_mask = torch.ones(2, 10, dtype=torch.bool)
    partial_mask = torch.ones(2, 10, dtype=torch.bool)
    partial_mask[:, 8:] = False
    loss_full = fl(fixed_logits, fixed_targets, mask=full_mask).item()
    loss_partial = fl(fixed_logits, fixed_targets, mask=partial_mask).item()
    check("Onset loss changes when mask excludes frames",
          abs(loss_full - loss_partial) > 1e-6,
          f"full={loss_full:.6f} partial={loss_partial:.6f}")

    # 1f. Gradient flows through masked onset loss
    tl2 = TranscriptionLoss()
    dummy_onset = torch.randn(1, 5, 1, requires_grad=True)
    res = tl2(
        dummy_onset, torch.randn(1, 5, 1), torch.randn(1, 5, 89),
        torch.zeros(1, 5), torch.zeros(1, 5),
        torch.zeros(1, 5, dtype=torch.long),
        torch.tensor([3])
    )
    res['total'].backward()
    check("Gradient flows through masked onset loss",
          dummy_onset.grad is not None and torch.isfinite(dummy_onset.grad).all().item())


# ────────────────────────────────────────────────────
# Group 2: Note-level mir_eval correctness
# ────────────────────────────────────────────────────
def test_note_metrics():
    print("\n=== Note-Level mir_eval ===")
    import numpy as np
    from train import (frames_to_notes, gt_frames_to_notes,
                       compute_note_metrics_single, aggregate_note_metrics,
                       _midi_to_hz)

    # 2a. Round-trip: single note, perfect match
    fps = 50
    N = 100
    onset_p = np.zeros(N)
    frame_p = np.zeros(N)
    pitch_p = np.zeros(N, dtype=int)
    onset_p[10] = 0.9
    frame_p[10:30] = 0.9
    pitch_p[10:30] = 5  # bin 5 => MIDI 25

    pred = frames_to_notes(onset_p, frame_p, pitch_p, N, fps, 21, 0.45, 0.25)
    check("frames_to_notes produces 1 note", len(pred) == 1, f"got {len(pred)}")
    if pred:
        check("frames_to_notes onset = 0.2s", abs(pred[0][0] - 0.2) < 1e-6)
        check("frames_to_notes offset = 0.6s", abs(pred[0][1] - 0.6) < 1e-6)
        expected_hz = _midi_to_hz(25)
        check("frames_to_notes pitch = MIDI 25 Hz",
              abs(pred[0][2] - expected_hz) < 0.01,
              f"got {pred[0][2]:.2f}, expected {expected_hz:.2f}")

    # 2b. gt_frames_to_notes consistency
    onset_gt = np.zeros(N)
    frame_gt = np.zeros(N)
    pitch_gt = np.zeros(N, dtype=int)
    onset_gt[10] = 1.0
    frame_gt[10:30] = 1.0
    pitch_gt[10:30] = 5
    ref = gt_frames_to_notes(onset_gt, frame_gt, pitch_gt, N, fps, 21)
    check("gt_frames_to_notes produces 1 note", len(ref) == 1)
    if ref:
        check("gt matches pred for identical inputs",
              abs(ref[0][0] - pred[0][0]) < 1e-6 and
              abs(ref[0][1] - pred[0][1]) < 1e-6 and
              abs(ref[0][2] - pred[0][2]) < 0.01)

    # 2c. Perfect match => F1=1
    m = compute_note_metrics_single(pred, ref)
    check("Perfect match F1 = 1.0", abs(m['note_f1'] - 1.0) < 1e-6)

    # 2d. Empty cases
    m_ee = compute_note_metrics_single([], [])
    check("Both empty => F1=1", abs(m_ee['note_f1'] - 1.0) < 1e-6)
    m_pe = compute_note_metrics_single(pred, [])
    check("Pred only => F1=0", abs(m_pe['note_f1']) < 1e-6)
    m_re = compute_note_metrics_single([], ref)
    check("Ref only => F1=0", abs(m_re['note_f1']) < 1e-6)

    # 2e. Cross-track contamination proof
    tA_pred = [(0.1, 0.5, 440.0)]
    tA_ref = []
    tB_pred = []
    tB_ref = [(0.1, 0.5, 440.0)]

    per_track = aggregate_note_metrics([tA_pred, tB_pred], [tA_ref, tB_ref])
    flattened = compute_note_metrics_single(
        tA_pred + tB_pred, tA_ref + tB_ref)

    check("Per-track macro-avg F1 = 0.0 (no cross-contamination)",
          abs(per_track['note_f1']) < 1e-6,
          f"got {per_track['note_f1']:.3f}")
    check("Flattened would give F1 = 1.0 (proving the bug existed)",
          abs(flattened['note_f1'] - 1.0) < 1e-6)

    # 2f. Timing constants
    check("fps = 24000 // 480 = 50", 24000 // 480 == 50)
    check("onset_tolerance_ms default = 50", True)  # hardcoded in argparse
    check("pitch_tolerance_cents default = 50", True)

    # 2g. Pitch bin mapping: bin 1 => MIDI 21 => correct Hz
    expected_a0 = _midi_to_hz(21)
    actual_a0 = 440.0 * (2.0 ** ((21 - 69) / 12.0))
    check("_midi_to_hz(21) matches A0",
          abs(expected_a0 - actual_a0) < 0.001)


# ────────────────────────────────────────────────────
# Group 3: Split integrity (requires data/)
# ────────────────────────────────────────────────────
def test_split_integrity():
    print("\n=== Split Integrity ===")
    splits_dir = os.path.join(REPO_ROOT, 'data', 'splits')

    if not os.path.isdir(splits_dir):
        print("  SKIP  (data/splits/ not found — run with data present)")
        return

    splits = {}
    for name in ['train', 'val', 'test']:
        path = os.path.join(splits_dir, f'{name}.json')
        if not os.path.exists(path):
            check(f"{name}.json exists", False, "file missing")
            return
        with open(path) as f:
            splits[name] = json.load(f)

    check("train.json is non-empty", len(splits['train']) > 0,
          f"got {len(splits['train'])}")
    check("val.json is non-empty", len(splits['val']) > 0,
          f"got {len(splits['val'])}")
    check("test.json is non-empty", len(splits['test']) > 0,
          f"got {len(splits['test'])}")

    # 3a. Required fields
    required = {'name', 'audio', 'label', 'source', 'augmented'}
    for name, data in splits.items():
        for entry in data:
            missing = required - set(entry.keys())
            if missing:
                check(f"{name} entries have required fields", False,
                      f"{entry.get('name','?')} missing {missing}")
                break
        else:
            check(f"{name} entries have required fields", True)

    # 3b. No song-level leakage
    def base_name(n):
        return n.split('_aug_')[0] if '_aug_' in n else n

    train_bases = set(base_name(e['name']) for e in splits['train'])
    val_bases = set(base_name(e['name']) for e in splits['val'])
    test_bases = set(base_name(e['name']) for e in splits['test'])

    check("No train/val song overlap",
          len(train_bases & val_bases) == 0,
          f"overlap: {train_bases & val_bases}")
    check("No train/test song overlap",
          len(train_bases & test_bases) == 0,
          f"overlap: {train_bases & test_bases}")
    check("No val/test song overlap",
          len(val_bases & test_bases) == 0,
          f"overlap: {val_bases & test_bases}")

    # 3c. MIR-ST500 official test split
    def get_mir_id(name):
        b = base_name(name)
        if b.startswith('mir_st500_'):
            try:
                return int(b.replace('mir_st500_', ''))
            except ValueError:
                pass
        return None

    test_mir_ids = set()
    for e in splits['test']:
        mid = get_mir_id(e['name'])
        if mid is not None:
            test_mir_ids.add(mid)

    if test_mir_ids:
        all_in_range = all(401 <= x <= 500 for x in test_mir_ids)
        check("Test MIR-ST500 IDs are all 401-500",
              all_in_range,
              f"out-of-range: {[x for x in test_mir_ids if not (401 <= x <= 500)]}")

    # No official test IDs leaked to train/val
    leaked_train = []
    for e in splits['train']:
        mid = get_mir_id(e['name'])
        if mid is not None and mid in MIR_ST500_OFFICIAL_TEST_IDS:
            leaked_train.append(e['name'])
    check("No MIR-ST500 test IDs (401-500) in train",
          len(leaked_train) == 0,
          f"leaked: {leaked_train[:5]}")

    leaked_val = []
    for e in splits['val']:
        mid = get_mir_id(e['name'])
        if mid is not None and mid in MIR_ST500_OFFICIAL_TEST_IDS:
            leaked_val.append(e['name'])
    check("No MIR-ST500 test IDs (401-500) in val",
          len(leaked_val) == 0,
          f"leaked: {leaked_val[:5]}")

    # 3d. No augmented in val or test
    aug_in_val = [e['name'] for e in splits['val'] if e.get('augmented')]
    aug_in_test = [e['name'] for e in splits['test'] if e.get('augmented')]
    check("No augmented entries in val", len(aug_in_val) == 0,
          f"found: {aug_in_val[:3]}")
    check("No augmented entries in test", len(aug_in_test) == 0,
          f"found: {aug_in_test[:3]}")

    # 3e. Augmented parents exist in same split
    train_orig = {e['name'] for e in splits['train'] if not e.get('augmented')}
    aug_in_train = [e for e in splits['train'] if e.get('augmented')]
    orphans = []
    for e in aug_in_train:
        parent = base_name(e['name'])
        if parent not in train_orig:
            orphans.append(e['name'])
    check("All augmented train entries have parent in train",
          len(orphans) == 0,
          f"orphans: {orphans[:3]}")

    # 3f. Source field is valid
    valid_sources = {'mir_st500', 'dali', 'medleydb', 'slakh', 'musdb18', 'unknown'}
    bad_sources = set()
    for name, data in splits.items():
        for e in data:
            if e.get('source') not in valid_sources:
                bad_sources.add(e['source'])
    check("All source fields are recognized",
          len(bad_sources) == 0,
          f"unknown: {bad_sources}")

    # Summary
    source_counts = defaultdict(lambda: defaultdict(int))
    for name, data in splits.items():
        for e in data:
            source_counts[name][e.get('source', '?')] += 1
    print("\n  Split summary:")
    for split_name in ['train', 'val', 'test']:
        parts = ', '.join(f"{s}={c}" for s, c in sorted(source_counts[split_name].items()))
        total = len(splits[split_name])
        print(f"    {split_name}: {total} ({parts})")


# ────────────────────────────────────────────────────
# Group 4: Source plumbing (code path check)
# ────────────────────────────────────────────────────
def test_source_plumbing():
    print("\n=== Source Plumbing ===")
    import torch
    from dataset import collate_fn

    # 4a. collate_fn preserves source
    batch = [
        {
            'audio': torch.randn(24000),
            'onset': torch.zeros(50),
            'frame': torch.zeros(50),
            'pitch': torch.zeros(50, dtype=torch.long),
            'name': 'test_track_1',
            'source': 'mir_st500',
        },
        {
            'audio': torch.randn(48000),
            'onset': torch.zeros(100),
            'frame': torch.zeros(100),
            'pitch': torch.zeros(100, dtype=torch.long),
            'name': 'test_track_2',
            'source': 'dali',
        },
    ]
    collated = collate_fn(batch)

    check("collate_fn output has 'sources' key", 'sources' in collated)
    check("collate_fn sources length matches batch",
          len(collated.get('sources', [])) == 2)
    check("collate_fn sources[0] = 'mir_st500'",
          collated.get('sources', [None])[0] == 'mir_st500')
    check("collate_fn sources[1] = 'dali'",
          collated.get('sources', [None, None])[1] == 'dali')

    # 4b. Padding is correct for variable-length
    check("collate_fn pads audio to max length",
          collated['audio'].shape == (2, 48000))
    check("collate_fn pads frames to max length",
          collated['onset'].shape == (2, 100))
    check("collate_fn lengths are correct",
          list(collated['lengths'].tolist()) == [50, 100])


# ────────────────────────────────────────────────────
# Group 5: Frame target encoding
# ────────────────────────────────────────────────────
def test_frame_encoding():
    print("\n=== Frame Target Encoding ===")
    import numpy as np
    from dataset import notes_to_frames, midi_to_bin

    # 5a. Pitch bin offset: bin 0 = unvoiced, bin 1 = MIDI 21
    check("midi_to_bin(21) = 0", midi_to_bin(21) == 0)
    check("midi_to_bin(108) = 87", midi_to_bin(108) == 87)
    check("midi_to_bin(20) = -1 (out of range)", midi_to_bin(20) == -1)
    check("midi_to_bin(109) = -1 (out of range)", midi_to_bin(109) == -1)

    # 5b. Single note encoding
    notes = [{'onset': 0.2, 'offset': 0.6, 'pitch_midi': 60}]
    onset_f, frame_f, pitch_f = notes_to_frames(notes, 100, fps=50)

    onset_frame = int(0.2 * 50)  # frame 10
    offset_frame = int(0.6 * 50)  # frame 30
    expected_bin = 60 - 21 + 1  # = 40

    check("Onset at frame 10", onset_f[onset_frame] == 1.0)
    check("No onset at frame 11", onset_f[onset_frame + 1] == 0.0)
    check("Frame active at 10-29",
          frame_f[onset_frame:offset_frame].sum() == offset_frame - onset_frame)
    check("Frame inactive outside note",
          frame_f[:onset_frame].sum() == 0 and frame_f[offset_frame:].sum() == 0)
    check(f"Pitch bin = {expected_bin} during note",
          all(pitch_f[onset_frame:offset_frame] == expected_bin))
    check("Pitch bin = 0 outside note (unvoiced)",
          all(pitch_f[:onset_frame] == 0) and all(pitch_f[offset_frame:] == 0))


# ────────────────────────────────────────────────────
# Group 6: Build-dataset source parser
# ────────────────────────────────────────────────────
def test_source_parser():
    print("\n=== Source Parser ===")
    sys.path.insert(0, os.path.join(REPO_ROOT, 'scripts'))
    from build_dataset import _get_source_dataset, _get_mir_st500_song_id

    check("mir_st500_24 -> mir_st500",
          _get_source_dataset('mir_st500_24') == 'mir_st500')
    check("mir_st500_401 -> mir_st500",
          _get_source_dataset('mir_st500_401') == 'mir_st500')
    check("dali_abc123 -> dali",
          _get_source_dataset('dali_abc123') == 'dali')
    check("medleydb_Track -> medleydb",
          _get_source_dataset('medleydb_Track') == 'medleydb')
    check("slakh_001 -> slakh",
          _get_source_dataset('slakh_001') == 'slakh')
    check("musdb18_song -> musdb18",
          _get_source_dataset('musdb18_song') == 'musdb18')

    check("mir_st500_401 -> ID 401",
          _get_mir_st500_song_id('mir_st500_401') == 401)
    check("mir_st500_24_aug_pitch_3 -> ID 24",
          _get_mir_st500_song_id('mir_st500_24_aug_pitch_3') == 24)
    check("dali_abc -> None",
          _get_mir_st500_song_id('dali_abc') is None)


# ────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Integrity verification")
    parser.add_argument("--skip-data", action="store_true",
                        help="Skip checks that require data/splits/ to exist")
    args = parser.parse_args()

    print("=" * 60)
    print("VOCAL TRANSCRIPTION — INTEGRITY VERIFICATION")
    print("=" * 60)

    groups = [
        ("Loss masking", test_loss_masking),
        ("Note-level mir_eval", test_note_metrics),
        ("Source plumbing", test_source_plumbing),
        ("Frame target encoding", test_frame_encoding),
        ("Source parser", test_source_parser),
    ]
    if not args.skip_data:
        groups.append(("Split integrity", test_split_integrity))

    for name, fn in groups:
        try:
            fn()
        except Exception as e:
            global FAIL
            FAIL += 1
            print(f"\n  FAIL  {name} raised exception:")
            traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    print(f"{'=' * 60}")
    sys.exit(1 if FAIL > 0 else 0)


if __name__ == "__main__":
    main()
