"""
Build dataset orchestrator.
Runs the full pipeline: convert -> copy oneshots -> augment -> split -> package.
"""

import os
import sys
import csv
import glob
import json
import yaml
import shutil
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_annotations import load_config, convert_all, fetch_dali_audio, download_dali_tismir_audio
from augment_audio import augment_all


# MIR-ST500 official test set: songs 401-500 (per README in MIR-ST500_20210206)
MIR_ST500_OFFICIAL_TEST_IDS = set(range(401, 501))


def _get_source_dataset(name):
    """
    Extract full source dataset name from filename.
    e.g. 'mir_st500_24' -> 'mir_st500', 'dali_abc123' -> 'dali',
         'medleydb_Track' -> 'medleydb', 'slakh_001' -> 'slakh'
    """
    known_prefixes = ['mir_st500', 'medleydb', 'dali', 'slakh', 'musdb18']
    for prefix in known_prefixes:
        if name.startswith(prefix + '_'):
            return prefix
    # Fallback: first token
    return name.split('_')[0] if '_' in name else 'unknown'


def _get_mir_st500_song_id(name):
    """Extract numeric song ID from mir_st500_NNN filename."""
    base = name.split('_aug_')[0] if '_aug_' in name else name
    if base.startswith('mir_st500_'):
        try:
            return int(base.replace('mir_st500_', ''))
        except ValueError:
            pass
    return None


def copy_oneshots(config: dict):
    """Copy vocal one-shots from sample packs to project (COPY, don't move)."""
    root = config['paths']['project_root']
    dest = os.path.join(root, config['paths']['oneshots'])
    os.makedirs(dest, exist_ok=True)

    sources = config['paths'].get('oneshot_sources', [])
    total_copied = 0

    for src_dir in sources:
        if not os.path.isdir(src_dir):
            print(f"  Oneshot source not found: {src_dir}")
            continue

        # Copy all audio files
        for ext in ['*.wav', '*.mp3', '*.aif', '*.aiff', '*.flac']:
            for f in glob.glob(os.path.join(src_dir, '**', ext), recursive=True):
                dst = os.path.join(dest, os.path.basename(f))
                if not os.path.exists(dst):
                    try:
                        shutil.copy2(f, dst)
                        total_copied += 1
                    except Exception as e:
                        pass

    print(f"\n[One-shots] Copied {total_copied} files to {dest}")
    existing = len(glob.glob(os.path.join(dest, '*')))
    print(f"[One-shots] Total files in oneshots dir: {existing}")
    return total_copied


def create_split(config: dict):
    """
    Split dataset into train/val/test.

    MIR-ST500 official test set (songs 401-500) is reserved for test only.
    Remaining songs are split into train/val per configured ratios.
    Other datasets (DALI, MedleyDB, etc.) use random stratified split.
    Augmented copies follow their parent track's split.
    """
    root = config['paths']['project_root']

    # ── Gather all matched pairs from processed and augmented ──
    pairs = []

    proc_audio = os.path.join(root, config['paths']['processed_audio'])
    proc_labels = os.path.join(root, config['paths']['processed_labels'])

    audio_map = {Path(f).stem: f for f in glob.glob(os.path.join(proc_audio, '*.wav'))}
    label_map = {Path(f).stem: f for f in glob.glob(os.path.join(proc_labels, '*.csv'))}

    print(f"\n[Split] Found {len(audio_map)} audio files, {len(label_map)} label files in processed/")

    for name in sorted(set(audio_map.keys()) & set(label_map.keys())):
        source = _get_source_dataset(name)
        pairs.append({
            'name': name,
            'audio': audio_map[name],
            'label': label_map[name],
            'source': source,
            'augmented': False
        })

    # Augmented
    aug_audio = os.path.join(root, config['paths']['augmented'], 'audio')
    aug_labels = os.path.join(root, config['paths']['augmented'], 'labels')

    if os.path.isdir(aug_audio):
        aug_audio_map = {Path(f).stem: f for f in glob.glob(os.path.join(aug_audio, '*.wav'))}
        aug_label_map = {Path(f).stem: f for f in glob.glob(os.path.join(aug_labels, '*.csv'))}

        for name in sorted(set(aug_audio_map.keys()) & set(aug_label_map.keys())):
            source = _get_source_dataset(name)
            pairs.append({
                'name': name,
                'audio': aug_audio_map[name],
                'label': aug_label_map[name],
                'source': source,
                'augmented': True
            })
        print(f"[Split] Found {len(aug_audio_map)} augmented audio files")

    originals = [p for p in pairs if not p['augmented']]
    augmented = [p for p in pairs if p['augmented']]

    print(f"[Split] Total matched pairs: {len(pairs)} ({len(originals)} original, {len(augmented)} augmented)")

    if len(originals) == 0:
        raise RuntimeError(
            f"FATAL: 0 matched audio+label pairs found!\n"
            f"  Checked audio dir: {proc_audio}\n"
            f"  Checked labels dir: {proc_labels}\n"
            f"  Audio files: {len(audio_map)}, Label files: {len(label_map)}\n"
            f"  Fix: ensure tar extraction places files in data/processed/audio/ and data/processed/labels/"
        )

    # ── Split originals ──
    # Separate MIR-ST500 official test set
    mir_official_test = []
    mir_remaining = []
    other_by_source = defaultdict(list)

    for p in originals:
        if p['source'] == 'mir_st500':
            song_id = _get_mir_st500_song_id(p['name'])
            if song_id is not None and song_id in MIR_ST500_OFFICIAL_TEST_IDS:
                mir_official_test.append(p)
            else:
                mir_remaining.append(p)
        else:
            other_by_source[p['source']].append(p)

    if mir_official_test:
        print(f"[Split] MIR-ST500 official test set: {len(mir_official_test)} songs (IDs 401-500) reserved for test")
    if mir_remaining:
        print(f"[Split] MIR-ST500 train+val pool: {len(mir_remaining)} songs (IDs 1-400)")

    train_ratio = config['split']['train_ratio']
    val_ratio = config['split']['val_ratio']
    # Compute val fraction of (train+val) since test is pre-assigned
    val_frac_of_trainval = val_ratio / (train_ratio + val_ratio)

    train, val, test = [], [], []

    # MIR-ST500: official test reserved, rest split into train/val
    test.extend(mir_official_test)

    if mir_remaining:
        random.seed(42)
        random.shuffle(mir_remaining)
        n_val = max(1, int(len(mir_remaining) * val_frac_of_trainval))
        val.extend(mir_remaining[:n_val])
        train.extend(mir_remaining[n_val:])

    # Other datasets: stratified random split
    for source, items in sorted(other_by_source.items()):
        random.seed(42)
        random.shuffle(items)

        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    # ── Assign augmented tracks to same split as their base ──
    train_names = {p['name'] for p in train}
    val_names = {p['name'] for p in val}
    aug_assigned = 0
    for p in augmented:
        base = p['name'].split('_aug_')[0] if '_aug_' in p['name'] else p['name']
        if base in train_names:
            train.append(p)
            aug_assigned += 1
        # Never add augmented to val/test

    # ── Summary by source ──
    print(f"\n[Split] Final split counts:")
    print(f"  Train: {len(train)} (incl. {aug_assigned} augmented)")
    print(f"  Val:   {len(val)}")
    print(f"  Test:  {len(test)}")

    for split_name, split_data in [('train', train), ('val', val), ('test', test)]:
        source_counts = defaultdict(int)
        for p in split_data:
            source_counts[p['source']] += 1
        parts = ', '.join(f"{s}={c}" for s, c in sorted(source_counts.items()))
        print(f"  {split_name} by source: {parts}")

    # ── Fail-safe checks ──
    if len(train) == 0:
        raise RuntimeError("FATAL: 0 training samples after split! Check dataset paths and extraction.")
    if len(val) == 0:
        raise RuntimeError("FATAL: 0 validation samples after split!")
    if len(test) == 0:
        print("WARNING: 0 test samples. Evaluation will only use validation set.")

    # ── Save split manifests ──
    manifest_dir = os.path.join(root, 'data', 'splits')
    os.makedirs(manifest_dir, exist_ok=True)

    for split_name, split_data in [('train', train), ('val', val), ('test', test)]:
        manifest_path = os.path.join(manifest_dir, f'{split_name}.json')
        manifest = []
        for p in split_data:
            manifest.append({
                'name': p['name'],
                'audio': os.path.relpath(p['audio'], root),
                'label': os.path.relpath(p['label'], root),
                'source': p['source'],
                'augmented': p['augmented']
            })

        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f"  Saved {split_name} manifest: {manifest_path} ({len(manifest)} entries)")

    return len(train), len(val), len(test)


def validate_dataset(config: dict):
    """Run integrity checks on the processed dataset."""
    root = config['paths']['project_root']

    print("\n" + "=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    issues = []

    # Check label files
    label_dir = os.path.join(root, config['paths']['processed_labels'])
    label_files = glob.glob(os.path.join(label_dir, '*.csv'))
    print(f"\nLabel files: {len(label_files)}")

    for lf in label_files:
        with open(lf, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

            if len(rows) == 0:
                issues.append(f"Empty labels: {os.path.basename(lf)}")
                continue

            for row in rows:
                onset = float(row['onset_sec'])
                offset = float(row['offset_sec'])
                midi = int(row['pitch_midi'])

                if onset >= offset:
                    issues.append(f"onset >= offset in {os.path.basename(lf)}: {onset} >= {offset}")
                if midi < 21 or midi > 108:
                    issues.append(f"Invalid MIDI {midi} in {os.path.basename(lf)}")
                if onset < 0:
                    issues.append(f"Negative onset in {os.path.basename(lf)}")

    # Check audio files
    audio_dir = os.path.join(root, config['paths']['processed_audio'])
    audio_files = glob.glob(os.path.join(audio_dir, '*.wav'))
    print(f"Audio files: {len(audio_files)}")

    # Check matched pairs
    label_stems = {Path(f).stem for f in label_files}
    audio_stems = {Path(f).stem for f in audio_files}
    matched = label_stems & audio_stems
    labels_only = label_stems - audio_stems
    audio_only = audio_stems - label_stems

    print(f"Matched pairs: {len(matched)}")
    if labels_only:
        print(f"Labels without audio: {len(labels_only)}")
    if audio_only:
        print(f"Audio without labels: {len(audio_only)}")

    # Source breakdown
    source_counts = defaultdict(int)
    for name in matched:
        source_counts[_get_source_dataset(name)] += 1
    print(f"By source: {dict(sorted(source_counts.items()))}")

    # Check splits
    splits_dir = os.path.join(root, 'data', 'splits')
    if os.path.isdir(splits_dir):
        for split_file in sorted(glob.glob(os.path.join(splits_dir, '*.json'))):
            with open(split_file) as f:
                data = json.load(f)
            print(f"Split {os.path.basename(split_file)}: {len(data)} entries")

    if issues:
        print(f"\n{len(issues)} issues found:")
        for issue in issues[:20]:
            print(f"  - {issue}")
        if len(issues) > 20:
            print(f"  ... and {len(issues) - 20} more")
    else:
        print(f"\nNo issues found!")

    return len(issues)


def build_all(config: dict, steps: list = None):
    """Run full pipeline."""
    all_steps = ['convert', 'oneshots', 'augment', 'split', 'validate']
    if steps is None:
        steps = all_steps

    if 'convert' in steps:
        print("\n" + "=" * 60)
        print("STEP 1: Convert Annotations")
        print("=" * 60)
        convert_all(config, verify=True)

    if 'oneshots' in steps:
        print("\n" + "=" * 60)
        print("STEP 2: Copy Vocal One-Shots")
        print("=" * 60)
        copy_oneshots(config)

    if 'augment' in steps:
        print("\n" + "=" * 60)
        print("STEP 3: Augment Audio")
        print("=" * 60)
        augment_all(config)

    if 'split' in steps:
        print("\n" + "=" * 60)
        print("STEP 4: Create Train/Val/Test Split")
        print("=" * 60)
        create_split(config)

    if 'validate' in steps:
        validate_dataset(config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build dataset pipeline")
    parser.add_argument("--config", default=None)
    parser.add_argument("--root", default=None,
                        help="Override project_root from config (for portable use)")
    parser.add_argument("--steps", nargs='+',
                        choices=['convert', 'oneshots', 'augment', 'split', 'validate'],
                        default=None, help="Steps to run (default: all)")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--fetch-dali-audio", action="store_true")

    args = parser.parse_args()
    config = load_config(args.config)

    # Allow overriding project_root for portability (e.g. on SLURM cluster)
    if args.root:
        config['paths']['project_root'] = os.path.abspath(args.root)

    if args.fetch_dali_audio:
        fetch_dali_audio(config)
    elif args.validate_only:
        validate_dataset(config)
    else:
        build_all(config, args.steps)
