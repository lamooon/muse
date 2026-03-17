#!/usr/bin/env python3
"""
Verify HuggingFace dataset integrity for lamooon/vocal-v1.
Checks: file existence, tar contents, expected counts, audio/label pairing.

Usage:
    python scripts/verify_hf_dataset.py              # Quick check (list files + sizes)
    python scripts/verify_hf_dataset.py --deep        # Download + inspect tar contents
    python scripts/verify_hf_dataset.py --local       # Verify local extracted data
"""

import argparse
import os
import sys
import json
import tarfile
import tempfile
from collections import Counter

# Expected dataset composition
EXPECTED = {
    'vocal_v1.tar': {
        'description': 'MIR-ST500 processed audio + labels',
        'audio_prefix': 'mir_st500_',
        'expected_audio': 385,
        'source': 'mir_st500',
    },
    'vocal_v1_medleydb.tar': {
        'description': 'MedleyDB processed audio + labels',
        'audio_prefix': 'medleydb_',
        'expected_audio': 107,
        'source': 'medleydb',
    },
    'oneshots.tar': {
        'description': 'Vocal oneshots for augmentation',
        'expected_files_min': 1200,
    },
    'MedleyDB_v1.tar': {
        'description': 'Raw MedleyDB V1 (MIX + vocal stems)',
        'expected_mix': 122,
        'expected_stems_min': 100,
        'skip_in_training': True,
    },
}

# DALI batches
for i in range(1, 11):
    EXPECTED[f'vocal_v1_dali_batch{i}.tar'] = {
        'description': f'DALI batch {i} processed audio + labels',
        'audio_prefix': 'dali_',
        'expected_audio_min': 400,
        'source': 'dali',
    }


def verify_remote(deep=False):
    """Verify files on HuggingFace."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    repo_id = 'lamooon/vocal-v1'

    print(f"=== Verifying HuggingFace repo: {repo_id} ===\n")

    # List all files
    all_files = api.list_repo_files(repo_id, repo_type='dataset')
    tar_files = sorted(f for f in all_files if f.endswith('.tar'))

    print(f"Total files: {len(all_files)}")
    print(f"Tar files: {len(tar_files)}\n")

    # Get file sizes
    repo_info = api.repo_info(repo_id, repo_type='dataset', files_metadata=True)
    size_map = {}
    for sib in repo_info.siblings:
        if sib.rfilename.endswith('.tar'):
            size_gb = sib.size / (1024**3) if sib.size else 0
            size_map[sib.rfilename] = (sib.size, size_gb)

    errors = []
    warnings = []
    total_audio = Counter()

    # Check expected tars exist
    for tar_name, spec in EXPECTED.items():
        if tar_name not in tar_files:
            errors.append(f"MISSING: {tar_name} — {spec['description']}")
            continue

        size_bytes, size_gb = size_map.get(tar_name, (0, 0))
        skip_tag = " [SKIPPED IN TRAINING]" if spec.get('skip_in_training') else ""
        print(f"  {tar_name}: {size_gb:.2f} GB — {spec['description']}{skip_tag}")

        if deep:
            print(f"    Downloading for inspection...")
            local_path = hf_hub_download(repo_id, tar_name, repo_type='dataset')
            _verify_tar_contents(local_path, tar_name, spec, errors, warnings, total_audio)

    # Check for unexpected tars
    expected_names = set(EXPECTED.keys())
    unexpected = [f for f in tar_files if f not in expected_names and 'augmented' not in f]
    for u in unexpected:
        warnings.append(f"UNEXPECTED tar: {u}")

    # Training dataset summary
    print(f"\n=== Training Dataset Summary ===")
    training_tars = [t for t, s in EXPECTED.items() if not s.get('skip_in_training')]
    training_tars = [t for t in training_tars if t in tar_files and 'oneshots' not in t]
    print(f"  Training tars: {len(training_tars)}")

    if deep:
        print(f"\n  Audio counts by source:")
        total = 0
        for src in sorted(total_audio.keys()):
            print(f"    {src}: {total_audio[src]}")
            total += total_audio[src]
        print(f"    TOTAL: {total}")

    # Report
    if warnings:
        print(f"\n=== Warnings ({len(warnings)}) ===")
        for w in warnings:
            print(f"  ⚠ {w}")

    if errors:
        print(f"\n=== ERRORS ({len(errors)}) ===")
        for e in errors:
            print(f"  ✗ {e}")
        return False

    print(f"\n✓ All expected files present on HuggingFace")
    return True


def _verify_tar_contents(local_path, tar_name, spec, errors, warnings, total_audio):
    """Inspect tar contents without full extraction."""
    try:
        with tarfile.open(local_path, 'r') as tf:
            members = tf.getnames()

            if 'audio_prefix' in spec:
                audio_files = [m for m in members if m.endswith('.wav')
                             and '/audio/' in m]
                label_files = [m for m in members if m.endswith('.csv')
                             and '/labels/' in m]

                source = spec.get('source', 'unknown')
                total_audio[source] += len(audio_files)

                print(f"    Audio files: {len(audio_files)}, Label files: {len(label_files)}")

                if 'expected_audio' in spec and len(audio_files) != spec['expected_audio']:
                    errors.append(
                        f"{tar_name}: expected {spec['expected_audio']} audio, got {len(audio_files)}")

                if 'expected_audio_min' in spec and len(audio_files) < spec['expected_audio_min']:
                    errors.append(
                        f"{tar_name}: expected >= {spec['expected_audio_min']} audio, got {len(audio_files)}")

                # Check pairing
                audio_names = {os.path.basename(a).replace('.wav', '') for a in audio_files}
                label_names = {os.path.basename(l).replace('.csv', '') for l in label_files}
                unmatched_audio = audio_names - label_names
                unmatched_labels = label_names - audio_names
                if unmatched_audio:
                    warnings.append(f"{tar_name}: {len(unmatched_audio)} audio without labels")
                if unmatched_labels:
                    warnings.append(f"{tar_name}: {len(unmatched_labels)} labels without audio")

            elif tar_name == 'MedleyDB_v1.tar':
                mix_files = [m for m in members if '_MIX.wav' in m]
                stem_files = [m for m in members if '_STEM_' in m and m.endswith('.wav')]
                print(f"    MIX files: {len(mix_files)}, Vocal stems: {len(stem_files)}")

                if len(mix_files) != spec.get('expected_mix', 0):
                    errors.append(
                        f"{tar_name}: expected {spec['expected_mix']} MIX, got {len(mix_files)}")

            elif tar_name == 'oneshots.tar':
                wav_files = [m for m in members if m.endswith('.wav')]
                print(f"    Oneshot files: {len(wav_files)}")
                if len(wav_files) < spec.get('expected_files_min', 0):
                    errors.append(
                        f"{tar_name}: expected >= {spec['expected_files_min']} oneshots, got {len(wav_files)}")

    except Exception as e:
        errors.append(f"{tar_name}: failed to read — {e}")


def verify_local(data_dir):
    """Verify locally extracted dataset."""
    print(f"=== Verifying local data at: {data_dir} ===\n")

    errors = []
    audio_dir = os.path.join(data_dir, 'processed', 'audio')
    label_dir = os.path.join(data_dir, 'processed', 'labels')

    if not os.path.isdir(audio_dir):
        print(f"  ✗ Audio dir not found: {audio_dir}")
        return False
    if not os.path.isdir(label_dir):
        print(f"  ✗ Label dir not found: {label_dir}")
        return False

    # Count by source
    audio_files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.csv')]

    audio_sources = Counter()
    for f in audio_files:
        if f.startswith('mir_st500_'):
            audio_sources['mir_st500'] += 1
        elif f.startswith('medleydb_'):
            audio_sources['medleydb'] += 1
        elif f.startswith('dali_'):
            audio_sources['dali'] += 1
        else:
            audio_sources['unknown'] += 1

    label_sources = Counter()
    for f in label_files:
        if f.startswith('mir_st500_'):
            label_sources['mir_st500'] += 1
        elif f.startswith('medleydb_'):
            label_sources['medleydb'] += 1
        elif f.startswith('dali_'):
            label_sources['dali'] += 1
        else:
            label_sources['unknown'] += 1

    print(f"  Audio files: {len(audio_files)}")
    print(f"  Label files: {len(label_files)}")
    print()
    print(f"  Audio by source:")
    for src in sorted(audio_sources.keys()):
        print(f"    {src}: {audio_sources[src]}")
    print(f"  Labels by source:")
    for src in sorted(label_sources.keys()):
        print(f"    {src}: {label_sources[src]}")

    # Check pairing
    audio_names = {f.replace('.wav', '') for f in audio_files}
    label_names = {f.replace('.csv', '') for f in label_files}
    matched = audio_names & label_names
    unmatched_audio = audio_names - label_names
    unmatched_labels = label_names - audio_names

    print(f"\n  Matched pairs: {len(matched)}")
    if unmatched_audio:
        print(f"  Audio without labels: {len(unmatched_audio)}")
    if unmatched_labels:
        print(f"  Labels without audio: {len(unmatched_labels)}")

    # Check splits
    splits_dir = os.path.join(data_dir, 'splits')
    if os.path.isdir(splits_dir):
        print(f"\n  Splits:")
        for split_name in ['train', 'val', 'test']:
            split_path = os.path.join(splits_dir, f'{split_name}.json')
            if os.path.exists(split_path):
                with open(split_path) as f:
                    entries = json.load(f)
                sources = Counter(e.get('source', 'unknown') for e in entries)
                src_str = ', '.join(f"{s}={c}" for s, c in sorted(sources.items()))
                print(f"    {split_name}: {len(entries)} entries ({src_str})")
            else:
                print(f"    {split_name}: NOT FOUND")
    else:
        print(f"\n  Splits dir not found (rebuild with: python scripts/build_dataset.py --steps split)")

    # Expected minimums
    expected_min = {'mir_st500': 380, 'medleydb': 100, 'dali': 4500}
    for src, min_count in expected_min.items():
        actual = audio_sources.get(src, 0)
        if actual < min_count:
            errors.append(f"{src}: expected >= {min_count} audio, got {actual}")

    if errors:
        print(f"\n  ERRORS:")
        for e in errors:
            print(f"    ✗ {e}")
        return False

    print(f"\n  ✓ Local dataset looks good ({len(matched)} matched pairs)")
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Verify HF dataset integrity")
    parser.add_argument('--deep', action='store_true',
                        help='Download and inspect tar contents')
    parser.add_argument('--local', action='store_true',
                        help='Verify locally extracted data')
    parser.add_argument('--data-dir', default='./data',
                        help='Local data directory (default: ./data)')
    args = parser.parse_args()

    if args.local:
        ok = verify_local(args.data_dir)
    else:
        ok = verify_remote(deep=args.deep)

    sys.exit(0 if ok else 1)
