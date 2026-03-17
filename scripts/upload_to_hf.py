"""
Upload dataset as .tar to HuggingFace Hub.
Only uploads processed/ + splits/ (~4.3GB).
Augmented data is regenerated on the cluster using augment_audio.py.
"""

import os
import sys
import tarfile
import yaml
from pathlib import Path


def load_config(config_path=None):
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs", "dataset_config.yaml"
        )
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


DATASET_CARD = """---
license: cc-by-nc-sa-4.0
tags:
  - music
  - vocal-transcription
  - melody
pretty_name: Vocal Melody Transcription Dataset v1
---

# Vocal Melody Transcription Dataset v1

Monophonic vocal melody transcription dataset (pitch + onset/offset).

## Download & Extract
```bash
huggingface-cli download lamooon/vocal-v1 vocal_v1.tar --repo-type dataset --local-dir ./data
cd data && tar xf vocal_v1.tar
```

## Contents
- `processed/audio/` — WAVs (24kHz mono)
- `processed/labels/` — CSVs (onset_sec, offset_sec, pitch_midi, pitch_hz, source_dataset)
- `splits/` — train/val/test JSON manifests

Augmented data is generated on-cluster via `scripts/augment_audio.py`.

## Sources
- MIR-ST500: 500 tracks with corrected pitch annotations
- DALI TISMIR: note-level vocal annotations from the DALI dataset

Augmentations: pitch shift, time stretch, noise, vocal bleed, EQ.
"""


def create_tar_and_upload(config, dry_run=False):
    from huggingface_hub import HfApi, create_repo

    root = config['paths']['project_root']
    repo_id = config['huggingface']['repo_id']
    data_dir = os.path.join(root, 'data')
    tar_path = os.path.join(data_dir, 'vocal_v1.tar')

    api = HfApi()
    user = api.whoami()
    print(f"Logged in as: {user['name']}")
    create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)

    # Create tar with ONLY processed + splits (skip 26GB augmented!)
    print(f"\nCreating tar (processed + splits only)...")
    with tarfile.open(tar_path, 'w') as tar:
        for subdir in ['processed', 'splits']:
            full = os.path.join(data_dir, subdir)
            if os.path.isdir(full):
                tar.add(full, arcname=subdir)
                print(f"  Added {subdir}/")

    size_gb = os.path.getsize(tar_path) / (1024**3)
    print(f"  Tar size: {size_gb:.1f} GB")

    if dry_run:
        print(f"\n[DRY RUN] Would upload {size_gb:.1f} GB to {repo_id}")
        os.remove(tar_path)
        return

    # Upload README
    readme_tmp = os.path.join(data_dir, '_README.md')
    with open(readme_tmp, 'w') as f:
        f.write(DATASET_CARD)
    api.upload_file(path_or_fileobj=readme_tmp, path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset")
    os.remove(readme_tmp)
    print("Uploaded README.md")

    # Upload tar
    print(f"Uploading vocal_v1.tar ({size_gb:.1f} GB)...")
    api.upload_file(path_or_fileobj=tar_path, path_in_repo="vocal_v1.tar",
                    repo_id=repo_id, repo_type="dataset")

    print(f"\n✅ Done! https://huggingface.co/datasets/{repo_id}")
    os.remove(tar_path)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    create_tar_and_upload(load_config(args.config), args.dry_run)
