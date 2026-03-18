#!/usr/bin/env python3
"""
Upload a prepared dataset to HuggingFace Hub.

Usage:
    python scripts/upload_to_hf.py \
        --local_dir data/prepared \
        --repo_id lamooon/chords-isophonics \
        --private

Prerequisites:
    pip install huggingface_hub
    huggingface-cli login
"""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi


def upload_dataset(local_dir: str, repo_id: str, private: bool = True) -> str:
    api = HfApi()

    # Create repo (no-op if already exists)
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    print(f"Repo: https://huggingface.co/datasets/{repo_id} (private={private})")

    # Upload entire directory
    print(f"Uploading {local_dir}/ ...")
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="dataset",
    )

    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"Done! Dataset available at: {url}")
    return url


def main():
    parser = argparse.ArgumentParser(description='Upload dataset to HuggingFace Hub.')
    parser.add_argument('--local_dir', required=True, help='Path to prepared dataset directory.')
    parser.add_argument('--repo_id', required=True, help='HuggingFace repo ID (e.g. lamooon/chords-isophonics).')
    parser.add_argument('--private', action='store_true', default=True,
                        help='Make the repo private (default: True).')
    parser.add_argument('--public', action='store_true',
                        help='Make the repo public instead of private.')
    args = parser.parse_args()

    private = not args.public
    upload_dataset(args.local_dir, args.repo_id, private=private)


if __name__ == '__main__':
    main()
