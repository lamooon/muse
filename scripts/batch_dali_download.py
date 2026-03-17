"""
Batch download DALI TISMIR audio from YouTube via yt-dlp.

Downloads in ~5GB batches. After each batch:
  1. Creates a tar of the batch
  2. Uploads to HuggingFace
  3. Deletes local audio to free space

Usage:
    # Start from the beginning
    python scripts/batch_dali_download.py

    # Resume from batch N (skips already-uploaded batches)
    python scripts/batch_dali_download.py --start-batch 3

    # Dry run (download but don't upload)
    python scripts/batch_dali_download.py --dry-run

    # Custom batch size
    python scripts/batch_dali_download.py --batch-gb 3
"""

import os
import sys
import gzip
import glob
import json
import pickle
import shutil
import subprocess
import argparse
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


def get_all_dali_entries(annot_dir, labels_dir):
    """Get all DALI TISMIR entries that have converted labels."""
    label_ids = {
        os.path.basename(f).replace('.csv', '').replace('dali_', '')
        for f in glob.glob(os.path.join(labels_dir, 'dali_*.csv'))
    }

    entries = []
    for gz_file in sorted(glob.glob(os.path.join(annot_dir, '*.gz'))):
        entry_id = os.path.basename(gz_file).replace('.gz', '')
        if entry_id not in label_ids:
            continue

        with gzip.open(gz_file, 'rb') as f:
            entry = pickle.load(f)

        yt_id = entry.info.get('audio', {}).get('url', '')
        if yt_id:
            entries.append({
                'entry_id': entry_id,
                'yt_id': yt_id,
            })

    return entries


def download_and_resample(yt_id, out_wav, target_sr=24000):
    """Download audio from YouTube and resample to target SR."""
    import librosa
    import soundfile as sf
    import numpy as np

    yt_url = f"https://www.youtube.com/watch?v={yt_id}"
    tmp_dir = os.path.dirname(out_wav)
    tmp_base = os.path.join(tmp_dir, f".tmp_{os.path.basename(out_wav)}")

    # Download with yt-dlp as wav
    result = subprocess.run([
        'yt-dlp',
        '-x', '--audio-format', 'wav',
        '--audio-quality', '0',
        '-o', tmp_base.replace('.wav', '.%(ext)s'),
        '--no-playlist',
        '--quiet',
        '--no-warnings',
    ] + [yt_url], capture_output=True, timeout=120)

    if result.returncode != 0:
        # Clean up any partial files
        for f in glob.glob(tmp_base.replace('.wav', '.*')):
            os.remove(f)
        return False

    # Find the downloaded file (yt-dlp may use different extension)
    tmp_files = sorted(glob.glob(tmp_base.replace('.wav', '.*')))
    if not tmp_files:
        return False

    tmp_file = tmp_files[0]

    try:
        # Resample to target SR, mono, peak normalize to -1dB
        y, sr = librosa.load(tmp_file, sr=target_sr, mono=True)
        peak = np.max(np.abs(y))
        if peak > 0:
            target_peak = 10 ** (-1.0 / 20)  # -1dB
            y = y * (target_peak / peak)
        sf.write(out_wav, y, target_sr, subtype='PCM_16')
        return True
    except Exception:
        return False
    finally:
        # Clean up temp files
        for f in glob.glob(tmp_base.replace('.wav', '.*')):
            try:
                os.remove(f)
            except OSError:
                pass


def estimate_batch_size_gb(wav_dir):
    """Estimate total size of WAVs in directory in GB."""
    total = sum(
        os.path.getsize(os.path.join(wav_dir, f))
        for f in os.listdir(wav_dir)
        if f.endswith('.wav')
    )
    return total / (1024 ** 3)


def create_batch_tar(batch_audio_dir, batch_labels_dir, tar_path):
    """Create a tar containing batch audio and labels."""
    with tarfile.open(tar_path, 'w') as tar:
        # Add audio files
        for wav in sorted(glob.glob(os.path.join(batch_audio_dir, '*.wav'))):
            tar.add(wav, arcname=f"processed/audio/{os.path.basename(wav)}")
        # Add matching label files
        for csv in sorted(glob.glob(os.path.join(batch_labels_dir, '*.csv'))):
            tar.add(csv, arcname=f"processed/labels/{os.path.basename(csv)}")

    return os.path.getsize(tar_path) / (1024 ** 3)


def upload_batch(tar_path, repo_id, batch_num):
    """Upload a batch tar to HuggingFace."""
    from huggingface_hub import HfApi
    api = HfApi()

    tar_name = os.path.basename(tar_path)
    print(f"  Uploading {tar_name} to {repo_id}...")
    api.upload_file(
        path_or_fileobj=tar_path,
        path_in_repo=tar_name,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"  Uploaded {tar_name}")


def save_progress(progress_file, downloaded_ids):
    """Save list of successfully downloaded entry IDs."""
    with open(progress_file, 'w') as f:
        json.dump(sorted(downloaded_ids), f)


def load_progress(progress_file):
    """Load previously downloaded entry IDs."""
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            return set(json.load(f))
    return set()


def run_batch_download(config, batch_gb=5, start_batch=1, dry_run=False):
    root = config['paths']['project_root']
    annot_dir = os.path.join(root, 'annot_tismir')
    labels_dir = os.path.join(root, config['paths']['processed_labels'])
    target_sr = config['audio']['sample_rate']
    repo_id = config.get('huggingface', {}).get('repo_id', 'lamooon/vocal-v1')

    # Staging directories for batch downloads
    batch_audio_dir = os.path.join(root, 'data', '_dali_batch_audio')
    batch_labels_dir = os.path.join(root, 'data', '_dali_batch_labels')
    progress_file = os.path.join(root, 'data', '_dali_download_progress.json')
    tar_dir = os.path.join(root, 'data')

    os.makedirs(batch_audio_dir, exist_ok=True)
    os.makedirs(batch_labels_dir, exist_ok=True)

    # Get all entries
    entries = get_all_dali_entries(annot_dir, labels_dir)
    print(f"Total DALI entries with labels + YouTube IDs: {len(entries)}")

    # Load progress
    done_ids = load_progress(progress_file)
    print(f"Previously downloaded: {len(done_ids)}")

    # Filter out already-done entries
    remaining = [e for e in entries if e['entry_id'] not in done_ids]
    print(f"Remaining to download: {len(remaining)}")

    if not remaining:
        print("All entries already downloaded!")
        return

    batch_num = start_batch
    batch_downloaded = 0
    batch_failed = 0
    total_downloaded = len(done_ids)

    for i, entry in enumerate(remaining):
        entry_id = entry['entry_id']
        yt_id = entry['yt_id']

        out_wav = os.path.join(batch_audio_dir, f"dali_{entry_id}.wav")
        label_src = os.path.join(labels_dir, f"dali_{entry_id}.csv")

        # Download and resample
        success = download_and_resample(yt_id, out_wav, target_sr)

        if success:
            # Copy label to batch staging
            shutil.copy2(label_src, os.path.join(batch_labels_dir, f"dali_{entry_id}.csv"))
            done_ids.add(entry_id)
            batch_downloaded += 1
            total_downloaded += 1
        else:
            batch_failed += 1

        # Progress update every 25 tracks
        if (batch_downloaded + batch_failed) % 25 == 0:
            current_gb = estimate_batch_size_gb(batch_audio_dir)
            print(f"  [{batch_downloaded + batch_failed}/{len(remaining)}] "
                  f"batch: {batch_downloaded} ok, {batch_failed} failed, "
                  f"{current_gb:.2f} GB")

        # Check if batch is full
        current_gb = estimate_batch_size_gb(batch_audio_dir)
        if current_gb >= batch_gb:
            # Save progress
            save_progress(progress_file, done_ids)

            # Create and upload batch tar
            tar_name = f"vocal_v1_dali_batch{batch_num}.tar"
            tar_path = os.path.join(tar_dir, tar_name)

            print(f"\n--- Batch {batch_num} complete ---")
            print(f"  Tracks: {batch_downloaded}, Size: {current_gb:.2f} GB")

            tar_gb = create_batch_tar(batch_audio_dir, batch_labels_dir, tar_path)
            print(f"  Tar: {tar_name} ({tar_gb:.2f} GB)")

            if not dry_run:
                upload_batch(tar_path, repo_id, batch_num)

            # Clean up batch files
            os.remove(tar_path)
            for f in glob.glob(os.path.join(batch_audio_dir, '*.wav')):
                os.remove(f)
            for f in glob.glob(os.path.join(batch_labels_dir, '*.csv')):
                os.remove(f)

            print(f"  Cleaned up. Total downloaded so far: {total_downloaded}")
            batch_num += 1
            batch_downloaded = 0
            batch_failed = 0

    # Handle final partial batch
    if batch_downloaded > 0:
        save_progress(progress_file, done_ids)

        current_gb = estimate_batch_size_gb(batch_audio_dir)
        tar_name = f"vocal_v1_dali_batch{batch_num}.tar"
        tar_path = os.path.join(tar_dir, tar_name)

        print(f"\n--- Batch {batch_num} (final) ---")
        print(f"  Tracks: {batch_downloaded}, Size: {current_gb:.2f} GB")

        tar_gb = create_batch_tar(batch_audio_dir, batch_labels_dir, tar_path)
        print(f"  Tar: {tar_name} ({tar_gb:.2f} GB)")

        if not dry_run:
            upload_batch(tar_path, repo_id, batch_num)

        os.remove(tar_path)
        for f in glob.glob(os.path.join(batch_audio_dir, '*.wav')):
            os.remove(f)
        for f in glob.glob(os.path.join(batch_labels_dir, '*.csv')):
            os.remove(f)

        batch_num += 1

    # Clean up staging dirs
    shutil.rmtree(batch_audio_dir, ignore_errors=True)
    shutil.rmtree(batch_labels_dir, ignore_errors=True)

    print(f"\n=== Done ===")
    print(f"Total downloaded: {total_downloaded}")
    print(f"Batches uploaded: {batch_num - start_batch}")
    print(f"Progress saved to: {progress_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch download DALI TISMIR audio")
    parser.add_argument("--config", default=None)
    parser.add_argument("--batch-gb", type=float, default=5.0,
                        help="Batch size in GB before uploading (default: 5)")
    parser.add_argument("--start-batch", type=int, default=1,
                        help="Starting batch number (for resuming)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Download but don't upload to HF")

    args = parser.parse_args()
    config = load_config(args.config)
    run_batch_download(config, args.batch_gb, args.start_batch, args.dry_run)
