#!/usr/bin/env python3
import os
import io
import json
import tarfile
import argparse
import time
from pathlib import Path
import numpy as np

def convert_to_wds(v_dir, out_dir, shard_size_gb=1.0):
    npz_dir = Path(v_dir) / "npz"
    if not npz_dir.exists():
        print(f"Skipping {v_dir}, npz folder not found.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all npz files
    npz_files = list(npz_dir.glob("*.npz"))
    if not npz_files:
        print(f"No .npz files found in {npz_dir}.")
        return

    # Sort files to ensure deterministic shards based on key
    npz_files.sort(key=lambda x: x.name)
    total_files = len(npz_files)
    print(f"Found {total_files} .npz files in {npz_dir}.")

    processed_keys = set()
    existing_tars = sorted(list(out_dir.glob("drum_part_*.tar")))
    for tar_path in existing_tars:
        try:
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if member.name.endswith(".meta.json"):
                        processed_keys.add(member.name.split(".")[0])
        except Exception as e:
            print(f"Skipping or failed to read {tar_path.name}: {e}")

    if processed_keys:
        npz_files = [f for f in npz_files if f.stem not in processed_keys]
        print(f"Resuming: safely skipping {len(processed_keys)} already processed .npz files.")
        total_files = len(npz_files)

    max_bytes = shard_size_gb * 1024 * 1024 * 1024
    
    # Resume shard index from the number of existing complete tars
    shard_idx = len(existing_tars)
    current_bytes = 0
    tar = None

    t0 = time.time()
    errors = 0

    for i, npz_path in enumerate(npz_files):
        if npz_path.name.startswith("._"):
            continue

        # Open new tar shard if necessary
        if tar is None or current_bytes > max_bytes:
            if tar is not None:
                tar.close()
            shard_idx += 1
            shard_name = out_dir / f"drum_part_{shard_idx:04d}.tar"
            tar = tarfile.open(shard_name, "w")
            current_bytes = 0
            print(f"  [{i}/{total_files}] Created shard {shard_name.name}")

        try:
            # We want to maintain compatibility with the user's PyTorch Dataloader,
            # so we'll unpack the npz and yield audio.npy, onsets.npy, frames.npy
            data = np.load(npz_path)
            key = npz_path.stem  # e.g., 0000001
            
            # The npz files saved from curate_drum_v2.x have 'audio', 'onsets', 'frames'
            for npz_key, suffix in [("audio", "audio.npy"), 
                                    ("onsets", "onsets.npy"), 
                                    ("frames", "frames.npy")]:
                if npz_key not in data:
                    continue
                    
                arr = data[npz_key]
                buf = io.BytesIO()
                np.save(buf, arr)
                buf.seek(0)
                
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(buf.getbuffer())
                tar.addfile(info, buf)
                current_bytes += info.size
            
            # Write a generic meta.json
            meta = json.dumps({"source": "convert_script", "segment_idx": int(key)}).encode()
            mbuf = io.BytesIO(meta)
            minfo = tarfile.TarInfo(name=f"{key}.meta.json")
            minfo.size = len(meta)
            tar.addfile(minfo, mbuf)
            current_bytes += minfo.size

        except Exception as e:
            errors += 1
            print(f"  [ERROR] Failed to process {npz_path.name}: {e}")
            
        if (i + 1) % 1000 == 0:
            rate = (i + 1) / (time.time() - t0)
            eta_h = (total_files - (i + 1)) / rate / 3600
            print(f"  Processed {i+1}/{total_files} ... ETA: {eta_h:.1f}h")

    if tar is not None:
        tar.close()
    
    print(f"Completed {v_dir}. Total errors: {errors}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default="/Volumes/T7/dataset/drum",
                        help="Root directory of the raw drum datasets on the T7")
    parser.add_argument("--out", type=str, default=f"{Path.home()}/dataset/wds_drum_shards",
                        help="Destination directory for WebDataset shards (e.g. Mac internal drive)")
    parser.add_argument("--shard-size", type=float, default=1.0, 
                        help="Rough maximum size of each .tar shard in GB")
    parser.add_argument("--versions", nargs="+", default=["curated_v2.1", "curated_v2.2"],
                        help="Which curation folders to process")
    args = parser.parse_args()

    src_root = Path(args.src)
    out_root = Path(args.out)

    for version in args.versions:
        v_dir = src_root / version
        if v_dir.exists():
            print(f"\n=== Starting conversion for {version} ===")
            ver_out = out_root / version
            convert_to_wds(v_dir, ver_out, shard_size_gb=args.shard_size)
    
if __name__ == "__main__":
    main()
