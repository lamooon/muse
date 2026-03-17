#!/usr/bin/env python3
"""
convert_npz_to_wds_v2.2.py — Converts a massive folder of .npz segments into secure WebDataset .tar shards.
Features:
 - Reads the `segment_mapping.csv` to group segments by their source file.
 - Splits source files 85/15 into Train and Validation completely preventing data-leakage across sliding windows.
 - Randomizes the chunks inside the train and val buckets.
 - Packs them into fixed-size WebDataset .tar shards (e.g., ~512 elements each) on the fast Mac SSD.
"""

import os
import io
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from tqdm import tqdm

def build_wds(
    npz_dir: str = "/Volumes/T7/dataset/drum/curated_v2.2/npz",
    mapping_csv: str = f"{Path.home()}/.drum_curate_v2.2/segment_mapping.csv",
    output_dir: str = f"{Path.home()}/dataset/wds_drum_shards/v2.2",
    train_ratio: float = 0.85,
    items_per_shard: int = 512,
    seed: int = 42
):
    npz_dir = Path(npz_dir)
    mapping_csv = Path(mapping_csv)
    output_dir = Path(output_dir)

    print("=" * 72)
    print("  WEBDATASET SHARD WEAVER V2.2 (ANTI-LEAKAGE SPLIT)")
    print("=" * 72)

    if not mapping_csv.exists():
        print(f"❌ Could not find {mapping_csv}. Ensure curation completed successfully.")
        return

    # 1. Group by source track
    print(f"📖 Reading segment mappings from {mapping_csv}...")
    source_to_segments = defaultdict(list)
    dataset_to_segments = {}

    with open(mapping_csv, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) >= 3:
                seg_id, ds, audio_path = parts[0], parts[1], ",".join(parts[2:])
                source_to_segments[audio_path].append((seg_id, ds))

    unique_sources = list(source_to_segments.keys())
    print(f"📊 Found {len(unique_sources):,} unique source tracks containing {sum(len(v) for v in source_to_segments.values()):,} total chunks.")

    # 2. Deterministic Train/Val Split at the SOURCE level (Not Segment level)
    random.seed(seed)
    random.shuffle(unique_sources)

    split_idx = int(len(unique_sources) * train_ratio)
    train_sources = unique_sources[:split_idx]
    val_sources = unique_sources[split_idx:]

    print(f"🔪 Splitting data by source track (Leakage completely prevented):")
    print(f"   Train: {len(train_sources):,} tracks ({train_ratio*100:.0f}%)")
    print(f"   Val:   {len(val_sources):,} tracks ({(1-train_ratio)*100:.0f}%)")

    # 3. Flattenting segments
    train_segments = []
    for src in train_sources:
        train_segments.extend(source_to_segments[src])
        
    val_segments = []
    for src in val_sources:
        val_segments.extend(source_to_segments[src])

    # Shuffle the flattened chunks heavily within their isolated splits
    random.shuffle(train_segments)
    random.shuffle(val_segments)

    print(f"\n📦 Final Chunk distribution:")
    print(f"   Train Total: {len(train_segments):,} segments")
    print(f"   Val Total:   {len(val_segments):,} segments")

    # 4. Generate Shards
    output_train = output_dir / "train"
    output_val = output_dir / "val"
    output_train.mkdir(parents=True, exist_ok=True)
    output_val.mkdir(parents=True, exist_ok=True)

    def write_split(segments, out_dir, prefix):
        print(f"\n🚀 Writing {prefix} shards to {out_dir} ...")
        num_shards = (len(segments) + items_per_shard - 1) // items_per_shard
        
        for shard_idx in tqdm(range(num_shards), desc=f"{prefix} shards"):
            shard_path = out_dir / f"drum_{prefix}_{shard_idx:04d}.tar"
            
            start_i = shard_idx * items_per_shard
            end_i = min(start_i + items_per_shard, len(segments))
            shard_items = segments[start_i:end_i]

            with tarfile.open(shard_path, "w") as tar:
                for seg_id, ds in shard_items:
                    npz_file = npz_dir / f"{seg_id}.npz"
                    if not npz_file.exists():
                        print(f"⚠ Missing NPZ file: {npz_file}, skipping...")
                        continue

                    # Read standard NPZ
                    try:
                        d = np.load(npz_file)
                        audio = d["audio"]
                        onsets = d["onsets"]
                        frames = d["frames"]
                    except Exception as e:
                        print(f"⚠ Failed to open {npz_file}: {e}, skipping...")
                        continue

                    # Add arrays to WebDataset Tar
                    for suffix, arr in [("audio.npy", audio), ("onsets.npy", onsets), ("frames.npy", frames)]:
                        buf = io.BytesIO()
                        np.save(buf, arr)
                        buf.seek(0)
                        info = tarfile.TarInfo(name=f"{seg_id}.{suffix}")
                        info.size = buf.getbuffer().nbytes
                        tar.addfile(info, buf)

                    # Add JSON Metadata
                    meta = json.dumps({"dataset": ds, "segment_idx": int(seg_id)}).encode()
                    mbuf = io.BytesIO(meta)
                    minfo = tarfile.TarInfo(name=f"{seg_id}.meta.json")
                    minfo.size = len(meta)
                    tar.addfile(minfo, mbuf)

    # Perform Generation
    write_split(train_segments, output_train, "train")
    write_split(val_segments, output_val, "val")

    print(f"\n✅ All shards built safely at: {output_dir}")
    print("   Ready for WebDataset training (Option B HuggingFace stream or Local Mac Dataloader!)")

if __name__ == "__main__":
    build_wds()
