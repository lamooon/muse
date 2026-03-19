import os
import glob
import random
import shutil
import argparse
from pathlib import Path

def prepare_shards(src_dir, val_split=40, seed=42):
    """
    Randomly selects a given number of WebDataset .tar shards from the source directory
    and moves them to a 'val_shards' subdirectory to be used for validation.
    """
    print(f"📦 Starting validation shard split from: {src_dir}")
    src_path = Path(src_dir)
    val_dir = src_path / "val_shards"
    
    tar_files = sorted(list(src_path.glob("*.tar")))
    if not tar_files:
        print("❌ No .tar files found in the source directory!")
        return

    print(f"📊 Found {len(tar_files)} total shards.")
    
    if len(tar_files) <= val_split:
        print(f"❌ Cannot hold out {val_split} shards when only {len(tar_files)} exist.")
        return

    # Create the validation directory
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Shuffle predictably
    random.seed(seed)
    random.shuffle(tar_files)
    
    val_tars = tar_files[:val_split]
    
    print(f"📂 Moving {val_split} random shards to {val_dir}...")
    for t in val_tars:
        shutil.move(str(t), str(val_dir / t.name))
        
    print(f"✅ Done! You can now run training with:")
    print(f"   --train_tar \"{src_dir}/*.tar\"")
    print(f"   --val_tar \"{val_dir}/*.tar\"")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract random validation shards for WebDataset.")
    parser.add_argument("--src_dir", type=str, required=True, help="Directory containing all downloaded .tar shards")
    parser.add_argument("--num_val", type=int, default=40, help="Number of random shards to hold out for validation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    prepare_shards(args.src_dir, args.num_val, args.seed)
