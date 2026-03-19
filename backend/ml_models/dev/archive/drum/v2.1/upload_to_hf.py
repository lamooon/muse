import os
import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo, login

def upload_dataset(local_dir, repo_id, token=None):
    """
    Uploads a directory of WebDataset .tar shards to Hugging Face Hub.
    """
    print(f"🚀 Preparing to upload {local_dir} to https://huggingface.co/datasets/{repo_id}")
    
    # 1. Login
    if token:
        login(token=token)
    
    api = HfApi()
    
    # 2. Ensure repository exists (creates a private dataset by default)
    try:
        create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        print(f"✅ Verified repository exists: {repo_id}")
    except Exception as e:
        print(f"❌ Failed to create/verify repo: {e}")
        print("Please ensure you are logged in using `huggingface-cli login`")
        return

    # 3. Check what files we have
    local_path = Path(local_dir)
    tar_files = sorted(list(local_path.glob("*.tar")))
    
    if not tar_files:
        print(f"❌ No .tar files found in {local_dir}")
        return
        
    total_size_gb = sum(f.stat().st_size for f in tar_files) / (1024**3)
    print(f"📦 Found {len(tar_files)} shards totaling ~{total_size_gb:.1f} GB.")
    print("⏳ Starting upload. This may take a while depending on your internet connection...\n")

    # 4. Upload the whole folder natively (hugs parallelizes and resumes automatically)
    try:
        # We upload the folder to the root of the repo
        api.upload_folder(
            folder_path=str(local_path),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {len(tar_files)} WebDataset shards ({total_size_gb:.1f}GB)",
            allow_patterns="*.tar" # only upload the tar shards
        )
        print(f"\n🎉 SUCCESS! All {len(tar_files)} shards have been uploaded to:")
        print(f"   https://huggingface.co/datasets/{repo_id}")
        print("\nNext steps on your SLURM Farm:")
        print(f"   python drum_train_v2.1.1.py --train_tar \"https://huggingface.co/datasets/{repo_id}/resolve/main/drum_part_{{0001..{len(tar_files):04d}}}.tar\"")
        
    except Exception as e:
        print(f"\n❌ Upload failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Upload WebDataset to Hugging Face")
    parser.add_argument("--local_dir", type=str, default=f"{Path.home()}/dataset/wds_drum_shards/curated_v2.1",
                        help="Path to local folder containing the .tar shards")
    parser.add_argument("--repo_id", type=str, required=True,
                        help="Your huggingface repo ID, format: username/dataset_name (e.g. jdoe/drums_v2)")
    
    args = parser.parse_args()
    upload_dataset(args.local_dir, args.repo_id)
