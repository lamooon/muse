import os
import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo, login

def upload_dataset(local_dirs, repo_id, token=None):
    """
    Uploads WebDataset .tar shards individually to Hugging Face Hub.
    """
    print(f"🚀 Preparing to upload step-by-step to https://huggingface.co/datasets/{repo_id}")
    
    if token:
        login(token=token)
    
    api = HfApi()
    
    try:
        create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        print(f"✅ Verified repository exists: {repo_id}")
    except Exception as e:
        print(f"❌ Failed to create/verify repo: {e}")
        return

    # Gather all tars across all directories
    all_tar_files = []
    for local_dir in local_dirs:
        local_path = Path(local_dir)
        tars = sorted(list(local_path.glob("*.tar")))
        if tars:
            all_tar_files.extend(tars)

    total_files = len(all_tar_files)
    if total_files == 0:
        print("❌ No matching .tar shards found anywhere!")
        return

    total_size_gb = sum(f.stat().st_size for f in all_tar_files) / (1024**3)
    print(f"📦 Total files to upload: {total_files} (~{total_size_gb:.1f} GB)\n")

    successful_count = 0

    # Upload them one by one
    for i, tar_path in enumerate(all_tar_files, 1):
        file_size_mb = tar_path.stat().st_size / (1024**2)
        print(f"[{i}/{total_files}] Uploading {tar_path.name} ({file_size_mb:.1f} MB)... ", end="", flush=True)
        
        try:
            # We place all files in the root folder of the dataset repo
            api.upload_file(
                path_or_fileobj=str(tar_path),
                path_in_repo=tar_path.name,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload {tar_path.name}"
            )
            print("Done! ✅")
            successful_count += 1
        except Exception as e:
            print(f"Failed ❌\nERROR: {e}")

    print(f"\n🎉 SUCCESS! Uploaded {successful_count}/{total_files} shards.")
    print(f"   View live at: https://huggingface.co/datasets/{repo_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Upload WebDataset iteratively")
    parser.add_argument("--repo_id", type=str, required=True)
    args = parser.parse_args()
    
    dirs_to_upload = [
        "/Volumes/T7/dataset/drum/curated_v2.2/shards",
        "/Users/leehamin/drum_curated_overflow/shards"
    ]
    
    upload_dataset(dirs_to_upload, args.repo_id)
