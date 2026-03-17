#!/bin/bash
# download_data.sh — Download and extract dataset from HuggingFace (CPU-only)
#
# Run this BEFORE sbatch run.sh to avoid wasting GPU hours on downloads.
#
# Usage:
#   bash download_data.sh              # Run on login node
#   sbatch --gres= download_data.sh    # Or submit as CPU-only SLURM job
#
#SBATCH --job-name=vocal_download
#SBATCH --output=download_%j.log
#SBATCH --time=4:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass

echo "=== Dataset Download — $(date) ==="
echo "PROJECT_ROOT=$PROJECT_ROOT"

# Check what's already downloaded — only re-download missing sources
HAVE_MIR=$(ls "$PROJECT_ROOT/data/processed/audio/"mir_st500_*.wav 2>/dev/null | wc -l)
HAVE_DALI=$(ls "$PROJECT_ROOT/data/processed/audio/"dali_*.wav 2>/dev/null | wc -l)
HAVE_MDB=$(ls "$PROJECT_ROOT/data/processed/audio/"medleydb_*.wav 2>/dev/null | wc -l)
HAVE_ONESHOTS=0
[ -d "$PROJECT_ROOT/data/augmentation/oneshots" ] && HAVE_ONESHOTS=$(ls "$PROJECT_ROOT/data/augmentation/oneshots/"*.wav 2>/dev/null | wc -l)

echo "Existing data: MIR-ST500=$HAVE_MIR, DALI=$HAVE_DALI, MedleyDB=$HAVE_MDB, Oneshots=$HAVE_ONESHOTS"

if [ "$HAVE_MIR" -gt 300 ] && [ "$HAVE_DALI" -gt 4000 ] && [ "$HAVE_MDB" -gt 50 ] && [ "$HAVE_ONESHOTS" -gt 1000 ]; then
    echo "All datasets present. To force re-download, remove data/processed/ first."
    echo "Rebuilding splits..."
    python scripts/build_dataset.py --root "$PROJECT_ROOT" --steps split
    exit 0
fi

mkdir -p "$PROJECT_ROOT/data"

# Download + extract each tar one at a time to minimize peak disk usage
# ~56 GB extracted + ~5 GB per tar at peak
# Skips: vocal_v1_augmented.tar (obsolete), MedleyDB_v1.tar (raw, use processed instead)
python -c "
import subprocess, os, time
from huggingface_hub import hf_hub_download, list_repo_files

files = list_repo_files('lamooon/vocal-v1', repo_type='dataset')
skip = {'augmented', 'MedleyDB_v1'}
tar_files = [f for f in files if f.endswith('.tar') and not any(s in f for s in skip)]
print(f'Found {len(tar_files)} tar files (skipping vocal_v1_augmented.tar + MedleyDB_v1.tar)')

data_dir = '$PROJECT_ROOT/data'
for i, tf in enumerate(tar_files, 1):
    t0 = time.time()
    print(f'[{i}/{len(tar_files)}] Downloading {tf}...')
    hf_hub_download('lamooon/vocal-v1', filename=tf,
                    repo_type='dataset', local_dir=data_dir)
    tar_path = os.path.join(data_dir, tf)
    print(f'  Extracting {tf}...')
    subprocess.run(['tar', 'xf', tar_path], cwd=data_dir, check=True)
    os.remove(tar_path)
    elapsed = time.time() - t0
    print(f'  Done in {elapsed:.0f}s ({tf} removed)')

print('All downloads complete.')
"

# Verify extraction
AUDIO_COUNT=$(ls "$PROJECT_ROOT/data/processed/audio/"*.wav 2>/dev/null | wc -l)
LABEL_COUNT=$(ls "$PROJECT_ROOT/data/processed/labels/"*.csv 2>/dev/null | wc -l)
echo ""
echo "=== Post-extraction ==="
echo "  Audio files: $AUDIO_COUNT"
echo "  Label files: $LABEL_COUNT"

if [ "$AUDIO_COUNT" -eq 0 ]; then
    echo "FATAL: No audio files found after extraction!"
    exit 1
fi

# Rebuild splits
echo "Rebuilding train/val/test splits..."
python scripts/build_dataset.py --root "$PROJECT_ROOT" --steps split

echo ""
echo "=== Dataset ready — $(date) ==="
echo "You can now run: sbatch run.sh"
