#!/bin/bash
#SBATCH --job-name=chord-mert
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p checkpoints logs

# Activate venv if exists
[ -f venv/bin/activate ] && source venv/bin/activate

# Download dataset from HuggingFace
DATA_DIR="${TMPDIR:-/tmp}/chord_data"
echo "Downloading dataset..."
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='lamooon/chords-isophonics', repo_type='dataset', local_dir='${DATA_DIR}')
print('Done.')
"

# Train MERT
echo "Starting MERT training..."
python train.py --model mert --preextracted "$DATA_DIR" --device cuda

echo "Training complete! Checkpoints:"
ls -la checkpoints/
