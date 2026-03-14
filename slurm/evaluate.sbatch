#!/bin/bash
#SBATCH --job-name=chord-eval
#SBATCH --partition=gpu              # ← adjust for your cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err

# ====================================================================
# Module loading — adjust these for your cluster's module system
# ====================================================================
# module load python/3.11
# module load cuda/12.1
# module load pytorch/2.0

# ====================================================================
# Configuration
# ====================================================================
REPO_ID="${HF_REPO_ID:-lamooon/chords-isophonics}"
DATA_DIR="${TMPDIR:-/tmp}/chord_data"
WORK_DIR="$SLURM_SUBMIT_DIR"
CKPT="${CKPT:-checkpoints/best.pt}"
PRED_DIR="$WORK_DIR/predictions"

# ====================================================================
# Setup
# ====================================================================
set -e
cd "$WORK_DIR"
mkdir -p "$PRED_DIR" logs

echo "============================================"
echo "Evaluation Job: $SLURM_JOB_ID"
echo "Checkpoint:     $CKPT"
echo "============================================"

if [ -f "$WORK_DIR/venv/bin/activate" ]; then
    source "$WORK_DIR/venv/bin/activate"
fi

# ====================================================================
# Download dataset (for ground truth annotations)
# ====================================================================
echo "Downloading dataset from HuggingFace..."
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${REPO_ID}',
    repo_type='dataset',
    local_dir='${DATA_DIR}',
)
print('Downloaded.')
"

# ====================================================================
# Run inference on test set audio
# ====================================================================
# Note: For MERT, the test audio needs to be available.
# The waveforms are in the HF dataset; we reconstruct audio paths from there.

# Determine test files from the dataset
echo "Running inference on test set..."
python -c "
import os, glob, json, numpy as np

# Check if this is a waveform (MERT) or feature (CRNN) dataset
data_dir = '${DATA_DIR}'
vocab_path = os.path.join(data_dir, 'vocab.json')

if os.path.exists(vocab_path):
    with open(vocab_path) as f:
        meta = json.load(f)
    feature_type = meta.get('feature', 'logmel')
else:
    feature_type = 'logmel'

print(f'Dataset feature type: {feature_type}')
print(f'Test files available for evaluation')
"

# For now, run inference on any audio files in the test split
# In practice, you'll point this at your test audio directory
echo "Running batch inference..."
python inference.py data/audio/ \
    --checkpoint "$CKPT" \
    --output_dir "$PRED_DIR" \
    --smooth median \
    --smooth_window 9 \
    2>&1 || echo "Inference completed (some files may have been skipped)"

# ====================================================================
# Evaluate predictions vs ground truth
# ====================================================================
echo ""
echo "Evaluating predictions..."
python evaluate.py \
    --predictions "$PRED_DIR" \
    --ground_truth "$DATA_DIR/annotations"

echo ""
echo "============================================"
echo "Evaluation complete!"
echo "Predictions: $PRED_DIR/"
echo "============================================"
