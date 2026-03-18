#!/bin/bash
#SBATCH --job-name=chord-train
#SBATCH --partition=gpu              # ← adjust for your cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

# ====================================================================
# Module loading — adjust these for your cluster's module system
# ====================================================================
# module load python/3.11
# module load cuda/12.1
# module load pytorch/2.0

# ====================================================================
# Configuration — edit these as needed
# ====================================================================
# HuggingFace dataset repos (MERT waveforms vs CRNN log-mel)
MERT_REPO="lamooon/chords-isophonics"
CRNN_REPO="lamooon/chords-isophonics-crnn"
DATA_DIR="${TMPDIR:-/tmp}/chord_data"                 # Fast local storage on compute node
WORK_DIR="$SLURM_SUBMIT_DIR"                         # Project root (where you ran sbatch)
CKPT_DIR="$WORK_DIR/checkpoints"                     # Persistent checkpoint location
CONFIG="$WORK_DIR/config/default.yaml"                # Training config
MODEL="${MODEL:-mert}"                                # Model: crnn or mert
RESUME_CKPT="${RESUME_CKPT:-}"                        # Set to resume: RESUME_CKPT=checkpoints/latest.pt sbatch ...

# ====================================================================
# Setup
# ====================================================================
set -e
cd "$WORK_DIR"
mkdir -p "$CKPT_DIR" logs

echo "============================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $SLURMD_NODENAME"
echo "GPUs:         $CUDA_VISIBLE_DEVICES"
echo "Work dir:     $WORK_DIR"
echo "Data dir:     $DATA_DIR"
echo "Config:       $CONFIG"
echo "============================================"

# Activate virtual environment if it exists
if [ -f "$WORK_DIR/venv/bin/activate" ]; then
    source "$WORK_DIR/venv/bin/activate"
fi

# ====================================================================
# Download dataset from HuggingFace
# ====================================================================
echo ""
# Select the right HF repo based on model type
if [ "$MODEL" = "mert" ]; then
    REPO_ID="${HF_REPO_ID:-$MERT_REPO}"
else
    REPO_ID="${HF_REPO_ID:-$CRNN_REPO}"
fi

echo "Downloading dataset from HuggingFace: $REPO_ID"
python -c "
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='${REPO_ID}',
    repo_type='dataset',
    local_dir='${DATA_DIR}',
)
print(f'Dataset downloaded to: {path}')
"

echo "Dataset contents:"
if [ "$MODEL" = "mert" ]; then
    ls -la "$DATA_DIR/waveforms/train/" 2>/dev/null | head -5 || echo "(no waveforms dir)"
else
    ls -la "$DATA_DIR/features/train/" 2>/dev/null | head -5 || echo "(no features dir)"
fi
echo "..."

# ====================================================================
# Train
# ====================================================================
TRAIN_CMD="python train.py --model $MODEL --preextracted $DATA_DIR --config $CONFIG --device cuda"

if [ -n "$RESUME_CKPT" ] && [ -f "$RESUME_CKPT" ]; then
    echo "Resuming from checkpoint: $RESUME_CKPT"
    TRAIN_CMD="$TRAIN_CMD --resume $RESUME_CKPT"
fi

echo ""
echo "Starting training..."
echo "Command: $TRAIN_CMD"
echo "============================================"
$TRAIN_CMD

echo ""
echo "============================================"
echo "Training complete!"
echo "Checkpoints: $CKPT_DIR/"
ls -la "$CKPT_DIR/"
echo "============================================"
