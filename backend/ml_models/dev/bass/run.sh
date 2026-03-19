#!/bin/bash
#SBATCH --job-name=bass_v4
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=40G

# run.sh — Bass V4 training (MERT-330M + isolated Slakh stems from HF) → eval → upload
#
# Usage:
#   cd backend/ml_models/dev/bass && sbatch run.sh
#
# Before running: on the login node (CPU), pre-download data:
#   python slakh_bass_extract_upload.py   (uploads Slakh bass stems to HF)
# Both can run simultaneously — training skips files not yet uploaded.
#
# Expects:
#   - conda env "bass" with: torch, torchaudio, transformers, huggingface_hub,
#     pretty_midi, soundfile, librosa, mir_eval, pyyaml, scipy, numpy
#   - HF_TOKEN env var set (write access to lamooon/u3571824-fyp-backup)

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

cleanup_shm() { rm -f /dev/shm/torch_* 2>/dev/null; }

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass
pip install mir_eval huggingface_hub --quiet 2>/dev/null
ulimit -n 65536

LOG_FILE="train_v4_$(date +%Y%m%d_%H%M%S).log"
mkdir -p checkpoints_v4

echo "=== Bass V4 Training — $(date) ===" | tee -a "$LOG_FILE"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')" | tee -a "$LOG_FILE"
echo "  Project root: $PROJECT_ROOT" | tee -a "$LOG_FILE"

# ─── Phase 1: Bass V4 Training (streams Slakh from HF) ───────────────────────
echo "" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
echo "=== Phase 1: Bass V4 Training ===" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

MAX_RESTARTS=10
for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== V4 Run $i/$MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"
    cleanup_shm

    RESUME_FLAG=""
    if [ -f "checkpoints_v4/latest_v4.pt" ]; then
        RESUME_FLAG="--resume checkpoints_v4/latest_v4.pt"
        echo "Resuming from checkpoints_v4/latest_v4.pt" >> "$LOG_FILE"
    fi

    python training_scripts/bass_train_v4_hf.py \
        --output_dir checkpoints_v4 \
        --epochs 50 \
        --batch_size 8 \
        --grad_accum 4 \
        --lr 1e-4 \
        --patience 8 \
        --num_workers 4 \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "Bass V4 training finished at $(date)" >> "$LOG_FILE"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        echo "FATAL ERROR in bass V4 — stopping." >> "$LOG_FILE"
        echo "Last error:" >> "$LOG_FILE"
        tail -5 "$LOG_FILE" >> "$LOG_FILE"
        break
    fi

    echo "Transient crash (exit $EXIT_CODE). Retrying in 15s..." >> "$LOG_FILE"
    cleanup_shm; sleep 15
done

# ─── Phase 2: Evaluate on Slakh test set ──────────────────────────────────────
if [ -f "checkpoints_v4/best_v4.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
    echo "=== Phase 2: Evaluate bass on Slakh test ===" | tee -a "$LOG_FILE"
    echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

    python ../evaluate_slakh.py \
        --instrument bass \
        --weights checkpoints_v4/best_v4.pt \
        --max_tracks 50 \
        --output checkpoints_v4/eval_results.json \
        >> "$LOG_FILE" 2>&1

    echo "Bass evaluation complete." | tee -a "$LOG_FILE"
else
    echo "WARNING: No bass V4 checkpoint produced." | tee -a "$LOG_FILE"
fi

# ─── Phase 3: Upload to HuggingFace ──────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 3: Upload to HuggingFace ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/u3571824-fyp-backup'
import os

for fname in ['best_v4.pt', 'latest_v4.pt']:
    local = os.path.join('checkpoints_v4', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'bass_checkpoints_v4/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done')

# Upload eval results + logs
for extra in ['eval_results.json', 'slakh_bass_manifest.json']:
    local = os.path.join('checkpoints_v4', extra)
    if os.path.exists(local):
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'bass_checkpoints_v4/{extra}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'Uploaded {extra}')

# Upload training log
import glob as _glob
for logf in _glob.glob('train_v4_*.log'):
    api.upload_file(
        path_or_fileobj=logf,
        path_in_repo=f'bass_checkpoints_v4/{logf}',
        repo_id=repo,
        repo_type='dataset',
    )
    print(f'Uploaded {logf}')

print('All uploads complete.')
" >> "$LOG_FILE" 2>&1

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
