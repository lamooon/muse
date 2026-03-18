#!/bin/bash
#SBATCH --job-name=vocal_v8_eval
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G

# run_v8_eval.sh — eval-only on existing v8 best.pt
# Runs Phase 2 (full eval) + Phase 3 (AbS) + Phase 4 (upload)
# Use this to test inference-time changes (e.g. pitch smoothing) without retraining.

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

V8_DIR="outputs/v8"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="debugs/v8_eval_${TIMESTAMP}.log"
mkdir -p debugs

echo "=== V8 Eval-Only — $(date) ===" | tee "$LOG_FILE"

if [ ! -f "$V8_DIR/best.pt" ]; then
    echo "ERROR: $V8_DIR/best.pt not found. Run full training first." | tee -a "$LOG_FILE"
    exit 1
fi

# ─── Phase 2: Full Eval ───────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 2: Full Eval ===" | tee -a "$LOG_FILE"
python train.py \
    --eval_only \
    --checkpoint "$V8_DIR/best.pt" \
    --per_dataset \
    --hop_length 240 \
    --onset_threshold 0.5 \
    --data_dir ./data \
    --output_dir "$V8_DIR" \
    >> "$LOG_FILE" 2>&1

# ─── Phase 3: AbS Refinement ─────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 3: AbS Refinement ===" | tee -a "$LOG_FILE"
python train.py \
    --eval_only \
    --checkpoint "$V8_DIR/best.pt" \
    --per_dataset \
    --refine \
    --refine_iter 3 \
    --hop_length 240 \
    --onset_threshold 0.5 \
    --data_dir ./data \
    --output_dir "$V8_DIR" \
    >> "$LOG_FILE" 2>&1

# ─── Phase 4: Upload to HuggingFace ──────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 4: Upload to HuggingFace ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

for fname in ['best.pt', 'config.json', 'training_log.jsonl']:
    local = os.path.join('$V8_DIR', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/v8/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/v8/{fname}')

log_file = '$LOG_FILE'
if os.path.exists(log_file):
    log_name = os.path.basename(log_file)
    print(f'Uploading {log_name}...')
    api.upload_file(
        path_or_fileobj=log_file,
        path_in_repo=f'logs/v8/{log_name}',
        repo_id=repo,
        repo_type='dataset',
    )
    print(f'  Done: logs/v8/{log_name}')
print('v8 eval results uploaded.')
" >> "$LOG_FILE" 2>&1

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
