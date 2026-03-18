#!/bin/bash
#SBATCH --job-name=vocal_v8.1
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G

# run_v8.sh — v8.1 training → eval → AbS → HF upload
#
# v8.1 changes from v8:
#   1. Epochs 20 → 40 (v8 was still improving at epoch 20, val note F1 climbing)
#
# v8 changes from v7:
#   1. Select best model by note F1 (was onset F1 — v7 threw away good checkpoints)
#   2. Segment 3.0s → 5.0s (more musical context for MERT + onset patterns)
#   3. Onset conv residual scaled 0.1x (prevent skip connection drowning conv signal)
#   4. batch=1, accum=16 (compensate for longer segments at 100fps)
#   5. 100fps (hop=240) carried from v7

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

cleanup_shm() { rm -f /dev/shm/torch_* 2>/dev/null; }

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass
pip install mir_eval --quiet 2>/dev/null
ulimit -n 65536

LOG_FILE="debugs/v8.1_$(date +%Y%m%d_%H%M%S).log"
mkdir -p debugs outputs/v8

echo "=== V8.1 Training — $(date) ===" | tee -a "$LOG_FILE"

# Verify data
if [ ! -d "$PROJECT_ROOT/data/processed/audio" ] || [ -z "$(ls $PROJECT_ROOT/data/processed/audio/*.wav 2>/dev/null)" ]; then
    echo "FATAL: No data. Run download_data.sh first." | tee -a "$LOG_FILE"
    exit 1
fi

# ─── Phase 1: V8 Training ────────────────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
echo "=== Phase 1: V8 Training (note F1 selection, seg=5s, scaled onset conv) ===" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

V8_DIR="outputs/v8"

MAX_RESTARTS=20
for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== V8 Run $i/$MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"
    cleanup_shm

    RESUME_FLAG=""
    if [ -f "$V8_DIR/last.pt" ]; then
        RESUME_FLAG="--checkpoint $V8_DIR/last.pt"
        echo "Resuming from $V8_DIR/last.pt" >> "$LOG_FILE"
    fi

    python train.py \
        --encoder "m-a-p/MERT-v1-95M" \
        --epochs 40 \
        --batch_size 1 \
        --accumulate_grad 16 \
        --segment_length 5.0 \
        --hop_length 240 \
        --lr 3e-4 \
        --encoder_lr 1e-5 \
        --warmup_epochs 2 \
        --w_onset 15.0 \
        --onset_threshold 0.5 \
        --fp16 \
        --augment \
        --num_workers 4 \
        --data_dir ./data \
        --output_dir "$V8_DIR" \
        --patience 7 \
        --datasets mir_st500 dali medleydb \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "V8 training finished at $(date)" >> "$LOG_FILE"
        rm -f "$V8_DIR/last.pt"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        echo "FATAL ERROR in v8 — stopping." >> "$LOG_FILE"
        break
    fi

    echo "Transient crash (exit $EXIT_CODE). Retrying in 15s..." >> "$LOG_FILE"
    cleanup_shm; sleep 15
done

# ─── Phase 2: V8 Full Eval ───────────────────────────────────────────────────
if [ -f "$V8_DIR/best.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 2: V8 Full Eval ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V8_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold 0.5 \
        --data_dir ./data \
        --output_dir "$V8_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Phase 3: V8 AbS Refinement ──────────────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 3: V8 AbS Refinement ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V8_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold 0.5 \
        --refine \
        --refine_iter 3 \
        --data_dir ./data \
        --output_dir "$V8_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Phase 4: Upload v8 to HuggingFace ───────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 4: Upload v8 to HuggingFace ===" | tee -a "$LOG_FILE"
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
print('v8 uploaded.')
" >> "$LOG_FILE" 2>&1
else
    echo "WARNING: V8 training produced no checkpoint." | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
