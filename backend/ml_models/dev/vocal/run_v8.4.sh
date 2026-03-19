#!/bin/bash
#SBATCH --job-name=vocal_v8.4
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=15:00:00
#SBATCH --mem=32G

# run_v8.4.sh — v8.4 training → eval → AbS → HF upload
#
# v8.4 changes from v8.1:
#   1. Gaussian pitch label smoothing (sigma=1.0) — CREPE-style, penalises
#      nearby semitone errors less than distant ones
#   2. Epochs 40 → 60, patience 7 → 10 (more room to converge with new loss)
#   3. All other params identical to v8.1 (dropout=0.1, w_pitch=1.0, frame_threshold=0.25)
#
# Target: beat CREPE RPA 81.61% on MIR-ST500

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

cleanup_shm() { rm -f /dev/shm/torch_* 2>/dev/null; }

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass
pip install mir_eval --quiet 2>/dev/null
ulimit -n 65536

LOG_FILE="debugs/v8.4_$(date +%Y%m%d_%H%M%S).log"
V84_DIR="outputs/v8.4"
mkdir -p debugs "$V84_DIR"

echo "=== V8.4 Training — $(date) ===" | tee "$LOG_FILE"

# Verify data
if [ ! -d "$PROJECT_ROOT/data/processed/audio" ] || [ -z "$(ls $PROJECT_ROOT/data/processed/audio/*.wav 2>/dev/null)" ]; then
    echo "FATAL: No data. Run download_data.sh first." | tee -a "$LOG_FILE"
    exit 1
fi

# ─── Phase 1: V8.4 Training ──────────────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 1: V8.4 Training (Gaussian pitch smoothing sigma=1.0, epochs=60) ===" | tee -a "$LOG_FILE"

MAX_RESTARTS=20
for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== V8.4 Run $i/$MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"
    cleanup_shm

    RESUME_FLAG=""
    if [ -f "$V84_DIR/last.pt" ]; then
        RESUME_FLAG="--checkpoint $V84_DIR/last.pt"
        echo "Resuming from $V84_DIR/last.pt" >> "$LOG_FILE"
    fi

    python train.py \
        --encoder "m-a-p/MERT-v1-95M" \
        --epochs 60 \
        --batch_size 1 \
        --accumulate_grad 16 \
        --segment_length 5.0 \
        --hop_length 240 \
        --lr 3e-4 \
        --encoder_lr 1e-5 \
        --warmup_epochs 2 \
        --w_onset 15.0 \
        --onset_threshold 0.5 \
        --pitch_sigma 1.0 \
        --fp16 \
        --augment \
        --num_workers 4 \
        --data_dir ./data \
        --output_dir "$V84_DIR" \
        --patience 10 \
        --datasets mir_st500 dali medleydb \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "V8.4 training finished at $(date)" >> "$LOG_FILE"
        rm -f "$V84_DIR/last.pt"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        echo "FATAL ERROR in v8.4 — stopping." >> "$LOG_FILE"
        break
    fi

    echo "Transient crash (exit $EXIT_CODE). Retrying in 15s..." >> "$LOG_FILE"
    cleanup_shm; sleep 15
done

# ─── Phase 2: V8.4 Full Eval ─────────────────────────────────────────────────
if [ -f "$V84_DIR/best.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 2: V8.4 Full Eval ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V84_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold 0.5 \
        --data_dir ./data \
        --output_dir "$V84_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Phase 3: V8.4 AbS Refinement ────────────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 3: V8.4 AbS Refinement ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V84_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold 0.5 \
        --refine \
        --refine_iter 3 \
        --data_dir ./data \
        --output_dir "$V84_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Phase 4: Upload v8.4 to HuggingFace ─────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 4: Upload v8.4 to HuggingFace ===" | tee -a "$LOG_FILE"
    python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

for fname in ['best.pt', 'config.json', 'training_log.jsonl']:
    local = os.path.join('$V84_DIR', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/v8.4/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/v8.4/{fname}')

log_file = '$LOG_FILE'
if os.path.exists(log_file):
    log_name = os.path.basename(log_file)
    print(f'Uploading {log_name}...')
    api.upload_file(
        path_or_fileobj=log_file,
        path_in_repo=f'logs/v8.4/{log_name}',
        repo_id=repo,
        repo_type='dataset',
    )
    print(f'  Done: logs/v8.4/{log_name}')
print('v8.4 uploaded.')
" >> "$LOG_FILE" 2>&1
else
    echo "WARNING: V8.4 training produced no checkpoint." | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
