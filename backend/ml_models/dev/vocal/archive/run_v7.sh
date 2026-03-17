#!/bin/bash
#SBATCH --job-name=vocal_v7
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G

# run_v7.sh — v5 AbS re-run (correct hop) → v7 training → v7 eval → v7 AbS → HF upload
#
# v7 changes:
#   1. Onset head with temporal conv (±2 frame context via Conv1d k=5)
#   2. DALI label quality filter (min 10 notes, avg dur ≥ 80ms, density ≤ 15/s)
#   3. fps-aware post-processing (sigma, median, NMS scale with temporal resolution)
#   4. 100fps (hop=240, seg=3.0s) from v6
#   5. Best sweep params: w_onset=15, lr=3e-4, threshold=0.5

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

cleanup_shm() { rm -f /dev/shm/torch_* 2>/dev/null; }

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass
pip install mir_eval --quiet 2>/dev/null
ulimit -n 65536

LOG_FILE="debugs/v7_$(date +%Y%m%d_%H%M%S).log"
mkdir -p debugs outputs/v7

echo "=== V7 Training — $(date) ===" | tee -a "$LOG_FILE"

# Verify data
if [ ! -d "$PROJECT_ROOT/data/processed/audio" ] || [ -z "$(ls $PROJECT_ROOT/data/processed/audio/*.wav 2>/dev/null)" ]; then
    echo "FATAL: No data. Run download_data.sh first." | tee -a "$LOG_FILE"
    exit 1
fi

# ─── Phase 0: Re-run v5 AbS with correct hop_length ──────────────────────────
V5_BEST="outputs/sweep_v5_w30_lr3e4"
if [ -f "$V5_BEST/best.pt" ]; then
    echo "=== Phase 0: V5 AbS re-run (hop=480) ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V5_BEST/best.pt" \
        --per_dataset \
        --hop_length 480 \
        --refine \
        --refine_iter 5 \
        --data_dir ./data \
        --output_dir "$V5_BEST" \
        >> "$LOG_FILE" 2>&1
    echo "V5 AbS complete." | tee -a "$LOG_FILE"
fi

# ─── Phase 1: V7 Training ────────────────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
echo "=== Phase 1: V7 Training (100fps, onset conv, DALI filter) ===" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

V7_DIR="outputs/v7"

MAX_RESTARTS=20
for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== V7 Run $i/$MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"
    cleanup_shm

    RESUME_FLAG=""
    if [ -f "$V7_DIR/last.pt" ]; then
        RESUME_FLAG="--checkpoint $V7_DIR/last.pt"
        echo "Resuming from $V7_DIR/last.pt" >> "$LOG_FILE"
    fi

    python train.py \
        --encoder "m-a-p/MERT-v1-95M" \
        --epochs 20 \
        --batch_size 2 \
        --accumulate_grad 8 \
        --segment_length 3.0 \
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
        --output_dir "$V7_DIR" \
        --patience 5 \
        --datasets mir_st500 dali medleydb \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "V7 training finished at $(date)" >> "$LOG_FILE"
        rm -f "$V7_DIR/last.pt"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        echo "FATAL ERROR in v7 — stopping." >> "$LOG_FILE"
        break
    fi

    echo "Transient crash (exit $EXIT_CODE). Retrying in 15s..." >> "$LOG_FILE"
    cleanup_shm; sleep 15
done

# ─── Phase 2: V7 Full Eval ───────────────────────────────────────────────────
if [ -f "$V7_DIR/best.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 2: V7 Full Eval ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V7_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold 0.5 \
        --data_dir ./data \
        --output_dir "$V7_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Phase 3: V7 AbS Refinement ──────────────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 3: V7 AbS Refinement ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V7_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold 0.5 \
        --refine \
        --refine_iter 5 \
        --data_dir ./data \
        --output_dir "$V7_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Phase 4: Upload v7 to HuggingFace ───────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Phase 4: Upload v7 to HuggingFace ===" | tee -a "$LOG_FILE"
    python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

for fname in ['best.pt', 'config.json', 'training_log.jsonl']:
    local = os.path.join('$V7_DIR', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/v7/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/v7/{fname}')
print('v7 uploaded.')
" >> "$LOG_FILE" 2>&1
else
    echo "WARNING: V7 training produced no checkpoint." | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
