#!/bin/bash
#SBATCH --job-name=vocal_v6
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G

# run.sh — vocal transcription: eval v5 best → retrain v6 → upload to HF

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

cleanup_shm() {
    rm -f /dev/shm/torch_* 2>/dev/null
}

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass

# ─── Install dependencies ────────────────────────────
pip install mir_eval --quiet 2>/dev/null

ulimit -n 65536

# ─── Verify data exists ──────────────────────────────
if [ ! -d "$PROJECT_ROOT/data/processed/audio" ] || [ -z "$(ls $PROJECT_ROOT/data/processed/audio/*.wav 2>/dev/null)" ]; then
    echo "FATAL: No data found at $PROJECT_ROOT/data/processed/audio/"
    echo "Run 'bash download_data.sh' first to download the dataset."
    exit 1
fi

SAVE_DIR="outputs"
LOG_FILE="debugs/train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$SAVE_DIR" debugs

echo "Logging to $LOG_FILE"
echo "Started at $(date)" >> "$LOG_FILE"

# ─── Phase 1: Eval v3 checkpoint ─────────────────────
if [ -f "$SAVE_DIR/best.pt" ]; then
    echo "=== Phase 1: Eval v5 best.pt ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$SAVE_DIR/best.pt" \
        --per_dataset \
        --data_dir ./data \
        --output_dir "$SAVE_DIR" \
        >> "$LOG_FILE" 2>&1
    echo "Phase 1 eval complete. Check $LOG_FILE for results." | tee -a "$LOG_FILE"
    echo "" >> "$LOG_FILE"
fi

# ─── Phase 2: Retrain v6 ─────────────────────────────
# Changes: onset loss normalization (onset gradient was 100x weaker than pitch),
#          positive-sample onset BCE, wider NMS (9 frames), onset_threshold=0.4
echo "=== Phase 2: Retrain v6 ===" | tee -a "$LOG_FILE"

# Archive v3 checkpoint before retraining
if [ -f "$SAVE_DIR/best.pt" ] && [ ! -f "$SAVE_DIR/v5_best.pt" ]; then
    cp "$SAVE_DIR/best.pt" "$SAVE_DIR/v5_best.pt"
    echo "Archived v3 best.pt → v5_best.pt" >> "$LOG_FILE"
fi

# Remove last.pt to start fresh
rm -f "$SAVE_DIR/last.pt"

MAX_RESTARTS=20

for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== Run $i / $MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"

    cleanup_shm

    RESUME_FLAG=""
    if [ -f "$SAVE_DIR/last.pt" ]; then
        RESUME_FLAG="--checkpoint $SAVE_DIR/last.pt"
        echo "Resuming from $SAVE_DIR/last.pt" >> "$LOG_FILE"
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
        --onset_threshold 0.4 \
        --fp16 \
        --augment \
        --num_workers 4 \
        --data_dir ./data \
        --output_dir "$SAVE_DIR" \
        --patience 5 \
        --datasets mir_st500 dali medleydb \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "Training finished successfully at $(date)" >> "$LOG_FILE"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    FATAL=false

    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        FATAL=true
    fi

    if [ "$FATAL" = true ]; then
        echo "" >> "$LOG_FILE"
        echo "FATAL ERROR detected — cancelling job to save GPU quota." >> "$LOG_FILE"
        echo "Last error: $(tail -5 "$LOG_FILE")" >> "$LOG_FILE"
        scancel -u $USER
        exit 1
    fi

    echo "Transient crash (exit code $EXIT_CODE). Waiting 15s before restart..." >> "$LOG_FILE"
    cleanup_shm
    sleep 15
done

# ─── Phase 3.0: Final eval ───────────────────────────
echo "=== Phase 3.0: Final eval ===" | tee -a "$LOG_FILE"
python train.py \
    --eval_only \
    --checkpoint "$SAVE_DIR/best.pt" \
    --per_dataset \
    --data_dir ./data \
    --output_dir "$SAVE_DIR" \
    >> "$LOG_FILE" 2>&1

# ─── Phase 3.1: AbS refinement ──────────────────────
echo "=== Phase 3.1: Analysis-by-Synthesis refinement ===" | tee -a "$LOG_FILE"
python train.py \
    --eval_only \
    --checkpoint "$SAVE_DIR/best.pt" \
    --per_dataset \
    --refine \
    --refine_iter 3 \
    --data_dir ./data \
    --output_dir "$SAVE_DIR" \
    >> "$LOG_FILE" 2>&1

# ─── Phase 4: Upload checkpoints to HuggingFace ─────
echo "=== Phase 4: Upload to HuggingFace ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

for fname in ['best.pt', 'config.json', 'training_log.jsonl']:
    local = os.path.join('$SAVE_DIR', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/v6/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/v3/{fname}')

print('All checkpoints uploaded to HuggingFace.')
" >> "$LOG_FILE" 2>&1

echo "Script ended at $(date)" >> "$LOG_FILE"
echo "=== All done ===" | tee -a "$LOG_FILE"
