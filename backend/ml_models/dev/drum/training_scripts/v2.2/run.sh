#!/bin/bash
#SBATCH --job-name=drum_v2.2
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G

# run.sh — auto-restarting SLURM training for drum_train_v2.2
# Only restarts on transient errors (curl/network). Cancels on fatal errors.

cleanup_shm() {
    rm -f /dev/shm/torch_* 2>/dev/null
}

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass

ulimit -n 65536

SAVE_DIR="checkpoints_v2.2"
LOG_FILE="train_$(date +%Y%m%d_%H%M%S).log"
MAX_RESTARTS=20

echo "Logging to $LOG_FILE"
echo "Started at $(date)" >> "$LOG_FILE"

for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== Run $i / $MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"

    cleanup_shm

    RESUME_FLAG=""
    if [ -f "$SAVE_DIR/ckpt_latest.pt" ]; then
        RESUME_FLAG="--resume $SAVE_DIR/ckpt_latest.pt"
        echo "Resuming from $SAVE_DIR/ckpt_latest.pt" >> "$LOG_FILE"
    fi

    python drum_train_v2.2.py \
        --use_hf \
        --beats_ckpt "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt" \
        --oneshots_dir "DrumOneShots" \
        --save_dir "$SAVE_DIR" \
        --freeze_layers 8 \
        --onset_weight 100 \
        $RESUME_FLAG \
        --batch_size 16 \
        --num_workers 0 \
        --epochs 100 \
        --device cuda \
        --use_abs \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "Training finished successfully at $(date)" >> "$LOG_FILE"
        break
    fi

    # Check if the error is fatal (not worth retrying)
    LAST_ERROR=$(tail -20 "$LOG_FILE")
    FATAL=false

    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        FATAL=true
    fi

    if [ "$FATAL" = true ]; then
        echo "" >> "$LOG_FILE"
        echo "🛑 FATAL ERROR detected — cancelling job to save GPU quota." >> "$LOG_FILE"
        echo "Last error: $(tail -5 "$LOG_FILE")" >> "$LOG_FILE"
        scancel -u $USER
        exit 1
    fi

    # Transient error (curl/network) — safe to retry
    echo "Transient crash (exit code $EXIT_CODE). Waiting 15s before restart..." >> "$LOG_FILE"
    cleanup_shm
    sleep 15
done

echo "Script ended at $(date)" >> "$LOG_FILE"
