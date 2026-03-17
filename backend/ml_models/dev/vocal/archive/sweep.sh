#!/bin/bash
#SBATCH --job-name=vocal_sweep
#SBATCH --output=slurm_sweep_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass

# ─── Sweep Configs ────────────────────────────────────
# Each row: NAME W_ONSET W_FRAME FOCAL_ALPHA ONSET_THRESH LR ENCODER_LR EPOCHS
CONFIGS=(
  "baseline        1.0  0.5  0.85  0.45  1e-3  1e-5  30"
  "onset_w5        5.0  0.5  0.85  0.35  1e-3  1e-5  30"
  "onset_w10       10.0 0.5  0.85  0.35  1e-3  1e-5  30"
  "focal_a95       5.0  0.5  0.95  0.35  1e-3  1e-5  30"
  "low_thresh      5.0  0.5  0.85  0.25  1e-3  1e-5  30"
  "lr_slow         5.0  0.5  0.85  0.35  5e-4  5e-6  30"
  "frame_w1        5.0  1.0  0.85  0.35  1e-3  1e-5  30"
)

SWEEP_DIR="$PROJECT_ROOT/sweep_results"
mkdir -p "$SWEEP_DIR"

echo "Starting sweep at $(date)"
echo "Configs: ${#CONFIGS[@]}"

for config_line in "${CONFIGS[@]}"; do
    read -r NAME W_ONSET W_FRAME FOCAL_ALPHA ONSET_THRESH LR ENCODER_LR EPOCHS <<< "$config_line"

    OUT_DIR="$SWEEP_DIR/$NAME"

    # Skip if already completed
    if [ -f "$OUT_DIR/done.txt" ]; then
        echo "[$NAME] Already done, skipping."
        continue
    fi

    mkdir -p "$OUT_DIR"
    echo "[$NAME] Starting: w_onset=$W_ONSET w_frame=$W_FRAME focal_alpha=$FOCAL_ALPHA onset_thresh=$ONSET_THRESH lr=$LR encoder_lr=$ENCODER_LR epochs=$EPOCHS"

    python train.py \
        --encoder "m-a-p/MERT-v1-95M" \
        --epochs "$EPOCHS" \
        --batch_size 2 \
        --accumulate_grad 8 \
        --segment_length 5.0 \
        --lr "$LR" \
        --encoder_lr "$ENCODER_LR" \
        --warmup_epochs 2 \
        --w_onset "$W_ONSET" \
        --w_frame "$W_FRAME" \
        --focal_alpha "$FOCAL_ALPHA" \
        --onset_threshold "$ONSET_THRESH" \
        --fp16 \
        --augment \
        --num_workers 4 \
        --data_dir ./data \
        --output_dir "$OUT_DIR" \
        --patience 7 \
        > "$OUT_DIR/train.log" 2>&1

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "done" > "$OUT_DIR/done.txt"
        # Extract final metrics
        BEST_F1=$(grep "best onset F1" "$OUT_DIR/train.log" | tail -1)
        echo "[$NAME] Finished. $BEST_F1"
    else
        echo "[$NAME] FAILED (exit $EXIT_CODE). See $OUT_DIR/train.log"
        tail -5 "$OUT_DIR/train.log"
    fi

    echo ""
done

# ─── Summary ──────────────────────────────────────────
echo ""
echo "============================================================"
echo "SWEEP SUMMARY"
echo "============================================================"

printf "%-16s %-10s %-10s %-10s %-10s %-10s\n" "CONFIG" "ONSET_F1" "ONSET_P" "ONSET_R" "PITCH_ACC" "FRAME_F1"
echo "------------------------------------------------------------------------"

for config_line in "${CONFIGS[@]}"; do
    read -r NAME _ <<< "$config_line"
    OUT_DIR="$SWEEP_DIR/$NAME"
    if [ -f "$OUT_DIR/train.log" ]; then
        # Get the best epoch's val metrics (last "New best" or final epoch)
        ONSET_F1=$(grep "Onset F1" "$OUT_DIR/train.log" | tail -1 | grep -oP '0\.\d+' | head -1)
        ONSET_P=$(grep "Onset F1" "$OUT_DIR/train.log" | tail -1 | grep -oP 'P=\K0\.\d+')
        ONSET_R=$(grep "Onset F1" "$OUT_DIR/train.log" | tail -1 | grep -oP 'R=\K0\.\d+')
        PITCH=$(grep "Pitch Acc" "$OUT_DIR/train.log" | tail -1 | grep -oP '0\.\d+')
        FRAME=$(grep "Frame F1" "$OUT_DIR/train.log" | tail -1 | grep -oP '0\.\d+')
        printf "%-16s %-10s %-10s %-10s %-10s %-10s\n" "$NAME" "${ONSET_F1:-N/A}" "${ONSET_P:-N/A}" "${ONSET_R:-N/A}" "${PITCH:-N/A}" "${FRAME:-N/A}"
    else
        printf "%-16s %-10s\n" "$NAME" "NOT RUN"
    fi
done

echo ""
echo "Sweep finished at $(date)"
