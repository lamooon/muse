#!/bin/bash
#SBATCH --job-name=vocal_v9
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mem=32G

# run_v9.sh — v9 eval-only: Phase 1 ablation (A1-A4) + Phase 2 AbS ablation (B1-B4) + upload
#
# v9 = v8.1 best.pt + inference-time improvements (NO retraining):
#   - Expected-value F0 from softmax (continuous pitch)
#   - Viterbi pitch tracking (89 states: 88 pitch + 1 unvoiced)
#   - RPA/RCA metrics (proper CREPE comparison)
#   - Harmonic peak scoring for AbS (replaces chroma)
#   - Two-pass AbS: octave correction → fine pitch tuning
#
# Target: RPA > 81.61% (beat CREPE), AbS delta > +0.01 note F1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass
pip install mir_eval --quiet 2>/dev/null
ulimit -n 65536

LOG_FILE="debugs/v9_$(date +%Y%m%d_%H%M%S).log"
V9_DIR="outputs/v9"
CKPT="outputs/v8/best.pt"  # v8.1 best checkpoint
mkdir -p debugs "$V9_DIR"

echo "=== V9 Evaluation — $(date) ===" | tee "$LOG_FILE"

# Verify checkpoint
if [ ! -f "$CKPT" ]; then
    echo "FATAL: No v8.1 checkpoint at $CKPT" | tee -a "$LOG_FILE"
    exit 1
fi

# Common args
COMMON="--eval_only --checkpoint $CKPT --hop_length 240 --onset_threshold 0.5 --data_dir ./data --output_dir $V9_DIR"

# ─── Phase 1: Ablation A1-A4 ─────────────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 1: Ablation Experiments ===" | tee -a "$LOG_FILE"

# A0: Baseline (v8.1 argmax, no Viterbi, no expected-value)
echo "" >> "$LOG_FILE"
echo "--- A0: Baseline (v8.1 argmax) ---" | tee -a "$LOG_FILE"
python train.py $COMMON --per_dataset --no_viterbi --no_expected_value >> "$LOG_FILE" 2>&1

# A1: Expected-value only (no Viterbi)
echo "" >> "$LOG_FILE"
echo "--- A1: Expected-value F0 only (no Viterbi) ---" | tee -a "$LOG_FILE"
python train.py $COMMON --per_dataset --no_viterbi >> "$LOG_FILE" 2>&1

# A2: Viterbi only (integer bins, no expected-value sub-semitone refinement)
echo "" >> "$LOG_FILE"
echo "--- A2: Viterbi only (integer bins) ---" | tee -a "$LOG_FILE"
python train.py $COMMON --per_dataset --no_expected_value >> "$LOG_FILE" 2>&1

# A3: Full Phase 1 (Viterbi + expected-value)
echo "" >> "$LOG_FILE"
echo "--- A3: Full Phase 1 (Viterbi + expected-value) ---" | tee -a "$LOG_FILE"
python train.py $COMMON --per_dataset >> "$LOG_FILE" 2>&1

# A4: Voicing threshold sweep
echo "" >> "$LOG_FILE"
echo "--- A4: Voicing threshold sweep ---" | tee -a "$LOG_FILE"
for thresh in 0.15 0.20 0.25 0.30 0.35 0.40 0.45; do
    echo "  frame_thresh=$thresh" >> "$LOG_FILE"
    python train.py $COMMON --frame_threshold $thresh >> "$LOG_FILE" 2>&1
done

# ─── Phase 2: AbS Ablation B1-B4 ─────────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 2: AbS Ablation Experiments ===" | tee -a "$LOG_FILE"

# B1: Harmonics scoring + integer perturbations (legacy ±1 semitone only)
# Note: this uses the old perturb_note_pitch inside refine, so we pass refine_scoring=harmonics
# but the two-pass loop already handles this (Pass 1 = octave, Pass 2 = fine)
echo "" >> "$LOG_FILE"
echo "--- B1: Harmonics + two-pass ---" | tee -a "$LOG_FILE"
python train.py $COMMON --per_dataset --refine --refine_iter 3 --refine_scoring harmonics >> "$LOG_FILE" 2>&1

# B4: Chroma scoring (legacy, for comparison)
echo "" >> "$LOG_FILE"
echo "--- B4: Chroma + two-pass (control) ---" | tee -a "$LOG_FILE"
python train.py $COMMON --per_dataset --refine --refine_iter 3 --refine_scoring chroma >> "$LOG_FILE" 2>&1

# ─── Phase 3: Upload v9 to HuggingFace ───────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Phase 3: Upload v9 to HuggingFace ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

# Upload log file
log_file = '$LOG_FILE'
if os.path.exists(log_file):
    log_name = os.path.basename(log_file)
    print(f'Uploading {log_name}...')
    api.upload_file(
        path_or_fileobj=log_file,
        path_in_repo=f'logs/v9/{log_name}',
        repo_id=repo,
        repo_type='dataset',
    )
    print(f'  Done: logs/v9/{log_name}')

# Upload test results if generated
results_file = os.path.join('$V9_DIR', 'test_results.json')
if os.path.exists(results_file):
    print('Uploading test_results.json...')
    api.upload_file(
        path_or_fileobj=results_file,
        path_in_repo='checkpoints/v9/test_results.json',
        repo_id=repo,
        repo_type='dataset',
    )
    print('  Done: checkpoints/v9/test_results.json')

print('v9 uploaded.')
" >> "$LOG_FILE" 2>&1

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
