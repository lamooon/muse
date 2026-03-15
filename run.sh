#!/bin/bash
#SBATCH --job-name=chord-mert
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G

# run.sh — MERT chord recognition: download data → train → upload to HF

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass

# ─── Install dependencies ────────────────────────────
pip install -r requirements.txt --quiet 2>/dev/null

SAVE_DIR="checkpoints"
LOG_FILE="train_$(date +%Y%m%d_%H%M%S).log"
DATA_DIR="${TMPDIR:-/tmp}/chord_data"
mkdir -p "$SAVE_DIR"

echo "Logging to $LOG_FILE"
echo "Started at $(date)" >> "$LOG_FILE"

# ─── Phase 1: Download dataset from HuggingFace ─────
echo "=== Phase 1: Download dataset ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='lamooon/chords-isophonics', repo_type='dataset', local_dir='${DATA_DIR}')
print('Done.')
" >> "$LOG_FILE" 2>&1

# ─── Phase 2: Train MERT ─────────────────────────────
echo "=== Phase 2: Train MERT ===" | tee -a "$LOG_FILE"

MAX_RESTARTS=5

for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== Run $i / $MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"

    RESUME_FLAG=""
    if [ -f "$SAVE_DIR/latest.pt" ]; then
        RESUME_FLAG="--resume $SAVE_DIR/latest.pt"
        echo "Resuming from $SAVE_DIR/latest.pt" >> "$LOG_FILE"
    fi

    python train.py \
        --model mert \
        --preextracted "$DATA_DIR" \
        --device cuda \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "Training finished successfully at $(date)" >> "$LOG_FILE"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    FATAL=false

    if echo "$LAST_ERROR" | grep -qiE "CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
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
    sleep 15
done

# ─── Phase 3: Upload checkpoints to HuggingFace ─────
echo "=== Phase 3: Upload to HuggingFace ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import HfApi
import os

api = HfApi()
repo = 'lamooon/chords-isophonics'
save_dir = '$SAVE_DIR'

for fname in ['best.pt', 'latest.pt']:
    local = os.path.join(save_dir, fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/{fname}')

print('Checkpoints uploaded to HuggingFace.')
" >> "$LOG_FILE" 2>&1

echo "Script ended at $(date)" >> "$LOG_FILE"
echo "=== All done ===" | tee -a "$LOG_FILE"
