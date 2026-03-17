#!/bin/bash
#SBATCH --job-name=vocal_v5_sweep
#SBATCH --output=slurm_%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G

# sweep_v5.sh — Parameter sweep → v5 AbS → v6 training → v6 AbS → HF upload
#
# Re-entrant: skips training if best.pt exists, skips eval if test_results.json exists.
# Continues from wherever the last run was killed.

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"

cleanup_shm() { rm -f /dev/shm/torch_* 2>/dev/null; }

source ~/anaconda3/etc/profile.d/conda.sh
conda activate bass
pip install mir_eval --quiet 2>/dev/null
ulimit -n 65536

LOG_FILE="debugs/sweep_v5_$(date +%Y%m%d_%H%M%S).log"
mkdir -p debugs outputs

echo "=== V5 Parameter Sweep — $(date) ===" | tee -a "$LOG_FILE"

# Verify data
if [ ! -d "$PROJECT_ROOT/data/processed/audio" ] || [ -z "$(ls $PROJECT_ROOT/data/processed/audio/*.wav 2>/dev/null)" ]; then
    echo "FATAL: No data. Run download_data.sh first." | tee -a "$LOG_FILE"
    exit 1
fi

# ─── Sweep Configs ────────────────────────────────────────────────────────────
# Format: "name|w_onset|lr|onset_threshold|datasets"
CONFIGS=(
    "w15_lr3e4|15|3e-4|0.4|mir_st500 dali medleydb"
    "w30_lr3e4|30|3e-4|0.4|mir_st500 dali medleydb"
    "w50_lr3e4|50|3e-4|0.4|mir_st500 dali medleydb"
    "w15_lr1e4|15|1e-4|0.4|mir_st500 dali medleydb"
    "w15_lr5e4|15|5e-4|0.4|mir_st500 dali medleydb"
    "w15_thr03|15|3e-4|0.3|mir_st500 dali medleydb"
    "w15_thr05|15|3e-4|0.5|mir_st500 dali medleydb"
    "mir_dali_only|15|3e-4|0.4|mir_st500 dali"
    "mir_only|15|3e-4|0.4|mir_st500"
    "dali_only|15|3e-4|0.4|dali"
)

BEST_NAME=""
BEST_NOTE_F1=0
BEST_DIR=""

for config in "${CONFIGS[@]}"; do
    IFS='|' read -r NAME W_ONSET LR ONSET_THRESH DATASETS <<< "$config"
    OUT_DIR="outputs/sweep_v5_${NAME}"
    mkdir -p "$OUT_DIR"

    echo "" | tee -a "$LOG_FILE"
    echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
    echo "Config: $NAME (w_onset=$W_ONSET, lr=$LR, thresh=$ONSET_THRESH, data=$DATASETS)" | tee -a "$LOG_FILE"
    echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

    # Skip training if checkpoint already exists
    if [ -f "$OUT_DIR/best.pt" ]; then
        echo "  >> Skipping training (checkpoint exists)" | tee -a "$LOG_FILE"
    else
        # hop_length 480 = 50fps, matching the completed sweep configs
        python train.py \
            --encoder "m-a-p/MERT-v1-95M" \
            --epochs 20 \
            --batch_size 2 \
            --accumulate_grad 8 \
            --segment_length 5.0 \
            --hop_length 480 \
            --lr "$LR" \
            --encoder_lr 1e-5 \
            --warmup_epochs 2 \
            --w_onset "$W_ONSET" \
            --onset_threshold "$ONSET_THRESH" \
            --fp16 \
            --augment \
            --num_workers 4 \
            --data_dir ./data \
            --output_dir "$OUT_DIR" \
            --patience 5 \
            --datasets $DATASETS \
            >> "$LOG_FILE" 2>&1
    fi

    # Skip eval if results already exist
    if [ -f "$OUT_DIR/test_results.json" ]; then
        echo "  >> Skipping eval (results exist)" | tee -a "$LOG_FILE"
    elif [ -f "$OUT_DIR/best.pt" ]; then
        echo "--- Eval: $NAME ---" | tee -a "$LOG_FILE"
        python train.py \
            --eval_only \
            --checkpoint "$OUT_DIR/best.pt" \
            --per_dataset \
            --hop_length 480 \
            --onset_threshold "$ONSET_THRESH" \
            --data_dir ./data \
            --output_dir "$OUT_DIR" \
            >> "$LOG_FILE" 2>&1
    else
        echo "  >> No checkpoint found for $NAME, skipping." | tee -a "$LOG_FILE"
        continue
    fi

    # Delete last.pt once eval is done — optimizer state not needed post-training (~1.4GB saved per config)
    rm -f "$OUT_DIR/last.pt"

    # Extract note_f1 and track best
    if [ -f "$OUT_DIR/test_results.json" ]; then
        NOTE_F1=$(python -c "import json; d=json.load(open('$OUT_DIR/test_results.json')); print(f'{d.get(\"note_f1\", 0):.4f}')" 2>/dev/null)
        ONSET_F1=$(python -c "import json; d=json.load(open('$OUT_DIR/test_results.json')); print(f'{d.get(\"onset_f1\", 0):.4f}')" 2>/dev/null)
        echo "  >> $NAME: note_f1=$NOTE_F1, onset_f1=$ONSET_F1" | tee -a "$LOG_FILE"

        IS_BETTER=$(python -c "print('yes' if float('${NOTE_F1:-0}') > float('$BEST_NOTE_F1') else 'no')" 2>/dev/null)
        if [ "$IS_BETTER" = "yes" ]; then
            BEST_NAME="$NAME"
            BEST_NOTE_F1="$NOTE_F1"
            BEST_DIR="$OUT_DIR"
            echo "  >> NEW BEST: $NAME (note_f1=$NOTE_F1)" | tee -a "$LOG_FILE"
        fi
    fi
done

# ─── Sweep Summary ────────────────────────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
echo "=== SWEEP SUMMARY ===" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

for config in "${CONFIGS[@]}"; do
    IFS='|' read -r NAME W_ONSET LR ONSET_THRESH DATASETS <<< "$config"
    OUT_DIR="outputs/sweep_v5_${NAME}"
    if [ -f "$OUT_DIR/test_results.json" ]; then
        python -c "
import json
d = json.load(open('$OUT_DIR/test_results.json'))
nf1 = d.get('note_f1', 0)
of1 = d.get('onset_f1', 0)
pd = d.get('per_dataset', {})
mir = pd.get('mir_st500', {}).get('note_f1', 0)
dali = pd.get('dali', {}).get('note_f1', 0)
mdb = pd.get('medleydb', {}).get('note_f1', 0)
best = ' << BEST' if '$NAME' == '$BEST_NAME' else ''
print(f'  {\"$NAME\":20s} note_f1={nf1:.4f}  onset_f1={of1:.4f}  mir={mir:.4f}  dali={dali:.4f}  mdb={mdb:.4f}{best}')
" | tee -a "$LOG_FILE"
    fi
done

echo "" | tee -a "$LOG_FILE"
echo "Best config: $BEST_NAME (note_f1=$BEST_NOTE_F1)" | tee -a "$LOG_FILE"

# ─── V5 AbS Refinement on best config ────────────────────────────────────────
if [ -n "$BEST_DIR" ] && [ -f "$BEST_DIR/best.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
    echo "=== V5 AbS Refinement ($BEST_NAME) ===" | tee -a "$LOG_FILE"
    echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$BEST_DIR/best.pt" \
        --per_dataset \
        --hop_length 480 \
        --refine \
        --refine_iter 5 \
        --data_dir ./data \
        --output_dir "$BEST_DIR" \
        >> "$LOG_FILE" 2>&1

    cp "$BEST_DIR/best.pt"          outputs/best.pt
    cp "$BEST_DIR/config.json"      outputs/config.json      2>/dev/null
    cp "$BEST_DIR/training_log.jsonl" outputs/training_log.jsonl 2>/dev/null
    echo "Copied $BEST_NAME → outputs/" | tee -a "$LOG_FILE"
fi

# ─── Upload v5 best to HuggingFace ───────────────────────────────────────────
echo "" | tee -a "$LOG_FILE"
echo "=== Upload v5 to HuggingFace ===" | tee -a "$LOG_FILE"
python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

for fname in ['best.pt', 'config.json', 'training_log.jsonl']:
    local = os.path.join('outputs', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/v5/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/v5/{fname}')
print('v5 uploaded.')
" >> "$LOG_FILE" 2>&1

# ─── V6: 100fps Training ─────────────────────────────────────────────────────
# Inherit best v5 config's hyperparameters so v6 builds on the sweep winner.
if [ -f "$BEST_DIR/config.json" ]; then
    V6_LR=$(python -c "import json; d=json.load(open('$BEST_DIR/config.json')); print(d.get('lr', 3e-4))" 2>/dev/null)
    V6_W_ONSET=$(python -c "import json; d=json.load(open('$BEST_DIR/config.json')); print(int(d.get('w_onset', 15)))" 2>/dev/null)
    V6_THRESHOLD=$(python -c "import json; d=json.load(open('$BEST_DIR/config.json')); print(d.get('onset_threshold', 0.5))" 2>/dev/null)
else
    V6_LR=3e-4; V6_W_ONSET=15; V6_THRESHOLD=0.5
fi

V6_DIR="outputs/v6"
mkdir -p "$V6_DIR"

echo "" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"
echo "=== V6: 100fps (hop=240, seg=3.0s, lr=$V6_LR, w_onset=$V6_W_ONSET, thresh=$V6_THRESHOLD) ===" | tee -a "$LOG_FILE"
echo "════════════════════════════════════════════════" | tee -a "$LOG_FILE"

MAX_RESTARTS=20
for i in $(seq 1 $MAX_RESTARTS); do
    echo "" >> "$LOG_FILE"
    echo "=== V6 Run $i/$MAX_RESTARTS — $(date) ===" >> "$LOG_FILE"
    cleanup_shm

    RESUME_FLAG=""
    if [ -f "$V6_DIR/last.pt" ]; then
        RESUME_FLAG="--checkpoint $V6_DIR/last.pt"
        echo "Resuming from $V6_DIR/last.pt" >> "$LOG_FILE"
    fi

    python train.py \
        --encoder "m-a-p/MERT-v1-95M" \
        --epochs 20 \
        --batch_size 2 \
        --accumulate_grad 8 \
        --segment_length 3.0 \
        --hop_length 240 \
        --lr "$V6_LR" \
        --encoder_lr 1e-5 \
        --warmup_epochs 2 \
        --w_onset "$V6_W_ONSET" \
        --onset_threshold "$V6_THRESHOLD" \
        --fp16 \
        --augment \
        --num_workers 4 \
        --data_dir ./data \
        --output_dir "$V6_DIR" \
        --patience 5 \
        --datasets mir_st500 dali medleydb \
        $RESUME_FLAG \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "V6 training finished at $(date)" >> "$LOG_FILE"
        rm -f "$V6_DIR/last.pt"
        break
    fi

    LAST_ERROR=$(tail -20 "$LOG_FILE")
    if echo "$LAST_ERROR" | grep -qiE "shared memory|shm|CUDA out of memory|ImportError|ModuleNotFoundError|SyntaxError|size mismatch|state_dict|KeyError|AssertionError|ValueError|TypeError"; then
        echo "FATAL ERROR in v6 — stopping." >> "$LOG_FILE"
        break
    fi

    echo "Transient crash (exit $EXIT_CODE). Retrying in 15s..." >> "$LOG_FILE"
    cleanup_shm; sleep 15
done

# ─── V6 Full Eval ─────────────────────────────────────────────────────────────
if [ -f "$V6_DIR/best.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "=== V6 Full Eval ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V6_DIR/best.pt" \
        --per_dataset \
        --hop_length 240 \
        --onset_threshold "$V6_THRESHOLD" \
        --data_dir ./data \
        --output_dir "$V6_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── V6 AbS Refinement ────────────────────────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== V6 AbS Refinement ===" | tee -a "$LOG_FILE"
    python train.py \
        --eval_only \
        --checkpoint "$V6_DIR/best.pt" \
        --per_dataset \
        --refine \
        --refine_iter 5 \
        --hop_length 240 \
        --onset_threshold "$V6_THRESHOLD" \
        --data_dir ./data \
        --output_dir "$V6_DIR" \
        >> "$LOG_FILE" 2>&1

    # ─── Upload v6 to HuggingFace ─────────────────────────────────────────────
    echo "" | tee -a "$LOG_FILE"
    echo "=== Upload v6 to HuggingFace ===" | tee -a "$LOG_FILE"
    python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = 'lamooon/vocal-v1'
import os

for fname in ['best.pt', 'config.json', 'training_log.jsonl']:
    local = os.path.join('$V6_DIR', fname)
    if os.path.exists(local):
        print(f'Uploading {fname}...')
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f'checkpoints/v6/{fname}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'  Done: checkpoints/v6/{fname}')
print('v6 uploaded.')
" >> "$LOG_FILE" 2>&1
else
    echo "WARNING: V6 training produced no checkpoint. Skipping eval/AbS/upload." | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== All done at $(date) ===" | tee -a "$LOG_FILE"
