# Vocal Melody Transcription — Setup & Training Instructions

## Google Drive Backups

| File | Contents | When to restore |
|------|----------|-----------------|
| `backup_raw_datasets.zip` | MedleyDB, MDB-melody-synth, MIR-ST500, medleydb-master, DALI repo | Re-process annotations from scratch |
| `backup_local_processed.zip` | data/processed, data/augmentation, data/splits | Local processed data (all on HF already) |

## HuggingFace Dataset (`lamooon/vocal-v1`)

All training data lives here. Nothing local is needed for training.

| File | Size | Purpose | Used in training? |
|------|------|---------|-------------------|
| `vocal_v1.tar` | 4.3 GB | MIR-ST500 (385 tracks) | Yes |
| `vocal_v1_dali_batch{1-10}.tar` | ~50 GB | DALI (~4,927 tracks) | Yes |
| `vocal_v1_medleydb.tar` | 0.6 GB | MedleyDB vocal stems (61 tracks) | Yes |
| `oneshots.tar` | 1.0 GB | 1,204 vocal oneshots for augmentation | Yes |
| `MedleyDB_v1.tar` | 8.8 GB | Raw MIX + 116 vocal stems | No (raw archive) |
| `vocal_v1_augmented.tar` | 25.7 GB | Pre-computed augmentations | No (obsolete) |

Total download: **~56 GB** (download_data.sh skips MedleyDB_v1 + augmented)

## Files Required on GPU Farm

```
vocal/
├── train.py              # Training loop + eval
├── run.sh                # SLURM: eval v2 → retrain v3 → eval → HF upload
├── download_data.sh      # HF data download (CPU-only, run before training)
├── sweep.sh              # Hyperparameter sweep configs
├── src/
│   ├── model.py          # VocalTranscriptionModel, FocalLoss, TranscriptionLoss
│   └── dataset.py        # Dataset, augmentor, Gaussian onset targets
├── scripts/
│   ├── convert_annotations.py
│   ├── build_dataset.py
│   ├── verify_hf_dataset.py
│   ├── batch_dali_download.py
│   └── augment_audio.py
└── configs/
    ├── dataset_config.yaml
    └── train_config.yaml
```

## GPU Farm — Step by Step

### 1. Transfer files to GPU farm (SFTP)
No git on GPU farm — use SFTP to transfer changed files. Typical set:
```
train.py, run.sh, src/model.py, src/dataset.py
```
Only transfer files that changed (check git diff).

### 2. Set up conda environment (first time only)
```bash
conda activate bass
pip install mir_eval  # run.sh also auto-installs this
```

### 3. Clean stale data (if re-downloading)
```bash
rm -rf data/processed data/augmented data/splits data/*.tar
rm -rf outputs/
rm -rf ~/.cache/huggingface/hub/datasets--lamooon--vocal-v1
```

### 4. Download dataset (CPU — no GPU needed)
```bash
bash download_data.sh
```
Verify: `Audio files: ~5420`, splits show mir_st500 + dali + medleydb.

### 5. Train (GPU)
```bash
sbatch run.sh
```

### 6. Monitor
```bash
tail -f debugs/train_*.log   # live training log
cat slurm_*.log               # SLURM output
```
Verify: `[train] Loaded ~4200+ entries`, `[train] On-the-fly augmentation enabled`

### 7. Check results
```bash
# Best model:
ls -lh outputs/best.pt

# Eval with per-dataset breakdown:
python train.py --eval_only --checkpoint outputs/best.pt --per_dataset
```

## run_v8.sh Pipeline (current)

| Phase | What | GPU? |
|-------|------|------|
| 1 | V8 train (100fps, note F1 selection, seg=5s, scaled onset conv) | Yes |
| 2 | V8 full eval with --per_dataset | Yes |
| 3 | V8 AbS refinement | Yes |
| 4 | Upload checkpoints/v8/ to HuggingFace | No (network) |

## Ablation Studies

```bash
python train.py --datasets mir_st500 --output_dir outputs/ablation_mir
python train.py --datasets dali --output_dir outputs/ablation_dali
python train.py --datasets mir_st500 dali --output_dir outputs/ablation_no_medleydb
```

## AbS Refinement Experiment (abs-novelty branch)
```bash
git checkout abs-novelty  # or SFTP the files from this branch
python train.py --eval_only --checkpoint outputs/best.pt --refine --per_dataset
```

## Verifying HuggingFace Dataset
```bash
python scripts/verify_hf_dataset.py            # Quick: file existence + sizes
python scripts/verify_hf_dataset.py --deep      # Download + inspect tar contents
python scripts/verify_hf_dataset.py --local     # Verify local extracted data
```
