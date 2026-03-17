# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. (You are a senior ML Engineer specializing in music information retrieval and audio)


## Project Overview

Monophonic vocal melody transcription system using a ROSVOT-style architecture: **MERT pretrained encoder → U-Net (with Conformer bottleneck) → onset/pitch/frame prediction heads**. Outputs frame-level onset detection, pitch classification (MIDI 21-108, 88 bins), and voiced/unvoiced frame detection at 50fps (24kHz audio, hop=480).

## Architecture

- **Inference pipeline**: audio mix → Demucs v4 (source separation) → vocal transcription model → onset/pitch/frame predictions
- **Encoder**: `m-a-p/MERT-v1-95M` (HuggingFace, 768-dim) with learnable weighted layer sum
- **U-Net**: 1D Conv down/up blocks with channels [256, 512, 512], skip connections
- **Bottleneck**: 4-layer Conformer (8 heads, 2048 ff_dim, kernel 31)
- **Heads**: Separate linear heads for onset (binary), frame (binary), pitch (88+1 classes including unvoiced)
- **Loss**: Focal loss (onset, alpha=0.85, gamma=2.0) + CrossEntropy (pitch) + BCE (frame), weighted 1.0/1.0/0.5
- Differential learning rates: encoder at 1e-5, heads at 1e-3

## Commands

### Training
```bash
# Full training with SLURM (auto-downloads dataset, auto-restarts on transient failures)
sbatch run.sh

# Direct training
python train.py --epochs 20 --batch_size 8 --fp16

# Resume from checkpoint
python train.py --checkpoint outputs/last.pt

# Evaluation only
python train.py --eval_only --checkpoint outputs/best.pt
```

### Data Pipeline
```bash
# Full pipeline: convert annotations → copy oneshots → augment → split → validate
python scripts/build_dataset.py

# Individual steps
python scripts/build_dataset.py --steps convert augment split
python scripts/build_dataset.py --validate-only

# Convert specific datasets
python scripts/convert_annotations.py --datasets medleydb mir_st500 dali --verify

# Augmentation (test mode for debugging)
python scripts/augment_audio.py --test-mode --num-samples 5
```

### Environment
```bash
conda activate bass
```

## Key Files

- `train.py` — Training loop with mixed-precision, gradient accumulation, early stopping, cosine LR schedule
- `src/model.py` — `VocalTranscriptionModel` and `TranscriptionLoss` (FocalLoss)
- `src/dataset.py` — `VocalTranscriptionDataset` with random segment cropping (train) and custom `collate_fn` for variable-length batching
- `configs/train_config.yaml` — Reference config (actual training uses argparse in train.py)
- `configs/dataset_config.yaml` — Data pipeline paths, augmentation params, split ratios
- `run.sh` — SLURM launcher with auto-restart, dataset download from HuggingFace (`lamooon/vocal-v1`)

## Data Format

- **Audio**: 24kHz mono WAV, peak-normalized to -1dB
- **Labels**: Unified CSV with columns `onset_sec, offset_sec, pitch_midi, pitch_hz, source_dataset`
- **Splits**: `data/splits/{train,val,test}.json` — manifests with relative paths to audio/label files
- **Sources**: MedleyDB (108 tracks, Melody2 F0→note conversion, MIX audio + 116 vocal stems on HF), MIR-ST500 (385 tracks, JSON annotations), DALI (~4,927 tracks, note-level)
- **Augmentations**: pitch shift (±4 semitones, label-aware), time stretch, noise injection, vocal bleed (one-shot overlay with 1,204 curated oneshots), downsample-resample, random EQ — all on-the-fly during training

## Important Details

- The dataset is hosted on HuggingFace at `lamooon/vocal-v1`. Contents: `vocal_v1.tar` (MIR-ST500), `vocal_v1_dali_batch{1-10}.tar` (DALI), `vocal_v1_medleydb.tar` (MedleyDB processed), `MedleyDB_v1.tar` (raw MIX + vocal stems), `oneshots.tar` (1,204 vocal oneshots). Data is downloaded separately via `download_data.sh` (CPU-only).
- MedleyDB reprocessed with vocal stems (61 tracks) instead of full MIX audio. Old MIX version caused domain mismatch (14% frame recall). Raw MIX+stems archive still on HF as `MedleyDB_v1.tar`.
- Augmented data is only added to the training split (never val/test). Split is stratified by source dataset with seed 42.
- MIR-ST500 test split is reserved and not mixed into training.
- Pitch targets use bin index offset: bin 0 = unvoiced, bin 1 = MIDI 21 (A0), so `pitch_bin = midi_note - 21 + 1`.
- Training interpolates model outputs to match target frame length when they differ (linear interpolation on time axis).
- Best model is selected by validation onset F1 score.
- Make sure to push to github if there are any changes to training scripts or other major changes or if there are any parameter changes.
- **Before every git push**, run `python scripts/verify_hf_dataset.py` to ensure HuggingFace dataset integrity. Do not push if verification fails.
- **Always update `TRAINING_REPORT.md` and `instructions.md`** when training config, results, pipeline, or workflow changes. These are the user's reference docs and must stay current with every training-related change.
- **AbS runs after every version** (v5, v6, v7 ... expect v15+). It is not a one-off — run `--refine --refine_iter 5` on each version's best.pt after full per-dataset eval and update the results table in TRAINING_REPORT.md `## AbS` section. The final FYP result is whichever version is best at submission. Known issues to fix before first run: normalize `score_per_note()` by duration in frames (1-line fix in `src/refine.py`); consider formant filter in synthesis for versions at 100fps+.
