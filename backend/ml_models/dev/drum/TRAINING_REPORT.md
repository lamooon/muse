# Drum Transcription — Training Report

## SOTA Baseline (from MT3 paper Table 2)

| System | Onset F1 | Dataset | Notes |
|--------|----------|---------|-------|
| **MT3 (mixture)** | **0.76** | Slakh2100 | End-to-end from mix, all instruments |
| MT3 multi-instrument F1 | 0.62 | Slakh2100 | Requires instrument assignment (different task) |
| Our approach | Demucs → per-instrument → AbS | Slakh2100 | Should outperform: clean separated signal |

---

## v1 — CNN-SA Baseline

### Model
- **Architecture**: CNN + Self-Attention
- **Training script**: `drum_train_sota.py` in `training_scripts/v1/`

### Training Data
- E-GMD, IDMT-SMT-DRUMS, early Slakh subset

### Results
- Checkpoint: `drum_transcriber_cnnsa_best.pth` (43MB) in `comparison_models/`
- Metrics stored in `best_onset_f1_metadata.pth` and `best_frame_f1_metadata.pth`
- Onset F1: not recorded in standardized format

---

## v2 — Intermediate

### Model
- **Training script**: `drum_train_v2.py` in `training_scripts/v2/`
- Transitional version between v1 and v2.1

### Results
- Not recorded

---

## v2.1 — BEATs + BiGRU (first production-grade)

### Model
- **Architecture**: BEATs (90M params, AudioSet-finetuned, frozen) → 2-layer BiGRU (768→384×2) → dual-head (frame MLP + onset MLP)
- **Input**: 8s raw audio @ 16kHz (128,000 samples)
- **Output**: 800 frames × 9 classes @ 100Hz
- **Classes**: kick, snare, hh-closed, hh-open, tom-low, tom-mid, tom-high, crash, ride

### Training Data
- E-GMD (45,537 files)
- IDMT-SMT-DRUMS (560 files)
- Slakh drum subset (1,710 files)
- Curated into WebDataset format on HF: `lamooon/drums_v2.1`

### Hyperparameters
- Batch 4-8, LR 5e-4 (heads), encoder_lr_mult 0.1
- BEATs fully frozen by default
- Early stopping patience 15, gradient clip 1.0

### Results
- Not recorded in standardized format

---

## v2.2 — BEATs + BiGRU + Conv1d Onset + AbS (current best)

### Changes from v2.1
- **FIX**: Removed `torch.no_grad()` from forward() — encoder can now be fine-tuned
- **5-class mapping**: kick, snare, hihat, tom, cymbal (merged from 9)
- **Conv1d onset head** (kernel 5→3) replaces MLP — temporal context for onset detection
- **Onset label spreading**: ±2 frames Gaussian (σ=1.0) for softer targets
- **Peak-picking + 50ms tolerance** for onset F1 evaluation (proper SOTA methodology)
- **Onset-specific pos_weight** computation from data
- **Focal loss** for onset detection
- **Analysis-by-synthesis auxiliary loss** (`--use_abs` flag):
  - Resynthesizes audio from onset activations × one-shot drum samples
  - Multi-resolution STFT loss (256/512/1024/2048 FFT sizes)
  - Configurable weight and warmup epochs
- **One-shot sample augmentation** during training (mix random drum hits into audio)
- **Freeze control**: `--freeze_layers 8` (freeze first 8 BEATs layers, train top 4)
- **HuggingFace streaming**: `--use_hf` flag to stream from `lamooon/drums_v2.2`

### Training Data
- Same sources as v2.1, re-curated with 5-class merging
- WebDataset shards on HF: `lamooon/drums_v2.2` (205k entries, 436 shards)
- Train: shards 45-435, Val: shards 0-44

### Hyperparameters
- Batch 4, LR 5e-4 (heads), encoder_lr_mult 0.1
- onset_weight=100.0, focal loss (γ=2.0)
- freeze_layers=8 (default), warmup 500 steps
- abs_weight=0.5, abs_warmup_epochs=5 (when using AbS)

### Results (best = epoch 4)

| Metric | Value | vs MT3 Onset F1=0.76 |
|--------|-------|----------------------|
| **Onset F1 (macro)** | **0.7762** | +0.016 (on clean stems, not Demucs) |
| Frame F1 (macro) | 0.7438 | — |

#### Per-Class Onset F1

| Class | Onset F1 | Frame F1 |
|-------|----------|----------|
| kick | 0.7275 | 0.7866 |
| snare | 0.7795 | 0.7234 |
| hihat | 0.7367 | 0.7065 |
| tom | 0.8167 | 0.7505 |
| cymbal | 0.8205 | 0.7521 |

- Checkpoint on HF: `lamooon/u3571824-drum-backup` → `checkpoints_v2.2/ckpt_best.pt` (678MB)
- AbS was NOT enabled during this training run (`train_abs_loss: 0.0`)
- Best model selected at epoch 4 by onset_f1_macro

### Production Status
- Current production model (`drums.safetensors`) uses older WavLM-based architecture (9 classes)
- V2.2 (BEATs, 5 classes) trained but NOT deployed to production yet
- Need to evaluate and compare both before deploying

---

## AbS (Analysis by Synthesis)

### Training-Time AbS (v2.2)
- `abs_loss.py`: Multi-resolution STFT comparing resynthesized audio vs original
- Resynthesis: onset sigmoid activations convolved with one-shot drum samples (per class)
- 5 drum classes × 1 representative one-shot each
- Enabled via `--use_abs --abs_weight 0.5 --abs_warmup_epochs 5`

### Inference-Time AbS
- Not yet implemented for drums
- Plan: follow vocal pattern (`refine.py`) adapted for percussion
- Key difference from bass/vocal: drums are unpitched, so comparison focuses on onset timing and spectral energy per class

### AbS Results

| Version | Onset F1 (pre-AbS) | Onset F1 (post-AbS) | Iterations |
|---------|---------------------|----------------------|------------|
| v2.2    | pending | pending | pending |

---

## Evaluation Methodology

### Frame-Level Metrics (used during training)
- **Frame F1**: per-class binary F1 at threshold 0.5, then macro-averaged
- **Onset F1 (raw)**: framewise binary onset F1 (noisy, not recommended for final eval)

### Onset F1 with Tolerance (used for SOTA comparison)
- Peak-pick predicted onsets using `scipy.signal.find_peaks(height=0.5, distance=3)`
- Peak-pick ground truth (threshold 0.3 for soft labels + hard spikes >0.8)
- Greedy matching with 50ms (5 frames @ 100Hz) tolerance window
- Per-class precision, recall, F1, then macro-averaged

### Note-Level Evaluation (for SOTA comparison)
- Use `mir_eval.onset.f_measure(ref_onsets, est_onsets, window=0.05)` per class
- Evaluate on Slakh2100 full test set (225 tracks, drum stems only)
- Script: `evaluate_slakh.py` in `dev/`

---

## TODO
- [ ] Extract metrics from v2.2 checkpoint (`ckpt_best.pt`)
- [ ] Run mir_eval note-level evaluation on Slakh test set
- [ ] Deploy v2.2 to production (replace `drums.safetensors`)
- [ ] Implement inference-time AbS for drums
- [ ] Run AbS refinement on v2.2 best checkpoint
- [ ] Compare against MT3 SOTA (0.62 onset F1)
- [ ] Consider training v2.2 WITH AbS loss enabled (if not already done)
