# Bass Transcription — Training Report

## SOTA Baseline (from MT3 paper Table 2)

| System | Metric | Value | Dataset |
|--------|--------|-------|---------|
| **MT3 (mixture)** | Onset F1 (all instruments) | **0.76** | Slakh2100 |
| MT3 | Frame F1 | 0.79 | Slakh2100 |
| MT3 | Onset+Offset F1 | 0.57 | Slakh2100 |
| MT3 | Multi-instrument F1 (MIDI Class) | 0.62 | Slakh2100 |
| **Our approach** | Demucs → bass model → AbS | target > 0.76 | Slakh2100 |

Note: MT3 does end-to-end multi-instrument transcription from mix. Our pipeline
uses Demucs source separation first, giving each model a cleaner monophonic signal.

---

## v_sota — WavLM + HCQT + Conformer (baseline)

### Model
- **Architecture**: WavLM-base-plus (frozen) → HCQT (3 harmonics) + SpectralCNN → Conformer (2 layers) → onset/frame dual heads
- **Pitch range**: MIDI 28-67 (E1-G4), 40 bins
- **Input**: 16kHz waveform (WavLM) + 22050Hz HCQT
- **Training script**: `bass_train_sota.py` (recovered from HF `lamooon/u3571824-fyp-backup`)

### Training Data
- Slakh2100 bass stems (train/validation splits from `bass_dataset_ready/`)
- IDMT-SMT bass dataset
- FL Studio augmented bass (Kontakt + Serum, ~90 renderings)

### Hyperparameters
- Batch 4 × accum 8 = effective 32, sequence 400 frames (~9s)
- LR 1e-3, cosine schedule, 5 warmup epochs
- Onset pos_weight=5.0, frame pos_weight=3.0
- BCEWithLogitsLoss, gradient clip 1.0, FP16

### Results
- **Onset F1** (framewise): not recorded
- **Frame F1**: not recorded
- Checkpoint: `bass_sota.pth` (745MB) on HF `lamooon/muse-weights`

### Issues
- WavLM is a speech model — not ideal for music domain
- No note-level evaluation (only framewise F1)

---

## v2 — MERT + HCQT + Transformer (current production)

### Changes from v_sota
- **MERT-v1-95M** replaces WavLM (music-pretrained encoder)
- **6-layer Transformer** replaces 2-layer Conformer
- Pitch augmentation (±7 semitones) during training
- Time stretch + noise augmentation
- 44.1kHz native → resample to 24kHz for MERT
- Unified 86fps frame rate
- Partial fine-tuning (freeze bottom 4 MERT layers)
- Differential LR: MERT 5e-5, heads 5e-4

### Results
- **Onset F1** (framewise): not recorded
- **Frame F1**: not recorded
- Checkpoint: `bass_v2.pth` (1.45GB) — **current production model**
- Checkpoints on HF: `lamooon/u3571824-fyp-backup` → `checkpoints_v2/`

### Issues
- No note-level evaluation
- Model selected by frame_f1 only (ignores onset quality)

---

## v3 — MERT-only + Focal Loss (experiment)

### Changes from v2
- **Removed HCQT branch** — MERT-only (hypothesis: MERT captures harmonics natively)
- **12 Transformer layers** (was 6) — deeper temporal modeling
- **Focal loss** for onsets (α=0.25, γ=2.0) replaces BCE
- **Onset label smoothing** (±1 frame Gaussian)
- Higher onset loss weight (5:1 vs 2:1)
- Dropout 0.15 (was 0.1)
- Includes augmented dataset (90 FL Studio bass renderings)
- Best model selected by (onset_f1 + frame_f1) / 2

### Results (from eval_results_v3/ on HF)

| Metric | Value |
|--------|-------|
| Onset F1 (framewise, @0.45) | **0.331** |
| Onset F1 (framewise, @0.5) | 0.306 |
| Frame F1 (@0.9) | **0.935** |
| Onset Precision | 0.249 |
| Onset Recall | 0.495 |
| Onset Recall (±3 frame tol) | 0.880 |
| Mean timing error | -5.3 ms |

### Per-Pitch Analysis
- **Zero-support pitches**: E1 through A#2 (MIDI 28-46) — 19 out of 40 pitches have NO training data
- **Best onset pitches**: G#3 (0.437), A#3 (0.430), D#3 (0.388)
- **Worst (non-zero)**: D#4 (0.056), F#4 (0.057), F4 (0.059)

### Diagnosis (from diagnosis_report.txt)
1. **CRITICAL**: Focal loss α=0.25 DOWN-weights the rare onset class (should be >0.5)
2. 24 total transformer layers (12 MERT + 12 custom) causes optimization difficulty
3. Onset label smoothing conflicts with focal loss (designed for hard binary targets)
4. Frame head conditioned on noisy onset logits amplifies variance
5. MERT FPS mismatch (74.8 vs target 86) → 1.7ms interpolation smear
6. Gradient accumulation bug: leftover batches never flushed

---

## v4 — MERT-330M + Slakh-native (designed but never trained)

### Changes from v3 (addressing all V3 issues)
- **MERT-v1-330M** (frozen) — larger music encoder
- **4 custom transformer layers** (was 12) — total 16 with MERT (was 24)
- **BCE pos_weight=30** replaces broken focal loss
- **Hard binary onset targets** — no label smoothing
- **Onset probs DETACHED** before feeding to frame head
- **Gradient flush** at end of each epoch (handles leftover accumulation)
- **TARGET_FPS=75** matches MERT native (~74.8Hz) — eliminates interpolation smear
- **Trans_dim=512** (reduced from 768)
- **Reads directly from Slakh2100** (metadata.yaml stem identification)

### Status
- **Never trained** — Slakh data was not available on GPU machine
- Modified version `bass_train_v4_hf.py` streams from HuggingFace
- Training script: `bass_train_v4_hf.py` in `training_scripts/`

### Results
- Pending training

---

## AbS (Analysis by Synthesis)

AbS refinement runs after each version's best model evaluation.

| Version | Note F1 (pre-AbS) | Note F1 (post-AbS) | Iterations |
|---------|-------------------|---------------------|------------|
| v_sota  | — | — | — |
| v2      | — | — | — |
| v3      | — | — | — |
| v4      | pending | pending | pending |

**AbS implementation**: `bass_refine.py` in `dev/bass/`
- Pipeline: quantize → synthesize (band-limited sawtooth + LPF) → spectral comparison → perturb worst notes → iterate
- Uses bass-appropriate synthesis (fmin=30Hz, fmax=2000Hz, ADSR envelope)

---

## TODO
- [ ] Train V4 on Slakh (stream from HF)
- [ ] Run mir_eval note-level evaluation on all versions (`evaluate_slakh.py`)
- [ ] Run AbS refinement on each version's best checkpoint
- [ ] Compare against MT3 SOTA (0.62 onset F1)
- [ ] Consider adding HCQT branch back (V2 had it, V3 removed it)
- [ ] Address zero-support pitch range (MIDI 28-46 needs more data)
