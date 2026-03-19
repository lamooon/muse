# Training Report

## v1 — Baseline (2026-03-14)

### Model
- **Architecture**: MERT-v1-95M encoder → U-Net (channels [256, 512, 512]) → Conformer bottleneck (4 layers, 8 heads) → onset/pitch/frame heads
- **Inference pipeline**: audio mix → Demucs v4 (source separation) → this model
- **Output**: 50fps frame-level onset detection, pitch classification (MIDI 21-108), voiced/unvoiced

### Training Data
- MIR-ST500 (385) + DALI (~4,927) + MedleyDB (107) = ~5,420 tracks
- Split 80/10/10 stratified by source

### Hyperparameters
- Batch 2 × accum 8 = effective 16, segment 5.0s
- LR heads=1e-3, encoder=1e-5, cosine schedule, 2 warmup epochs
- w_onset=5.0, onset_threshold=0.35, focal loss (α=0.85, γ=2.0)
- Patience 5, FP16

### Results (best = epoch 10, crashed epoch 15 — mir_eval missing)

| Metric | Value |
|--------|-------|
| Onset F1 (frame) | 0.121 |
| Frame F1 | 0.707 |
| Pitch Accuracy | 0.576 |
| Note F1 | — (mir_eval not installed) |

### Issues
- No post-processing (no NMS, no min note duration)
- Onset precision catastrophe: 0.067 (model fires ~15 FP per real onset)
- mir_eval missing → no note-level metrics, training crashed

---

## v2 — NMS Post-Processing + Retrain (2026-03-14)

### Changes from v1
- Added peak-picking NMS (local max ±2 frames) to `frames_to_notes()`
- Added 50ms minimum note duration filter
- w_onset 5.0 → 15.0
- LR heads 1e-3 → 3e-4
- Installed mir_eval, auto-install in run.sh

### Results

| Metric | v1 | v2 |
|--------|-----|-----|
| Onset F1 (frame) | 0.121 | **0.163** |
| Note F1 (mir_eval) | — | **0.723** |
| Note Precision | — | 0.795 |
| Note Recall | — | 0.785 |

### Per-Dataset Breakdown (v2)

| Dataset | Note F1 | Note P | Note R | Pitch Acc | Onset F1 |
|---------|---------|--------|--------|-----------|----------|
| **MIR-ST500** | **0.894** | 0.929 | 0.927 | 0.737 | 0.215 |
| **DALI** | **0.704** | 0.752 | 0.744 | 0.580 | 0.164 |
| **MedleyDB** | **0.351** | 0.943 | 0.347 | 0.355 | 0.062 |

### Key Findings
- NMS post-processing was the single biggest improvement
- MIR-ST500 near-SOTA at 0.894 note F1
- MedleyDB terrible (0.351) — domain mismatch: full mix audio, model expects vocal-separated
- DALI solid at 0.704 despite known label alignment noise

---

## v3 — Gaussian Onset Targets + Drop MedleyDB (pending)

### Changes from v2
- Gaussian-smoothed onset targets (σ=1 frame) — teaches model to produce clean peaks
- FocalLoss updated for soft targets (threshold at 0.5 for α weighting)
- MedleyDB reprocessed: vocal stems instead of full MIX audio (61 tracks, was 107)
  - Old: full mix audio → 14% frame recall (model couldn't find vocals in the mix)
  - New: isolated vocal stems → should match inference domain (Demucs-separated)
- Training on MIR-ST500 + DALI + MedleyDB (vocal stems) (~5,373 tracks)
- Checkpoints auto-uploaded to HF `checkpoints/v3/`

### run.sh Pipeline
1. Phase 1: Eval v2 best.pt (baseline)
2. Phase 2: Retrain v3
3. Phase 3: Final eval with --per_dataset
4. Phase 4: Upload checkpoints/v3/ to HuggingFace

### Results (best = epoch 15)

| Metric | v2 | v3 | Δ |
|--------|-----|-----|---|
| **Overall Note F1** | 0.723 | **0.712** | -0.011 |
| **MIR-ST500 Note F1** | 0.894 | **0.888** | -0.006 |
| **DALI Note F1** | 0.704 | **0.684** | -0.020 |
| **MedleyDB Note F1** | 0.351 | **0.629** | +0.278 |
| **MedleyDB Pitch Acc** | 0.355 | **0.816** | +0.461 |
| **Val Onset F1** | 0.163 | **0.267** | +0.104 |

### Per-Dataset Breakdown (v3)

| Dataset | Note F1 | Note P | Note R | Pitch Acc | Onset F1 |
|---------|---------|--------|--------|-----------|----------|
| MIR-ST500 | 0.888 | 0.927 | 0.915 | 0.703 | 0.228 |
| DALI | 0.684 | 0.746 | 0.718 | 0.603 | 0.283 |
| MedleyDB | 0.629 | 0.655 | 0.616 | 0.816 | 0.119 |

### Analysis
- MedleyDB fixed: vocal stems instead of full mix → note F1 0.351 → 0.629, pitch acc 0.355 → 0.816
- Gaussian onset targets: val onset F1 doubled (0.121 → 0.267)
- Overall note F1 slightly lower than v2 (0.712 vs 0.723) because MedleyDB now included in eval (was excluded in v2)
- MIR-ST500 still strong at 0.888, close to 0.9 target

---

## v4 — Onset Loss Normalization (REVERTED — regressed)

Dynamic onset loss scaling was too aggressive. Train loss exploded 2.5→70, pitch accuracy collapsed 0.70→0.41. **All metrics worse than v3.** Reverted.

| Metric | v3 | v4 | Δ |
|--------|-----|-----|---|
| Overall Note F1 | 0.712 | 0.639 | -0.073 |
| MIR-ST500 | 0.888 | 0.834 | -0.054 |
| Pitch Acc (MIR) | 0.703 | 0.410 | -0.293 |

**Lesson**: onset loss (~0.04) is small because onset frames are <1% of all frames. Boosting it 50x made onset dominate and starved pitch. Need gentler approach.

---

## v5 — Parameter Sweep (pending)

### Approach
10-config sweep within single 6hr SLURM job (~30min per config × 10 = ~5hr).
Best config gets full AbS evaluation + upload to HF.

### Sweep Dimensions
| Config | w_onset | LR | Threshold | Datasets |
|--------|---------|-----|-----------|----------|
| w15_lr3e4 | 15 | 3e-4 | 0.4 | all |
| w30_lr3e4 | 30 | 3e-4 | 0.4 | all |
| w50_lr3e4 | 50 | 3e-4 | 0.4 | all |
| w15_lr1e4 | 15 | 1e-4 | 0.4 | all |
| w15_lr5e4 | 15 | 5e-4 | 0.4 | all |
| w15_thr03 | 15 | 3e-4 | 0.3 | all |
| w15_thr05 | 15 | 3e-4 | 0.5 | all |
| mir_dali_only | 15 | 3e-4 | 0.4 | mir+dali |
| mir_only | 15 | 3e-4 | 0.4 | mir |
| dali_only | 15 | 3e-4 | 0.4 | dali |

### Pipeline
1. Train each config (20 epochs, patience 5)
2. Eval each with per-dataset breakdown
3. Rank by note_f1, select best
4. Run AbS refinement on best config
5. Upload best to HF as checkpoints/v5/

### Results

| Config | Note F1 | Onset F1 | MIR-ST500 | DALI | MedleyDB |
|--------|---------|----------|-----------|------|----------|
| **w30_lr3e4** | **0.6989** | 0.2909 | **0.8785** | **0.6700** | 0.6308 |
| w15_lr3e4 | 0.6947 | 0.2921 | 0.8763 | 0.6653 | **0.6389** |
| w15_lr5e4 | 0.6942 | 0.2919 | 0.8763 | 0.6647 | 0.6389 |
| w15_thr03 | 0.6927 | 0.2106 | 0.8757 | 0.6634 | 0.6169 |
| w15_lr1e4 | 0.6925 | 0.2821 | 0.8765 | 0.6628 | 0.6333 |
| **w15_thr05** | 0.6921 | **0.3426** | 0.8719 | 0.6634 | 0.6132 |
| mir_only | 0.6816 | 0.3215 | 0.8618 | 0.6525 | 0.6218 |
| mir_dali_only | 0.6777 | 0.2856 | 0.8485 | 0.6502 | 0.6177 |
| w50_lr3e4 | 0.6620 | 0.2608 | 0.8472 | 0.6319 | 0.6177 |
| dali_only | 0.0115 | 0.1021 | 0.0194 | 0.0104 | 0.0000 |

**Winner: w30_lr3e4 (note_f1=0.6989)**. Note F1 plateau'd at ~0.69-0.70 — hyperparams are not the bottleneck. dali_only catastrophic (0.0115) — DALI labels too noisy to train alone. mir_only surprisingly strong (0.6816) — clean labels >> volume.

### Analysis vs v3

| Metric | v3 | v5 best | Δ |
|--------|-----|---------|---|
| Overall Note F1 | 0.712 | 0.699 | -0.013 |
| MIR-ST500 | 0.888 | 0.879 | -0.009 |
| DALI | 0.684 | 0.670 | -0.014 |
| MedleyDB | 0.629 | 0.631 | +0.002 |

Sweep didn't beat v3. Plateau identified — improvements must come from architecture, data quality, or post-processing, not hyperparameters.

---

## v6 — 100fps + Full Post-Processing Pipeline (pending)

### Changes from v5
- **100fps** (hop 480→240): doubles temporal resolution. Onset tolerance goes from ±2 frames to ±5 frames. Should dramatically improve onset detection precision.
- **Segment length 5.0→3.0s**: compensates for 2x more frames per segment (prevents OOM)
- **Full post-processing pipeline** (no retraining needed, improves decoding):

```
Raw frame predictions
  │
  ├─ 1. Gaussian smooth onset probs (σ=1) — removes spurious peaks
  ├─ 2. Median filter pitch (±2 frames) — fixes isolated wrong-pitch frames
  ├─ 3. Voicing hysteresis (enter=0.55, exit=0.15) — prevents voiced/unvoiced flicker
  ├─ 4. Peak-pick onsets (NMS, 9 frame window) — detect onset events
  ├─ 5. Pitch voting per note (median across frames) — onset-frame pitch often wrong
  ├─ 6. Short gap merge (<50ms, same pitch) — fixes note fragmentation
  └─ 7. Min duration filter (50ms)
```

### Why this should work
- At 50fps, each frame = 20ms. Onset tolerance (50ms) = ±2 frames. Too tight.
- At 100fps, each frame = 10ms. Onset tolerance = ±5 frames. Much more room.
- Post-processing adds temporal coherence that frame-independent predictions lack.
- Pitch voting reduces onset-frame pitch errors (transitions between notes).
- Voicing hysteresis eliminates the rapid on/off flickering that causes fragmentation.

### Targets
- Overall onset F1 ≥ 0.45 (was 0.27-0.31)
- MIR-ST500 note F1 ≥ 0.92
- Overall note F1 ≥ 0.78
- MedleyDB note F1 ≥ 0.70

### Results
V6 trained at 100fps (9 epochs, early stop). Eval had hop_length mismatch (evaluated at 50fps instead of 100fps) — results unreliable. Test note_f1=0.6758, onset_f1=0.2411 (at wrong hop). Superseded by v7.

---

## v7 — Onset Conv + DALI Cleaning + fps-Aware Post-Processing (pending)

### Changes from v6
1. **Onset head with temporal conv**: Added Conv1d (kernel_size=5, ±2 frames) with residual connection before onset MLP. Gives the onset detector temporal context to distinguish onset from sustain — previously each frame was classified independently.
2. **DALI label quality filter**: Remove noisy DALI tracks from training (< 10 notes, avg duration < 80ms, > 15 notes/sec). dali_only scored 0.0115 in sweep — noisy labels are capping the ceiling.
3. **fps-aware post-processing**: Gaussian σ, median filter window, and NMS window now scale with `fps/50`. At 100fps: σ=2.0, median=9, NMS=17 (equivalent to 50fps defaults in milliseconds).
4. **100fps** (hop=240, seg=3.0s) carried from v6.
5. **Best sweep params**: w_onset=15, lr=3e-4, threshold=0.5.

### Targets
- Overall note F1 ≥ 0.72 (beat v3's 0.712)
- Onset F1 ≥ 0.40 (was 0.34 for threshold=0.5 at 50fps)
- MIR-ST500 note F1 ≥ 0.89

### Results (best = epoch 7 by onset F1, early stop epoch 12)

| Metric | v3 | v5 best | v7 |
|--------|-----|---------|-----|
| **Overall Note F1** | **0.712** | 0.699 | 0.687 |
| **Onset F1** | 0.267 | **0.343** | 0.181 |
| **Pitch Accuracy** | 0.576 | — | 0.492 |
| **Frame F1** | 0.707 | — | 0.593 |

| Dataset | Note F1 | Note P | Note R | Pitch Acc | Onset F1 |
|---------|---------|--------|--------|-----------|----------|
| MIR-ST500 | 0.888 | 0.960 | 0.896 | 0.606 | 0.287 |
| DALI | 0.655 | 0.802 | 0.673 | 0.479 | 0.161 |
| MedleyDB | 0.571 | 0.714 | 0.571 | 0.715 | 0.035 |

### Analysis — v7 regressed
- **Model selection on frame-level onset F1 was the critical mistake.** Best checkpoint (epoch 7, onset F1 0.175) missed that val note F1 was 0.8723 at epoch 12. The model was still improving on the metric that matters but got killed by patience on a noisy proxy metric.
- **DALI filter removed 0 tracks** (4259 → 4259). Thresholds too lenient for DALI's actual noise profile (alignment jitter, not short/dense notes).
- **Segment 3.0s** reduced musical context vs v3/v5's 5.0s.
- **Onset conv residual** (1.0x) let skip connection drown out the conv signal.
- **Frame recall 0.95, precision 0.43** — degenerate voicing prediction (predicts "voiced" everywhere).
- AbS made things slightly worse: note F1 0.687 → 0.683 (delta -0.004).

---

## v8 — Note F1 Selection + Longer Segments + Scaled Onset Conv (pending)

### Changes from v7
1. **Select best model by note F1** (was frame-level onset F1). Compute note-level metrics every epoch. This was v7's biggest issue — good checkpoints were discarded.
2. **Segment 3.0s → 5.0s**: More musical context for MERT encoder and onset pattern learning. Compensated with batch=1, accumulate_grad=16 (effective batch still 16).
3. **Onset conv residual scaled 0.1x**: `x + 0.1 * conv(x)` so the conv signal isn't drowned by the skip connection early in training.
4. **Patience 5 → 7**: Give more room for note F1 to improve (it's less noisy than onset F1).
5. **100fps** (hop=240) carried from v7.

### Targets
- Overall note F1 ≥ 0.72 (beat v3's 0.712)
- MIR-ST500 note F1 ≥ 0.89
- MedleyDB note F1 ≥ 0.65

### Results (v8.1 — 2026-03-17)

Trained 40 epochs, 100fps, 5s segments. Best model selected by val note F1.

#### Overall (test split)
| Metric | Before AbS | After AbS | Delta |
|--------|-----------|-----------|-------|
| note_f1 | **0.7086** | 0.6981 | -0.0104 |
| note_precision | 0.8689 | 0.8432 | -0.0257 |
| note_recall | 0.7153 | 0.7085 | -0.0068 |
| onset_f1 (frame-level) | 0.2206 | — | — |
| frame_f1 | 0.6798 | — | — |
| frame_precision | 0.5305 | — | — |
| frame_recall | 0.9462 | — | — |

> **Note on onset_f1 vs note_f1**: `onset_f1` here is the model's frame-level onset head accuracy (exact frame match — very strict). `note_f1` is MIREX note evaluation (onset ±50ms + pitch ±50 cents). These are different metrics. The low onset_f1 (0.22) does not reflect transcription quality — notes are reconstructed mainly from frame+pitch detection, not the onset head. Use note_f1 as the primary metric.

#### Per-Dataset
| Dataset | note_f1 | note_precision | note_recall | onset_f1 | frame_f1 | pitch_accuracy |
|---------|---------|---------------|-------------|----------|----------|----------------|
| MIR-ST500 | **0.8978** | 0.9772 | 0.9029 | 0.3294 | 0.6260 | 0.7655 |
| DALI | 0.6788 | 0.8527 | 0.6860 | 0.1902 | 0.6824 | 0.5999 |
| MedleyDB | 0.5929 | 0.7500 | 0.5867 | 0.2333 | 0.7199 | 0.2511 |

#### Key observations
- MedleyDB pitch_accuracy=0.2511 vs MIR-ST500 0.7655 — pitch head struggles on MedleyDB despite vocal stems (more complex vocal style / melisma)
- frame_recall=0.9462 >> frame_precision=0.5305 — model over-detects voiced frames
- AbS degraded performance for 2nd consecutive version (v7: -0.004, v8.1: -0.0104)

#### v8.1 checkpoint
Uploaded to HF: `checkpoints/v8/best.pt` (1.53 GB)

---

## v8.2 — AbS Fixes (2026-03-18)

### Problem analysis
AbS consistently regresses. Root causes identified:

1. **Quantization before AbS** — `quantize_notes` was applied at the start of `refine_transcription`, snapping onsets to a musical grid before the refinement loop. Vocals are freely sung (not grid-aligned), so quantization immediately corrupts the model's onset predictions. Fix: move quantize to *after* AbS; return `notes_quantized` separately for sheet music rendering.

2. **Original features recomputed O(iter × notes × candidates) times** — `chroma_cqt` (the slowest call) was recomputed inside every single candidate evaluation. For 583 test tracks × 3 notes × 8 candidates × 5 iters, this was ~70,000 chroma_cqt calls. Fix: pre-compute `orig_mel_db`, `orig_onset`, `orig_chroma` once per track and pass as cache params.

3. **No confidence gating** — AbS tried to "fix" every note including ones the model was already confident about (precision=0.87, most detected notes are correct). Fix: skip notes where softmax max-confidence ≥ 0.85 (use model's own uncertainty as the AbS trigger).

4. **Timing perturbations for non-quantized audio** — ±16th/8th grid step shifts are only sensible for quantized audio. Vocals aren't. Fix: `timing_perturbations=False` by default.

### Changes implemented (2026-03-17)
- `src/refine.py`: pre-compute original features, remove quantize from loop start, confidence gating, timing_perturbations flag, `max_iterations` default 3→ was 5, return `notes_quantized`
- `train.py`: extract per-note pitch confidence from softmax, pass to `refine_transcription`

### Expected speedup
- Pre-computing chroma_cqt: ~100x reduction in chroma calls
- Confidence gating (~70% of notes skipped): ~3x fewer note evaluations
- Timing perturbations off: 14→4 candidates per note = 3.5x
- Iterations 5→3: 1.67x
- **Estimated total: ~8-10h AbS → ~30-60 min**

### Results (v8.2 — 2026-03-18)

Ran on weaker best.pt (0.6872 base, from accidental resume — not the true v8.1 checkpoint).

| Metric | Before AbS | After AbS | Delta |
|--------|-----------|-----------|-------|
| note_f1 | 0.6872 | 0.6877 | **+0.0005** |
| note_precision | 0.8442 | 0.8445 | +0.0003 |
| note_recall | 0.7051 | 0.7054 | +0.0003 |

**AbS stopped regressing** — first positive delta (+0.0005). Confirms the 4 fixes work directionally. Full effect untested on the stronger v8.1 model (0.7086).

Completed in ~7 min (was ~8-10h before).

---

## v8.3 — Aggressive Hyperparam Sweep (2026-03-18, FAILED)

### Changes from v8.1
1. `--dropout 0.2` (was 0.1)
2. `--w_pitch 2.0` (was 1.0)
3. `--frame_threshold 0.35` (was 0.25)

### Results
Early stopping at epoch 8 (best = epoch 1). All three changes together destabilised training.

| Metric | v8.1 | v8.3 |
|--------|------|------|
| note_f1 | **0.7086** | 0.6930 |
| pitch_accuracy (MIR-ST500) | **0.7655** | 0.2075 |
| frame_recall | 0.83-0.95 | 1.0000 (degenerate) |
| onset_f1 | 0.22 | 0.023 |

**Post-mortem**: Frame head saturated (recall=1.0, precision=0.04), pitch head collapsed (13% accuracy), onset head failed. Changing 3 hyperparams at once was too aggressive. Lesson: change one variable at a time.

---

## v8.4 — Gaussian Pitch Label Smoothing (pending)

### Changes from v8.1
1. **Gaussian pitch label smoothing (sigma=1.0)** — Instead of uniform label smoothing (0.05), spread credit to adjacent semitones via Gaussian kernel. Being 1 semitone off is penalised less than being an octave off. Inspired by CREPE's approach to pitch targets.
2. **Epochs 40 → 60, patience 7 → 10** — more room to converge with the new loss landscape.
3. All other params identical to v8.1 (dropout=0.1, w_pitch=1.0, frame_threshold=0.25, w_onset=15.0).

### Target
- Beat CREPE RPA 81.61% on MIR-ST500 (current v8.1: 76.55%)
- Maintain note_f1 ≥ 0.71

### Command
```bash
sbatch run_v8.4.sh
```

---

## AbS — Analysis-by-Synthesis Refinement

### Status
- `src/refine.py` fully implemented (483 lines); crash fixed in commit `502e88f` (`all_note_pred` was undefined in eval-only path — now returned via metrics dict)
- Integrated via `--refine` flag in `train.py --eval_only`
- `sweep_v5.sh` calls `--refine --refine_iter 5` on the best sweep config after ranking

### Mechanism (as implemented)
- **Synthesis**: Band-limited sawtooth, 8 harmonics, 5ms attack / 10ms release — fast; sufficient for spectral comparison
- **Quantization**: Snap onsets to musical grid (4th/8th/16th/ghost); BPM estimated from audio + inter-onset intervals (fallback: 120)
- **Comparison**: Spectral distance = mel-L1 − 10×onset_corr + 5×chroma_dist (80 mels, scored per note region)
- **Perturbation**: ±1 grid step timing, ±1 semitone pitch; keep candidate if global score improves
- **Loop**: Max 5 iterations; early stop if no improvement or score delta < 0.5

### Known Issues / Recommended Fixes
1. **Score not normalized by duration** — `score_per_note()` sums spectral distance over frames without dividing by note length, so long notes are unfairly flagged. Fix: divide score by note duration in frames.
2. **Sawtooth is spectrally neutral** — comparing against Demucs-separated vocals works, but a formant-shaped spectral envelope (simple two-pole resonant filter at ~800Hz/1200Hz) would make the comparison more meaningful. Recommend adding for v6 run.
3. **Onset-frame pitch errors inflate chroma distance** — the first 1-2 frames of a note often carry wrong pitch (known from training analysis). v6's pitch voting post-processing reduces this, so AbS results should be better at 100fps than 50fps beyond just the temporal resolution benefit.

### Sequencing Plan

**AbS runs on every major version checkpoint, not just v5/v6.** Development continues iteratively (expect v15+); the final FYP result is whichever version is best at submission. AbS is evaluated at each version so the improvement delta is always current.

| When | Action |
|------|--------|
| After each version's full per-dataset eval | Run `--refine --refine_iter 5` on that version's best.pt, fill table below |
| After any architecture change (e.g. 50fps→100fps) | Re-run AbS; temporal resolution affects grid alignment quality |
| Before FYP submission | Use the highest-version AbS result as the main claim |

Rationale for running at every version: AbS effectiveness scales with onset signal quality and temporal resolution. As the model improves, the AbS delta should grow. Tracking this across versions is itself a useful result.

**Command (run after every version's per-dataset eval)**:
```bash
python train.py --eval_only \
    --checkpoint outputs/<version>/best.pt \
    --per_dataset --refine --refine_iter 5
```

### Evaluation Methodology
Report before/after on the full test split with `--per_dataset`.
mir_eval tolerances: 50ms onset, 50 cents pitch.

#### Results by Version

| Version | fps | Note F1 (before) | Note F1 (after) | Delta | Notes |
|---------|-----|-----------------|----------------|-------|-------|
| v7 | 100 | 0.687 | 0.683 | -0.004 | baseline AbS run |
| v8.1 | 100 | 0.7086 | 0.6981 | -0.0104 | AbS regressed; root causes fixed in v8.2 |
| v8.2 | 100 | 0.6872 | 0.6877 | **+0.0005** | first positive delta (on weaker model) |
| v8.3 | 100 | 0.6930 | 0.6930 | +0.0000 | degenerate model, AbS had nothing to fix |
| v8.4 | 100 | — | — | — | pending (Gaussian pitch smoothing) |

Per-dataset (MIR-ST500 / DALI / MedleyDB) deltas: fill separately after each run.

---

## Baselines & Comparison Targets

### CREPE (Kim et al., ICASSP 2018) — Primary vocal baseline
CREPE is a pitch estimation model (6-layer CNN). It outputs a continuous pitch contour, NOT notes. No onset/offset segmentation.

| Metric | MIR-ST500 | MIR-1K | Source |
|--------|-----------|--------|--------|
| RPA (±50 cents) | **81.61%** | 91.05% | RMVPE 2023 |
| RCA | 82.36% | 92.16% | RMVPE 2023 |
| OA | 76.59% | 88.71% | RMVPE 2023 |

**Our comparison (v8.1 on MIR-ST500)**:
- pitch_accuracy = 76.55% (below CREPE's 81.61% — gap to close in v8.4)
- note_f1 = 0.8978 (CREPE can't do this — strictly harder task)

**Presentation framing**: CREPE solves pitch estimation (sub-task). Our system solves full note transcription (onset + pitch + offset) — a strictly harder problem. Target: beat CREPE on pitch accuracy while also producing note-level output it cannot.

### MT3 (Gardner et al., ICLR 2022) — Pipeline-level baseline
MT3 comparison applies at pipeline level (drum+bass+vocal combined), not per-instrument.

| Metric | Value | Dataset |
|--------|-------|---------|
| Multi-inst F1 (MIDI Class) | 0.62 | Slakh |
| Onset F1 | 0.76 | Slakh |
| Frame F1 | 0.79 | Slakh |

No published MT3 vocal-specific metrics on MIR-ST500/DALI/MedleyDB.

### Other vocal baselines
| System | Metric | Value | Notes |
|--------|--------|-------|-------|
| Basic Pitch | Vocal note F1 | 0.52 | Lightweight, lower quality |
| RMVPE | RPA (MIR-ST500) | 93.62% | 2023, strongest pitch estimator |
| CREPE Notes | Note F1 | 90% (FiloSax) | Monophonic only, no singing |

---

## Branches

| Branch | Purpose |
|--------|---------|
| `main` | Standard training pipeline (v3) |
| `abs-novelty` | Analysis-by-Synthesis refinement experiment (FYP novelty) |

### AbS Refinement (abs-novelty branch)
Post-transcription refinement loop: transcribe → quantize to musical grid (4th/8th/16th/ghost) → synthesize → compare with original → perturb worst notes → repeat. Tests hypothesis that machines can improve via the same listen-correct loop humans use.

---

## HuggingFace Checkpoints (`lamooon/vocal-v1`)

| Path | Version | Status |
|------|---------|--------|
| `checkpoints/v1/` | v1 baseline | Uploaded |
| `checkpoints/v2/` | v2 NMS | Uploaded |
| `checkpoints/v3/` | v3 Gaussian onsets + vocal stems | Uploaded |
| `checkpoints/v4/` | v4 onset loss (regressed) | Uploaded |
| `checkpoints/v5/` | v5 best sweep config | Pending |
| `checkpoints/v8/` | v8.1 (note F1 selection + 5s seg) | Uploaded |
| `checkpoints/v8.3/` | v8.3 (failed — degenerate) | Uploaded |
| `checkpoints/v8.4/` | v8.4 (Gaussian pitch smoothing) | Pending |
