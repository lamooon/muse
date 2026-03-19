# V1 Training Analysis — Senior ML/Audio Research Engineer Review

## 1. Current System Assessment

### Pipeline
```
Audio (24kHz mono) → MERT-v1-95M encoder (768-dim, weighted layer sum)
→ Linear projection (768→256) → U-Net (channels [256,512,512], 2 down/up blocks)
→ Conformer bottleneck (4 layers, 8 heads, kernel 31) → 3 prediction heads:
  - Onset head: binary (focal loss, α=0.85, γ=2.0, weight=5.0)
  - Frame head: binary (BCE, weight=0.5)
  - Pitch head: 89-class CE (88 pitches + unvoiced, weight=1.0)
```

### Training Setup
- **Data**: 4,296 train / 535 val entries (MIR-ST500 + DALI + MedleyDB)
- **Effective batch**: 16 (batch_size=2 × accumulate_grad=8)
- **Segment**: 5.0s random crop (train), deterministic start=0 (val)
- **Augmentation**: on-the-fly (pitch shift, time stretch, noise, EQ, downsample, vocal bleed)
- **LR**: encoder 1e-5, heads 1e-3, cosine schedule, 2 warmup epochs
- **FP16**: enabled
- **Early stopping**: patience=5 on onset F1
- **Selection**: best validation onset F1

### What Happened
Training ran 14/20 epochs before crashing on `mir_eval` import (missing on GPU farm). Early stopping was at 4/5 patience — would have stopped at epoch 15 anyway. Best model is from **epoch 10**.

## 2. Failure Analysis

### The Numbers (Best = Epoch 10)

| Metric | Value | SOTA Target | Gap |
|--------|-------|-------------|-----|
| **Onset F1** | **0.121** | ~0.85-0.90 | Catastrophic |
| Onset Precision | 0.067 | ~0.85 | 12x too low |
| Onset Recall | 0.650 | ~0.90 | Moderate |
| Frame F1 | 0.707 | ~0.90 | Significant |
| Frame Precision | 0.619 | ~0.88 | Moderate |
| Frame Recall | 0.825 | ~0.92 | Moderate |
| Pitch Accuracy | 0.576 | ~0.85 | Large |

### Critical Diagnosis: The Onset Precision Catastrophe

**The single biggest problem: onset precision is 0.067.** The model predicts onsets on ~15x too many frames. Onset recall is decent (0.65), meaning it finds real onsets but fires on everything else too.

Why this is happening:

1. **Frame-level onset definition is too sparse.** At 50fps, an onset occupies exactly 1 frame out of ~250 frames per 5s segment. That's a 1:250 class ratio. Even with focal loss (α=0.85), the model learns to fire broadly to catch the few positives, tanking precision.

2. **No onset peak-picking / NMS.** The model outputs raw sigmoid probabilities per frame. There's no non-maximum suppression, no minimum gap between onsets, no peak-picking. Every frame above threshold counts as an onset, so a "smeared" activation over 10 frames counts as 10 false positives.

3. **The onset F1 metric is frame-level, not event-level.** Frame-level onset F1 is extremely punishing — a prediction 1 frame (20ms) off from the true onset counts as both a false positive AND a false negative. Event-level onset detection (with ±50ms tolerance) would give very different numbers.

### Secondary Issues

**Pitch accuracy at 57.6%** is also bad. Possible causes:
- Cross-entropy over 89 classes is hard with only ~4.3k tracks
- No pitch continuity constraint — each frame predicts independently
- DALI annotations are known to have alignment noise (±50-100ms)
- MedleyDB F0→note conversion may produce noisy labels (quantization artifacts)

**Frame F1 at 0.707** is actually not terrible — the model has a reasonable sense of when singing is happening. But high recall (0.825) with lower precision (0.619) suggests it over-predicts voicing.

**Training loss plateaued around epoch 7-8** (train loss ~2.27, barely moving). The pitch loss component (~1.87) dominates — onset loss is tiny (~0.017), frame loss moderate (~0.45). The pitch head is struggling.

### Specific Error Patterns (Inferred)

1. **Onset smearing**: high recall + abysmal precision = model fires onset broadly around actual onset positions
2. **Pitch confusion**: 57.6% accuracy suggests octave errors and semitone errors are rampant
3. **Label noise**: DALI is ~85% of training data and has known alignment issues — model may be learning noisy timing
4. **Val segment bias**: deterministic crop (start=0) means validation always evaluates the first 5 seconds, which may be silence/intro in many tracks

## 3. Gap-to-SOTA Analysis

### vs. Modern Systems (ROSVOT, Basic Pitch, CREPE+NoteSegment)

| Aspect | Current | SOTA Systems | Gap |
|--------|---------|--------------|-----|
| **Frame resolution** | 50fps (20ms) | 100-250fps (4-10ms) | 2-5x coarser |
| **Onset detection** | Binary frame classification | Peak detection + NMS, or dedicated onset detector | Missing post-processing |
| **Pitch representation** | 89-bin CE | Continuous F0 regression or high-res (360-bin) | Too coarse |
| **Decoding** | Greedy frame-by-frame | HMM/Viterbi, or learned sequence model | No temporal coherence |
| **Input features** | MERT (speech/music SSL) | Mel spectrogram or CQT + optional pretrained | MERT may not be optimal for pitch |
| **Training data quality** | Mixed (DALI noisy, MedleyDB small) | Clean, curated, often synthetic | Label noise |
| **Post-processing** | None | Min note duration, onset refinement, pitch smoothing | Missing entirely |
| **Multi-resolution** | Single scale | Multi-resolution or multi-scale features | Missing |

### Most Critical Missing Pieces

1. **No post-processing at all** — raw frame predictions → notes with no smoothing, filtering, or refinement
2. **Onset detection has no peak-picking** — treating onsets as binary classification is fundamentally wrong for frame-level prediction
3. **Pitch resolution too low** — 89 bins (semitone resolution) can't capture pitch bends, vibrato, or microtonal content
4. **No temporal modeling in decoding** — each frame is independent, causing fragmentation
5. **Label quality** — DALI alignment noise propagates into onset/offset timing

## 4. Improvement Roadmap

### Quick Wins (1-3 days each, likely measurable gains)

#### QW1: Add onset peak-picking + NMS
- **Why**: The #1 problem. Multiple adjacent frames above threshold all count as onsets.
- **Change**: After sigmoid, apply peak-picking (local max within ±2 frames) and minimum inter-onset gap (50ms).
- **Expected impact**: Onset F1 from 0.12 → 0.40-0.60
- **Complexity**: ~20 lines in `frames_to_notes()`
- **Risk**: None
- **Measure**: Onset F1, onset precision

#### QW2: Fix onset metric to be event-level
- **Why**: Current frame-level onset F1 is misleadingly low. A prediction 1 frame off = 2 errors.
- **Change**: Use mir_eval onset detection with ±50ms tolerance window instead of per-frame comparison.
- **Expected impact**: Reported onset F1 may jump to 0.30-0.50 without any model change — reveals true model quality.
- **Complexity**: Moderate — refactor `compute_metrics()`
- **Risk**: May mask real problems if used alone
- **Measure**: Compare both frame-level and event-level metrics

#### QW3: Add minimum note duration filter
- **Why**: Notes shorter than ~50ms are almost certainly errors (note fragmentation).
- **Change**: In `frames_to_notes()`, drop notes shorter than 50ms.
- **Expected impact**: Reduces false positives, improves note-level F1 by 5-15%
- **Complexity**: 2 lines
- **Risk**: None

#### QW4: Install mir_eval on GPU farm
- **Why**: Training crashed at epoch 15 due to missing `mir_eval`. Note-level metrics never computed.
- **Change**: `pip install mir_eval` in the conda env
- **Expected impact**: Enables proper evaluation
- **Complexity**: 1 command
- **Risk**: None

#### QW5: Fix validation crop bias
- **Why**: Val always evaluates the first 5s (start=0). Many songs start with silence/intro → inflated voicing metrics, deflated onset counts.
- **Change**: Use center crop or random seed per track (fixed seed for reproducibility).
- **Expected impact**: More reliable val metrics
- **Complexity**: 5 lines in dataset.py
- **Risk**: Metrics may initially look worse (more honest)

### Medium-Effort Upgrades (1-2 weeks each)

#### ME1: Higher frame resolution (100fps)
- **Why**: 50fps = 20ms resolution. Onset tolerance is 50ms = only ±2 frames. 100fps gives ±5 frames, much more room.
- **Change**: hop_length 480→240, adjust target frame generation.
- **Expected impact**: Onset F1 +10-20%, pitch accuracy +5%
- **Complexity**: Moderate — cascading changes through dataset, model, metrics
- **Risk**: 2x more frames = higher memory, may need smaller batch or segment
- **Measure**: All metrics

#### ME2: Onset-aware loss weighting
- **Why**: Onset frames are 1:250 ratio. Current focal loss isn't enough.
- **Change**: Use a Gaussian-smoothed onset target (±2 frames) instead of single-frame binary. Or use onset-weighted BCE where frames within ±25ms of a true onset get reduced FP penalty.
- **Expected impact**: Onset F1 +15-30%
- **Complexity**: Moderate — modify `notes_to_frames()` and loss
- **Risk**: Smoothed targets may reduce temporal precision

#### ME3: Pitch head → higher resolution (360 bins, 20 cents each)
- **Why**: 89 bins = semitone resolution. Vibrato, bends, and annotation quantization mean many "correct" predictions are 1 bin off.
- **Change**: Output 360 bins across 6 octaves (20-cent resolution). Use soft targets for training.
- **Expected impact**: Pitch accuracy +10-20%
- **Complexity**: Moderate
- **Risk**: More classes = harder to train, may need more data

#### ME4: Temporal smoothing / HMM decoding
- **Why**: Frame-independent predictions cause note fragmentation and jitter.
- **Change**: Apply Viterbi decoding or simple median filtering on pitch predictions. Enforce minimum note duration at the decoding stage.
- **Expected impact**: Note-level F1 +10-20%, reduces fragmentation
- **Complexity**: Moderate — add decoding module
- **Risk**: Adds latency in streaming scenarios

#### ME5: Per-dataset label quality audit
- **Why**: DALI is 85% of training data but has known alignment noise. The model may be learning wrong timings.
- **Change**: Evaluate per-dataset metrics (`--per_dataset`), identify which source has worst metrics. Consider down-weighting DALI onset loss.
- **Expected impact**: Better calibrated onsets if DALI is the bottleneck
- **Complexity**: Low — already have `--per_dataset` flag
- **Risk**: Reducing DALI weight reduces data scale

### High-Upside Research Bets (2-4 weeks)

#### HU1: Replace MERT with mel spectrogram + CQT backbone
- **Why**: MERT is trained for music tagging/understanding, not fine-grained pitch. Its 75fps internal resolution (then interpolated) may blur onset boundaries. A raw spectrogram input gives the model direct access to harmonic structure.
- **Change**: Replace encoder with mel spectrogram (or CQT) → trainable CNN backbone (like Basic Pitch uses).
- **Expected impact**: Potentially +20% on pitch, +10% on onsets
- **Complexity**: High — new encoder, new input pipeline
- **Risk**: Lose pretrained features; need more training
- **Measure**: All metrics vs MERT baseline

#### HU2: Synthetic data generation
- **Why**: Clean labels are the bottleneck. Synthesize vocals from MIDI using TTS/singing synthesis → perfect labels.
- **Change**: Generate 10k+ synthetic vocal tracks with known pitch/timing using tools like Sinsy, DiffSinger, or simple sinusoidal synthesis.
- **Expected impact**: Potentially +15-25% on all metrics
- **Complexity**: High — synthesis pipeline
- **Risk**: Domain gap between synthetic and real vocals

#### HU3: Self-supervised pitch pretraining
- **Why**: The pitch head is the weakest component. Pre-train on a pitch discrimination task (e.g., "is this frame higher/lower/same pitch as the previous frame?") before fine-tuning.
- **Expected impact**: Pitch accuracy +10-15%
- **Complexity**: High
- **Risk**: May not transfer

#### HU4: CTC loss for onset sequence
- **Why**: Treating onsets as a sequence alignment problem (CTC) naturally handles the sparse frame alignment issue.
- **Expected impact**: Onset detection could improve dramatically
- **Complexity**: High — fundamentally different loss
- **Risk**: CTC assumptions may not fit well

## 5. Concrete Experiments (Ranked)

### Experiment 1: Peak-Picking + Min Duration (QW1 + QW3)
- **Hypothesis**: Most of the onset F1 gap is from missing post-processing, not model quality
- **Change**: Add peak-picking (local max ±2 frames) + min 50ms note filter to `frames_to_notes()`
- **Metrics**: Onset F1, note-level P/R/F1
- **Expected**: Onset F1 0.12 → 0.40+
- **Control**: Compare with/without post-processing on same model
- **Stop/go**: If onset F1 < 0.25 after post-processing, the model itself needs work

### Experiment 2: Gaussian-Smoothed Onset Targets (ME2)
- **Hypothesis**: Single-frame onset targets are too hard for 50fps. Smoothing gives the model more tolerance.
- **Change**: Replace binary onset target with Gaussian (σ=1 frame) centered on onset. Use MSE instead of focal for onset.
- **Metrics**: Onset F1, onset precision
- **Expected**: Precision doubles, recall stays similar
- **Control**: Same data, same model, only target/loss changed
- **Stop/go**: If precision < 0.15, try different σ or keep focal

### Experiment 3: 100fps Resolution (ME1)
- **Hypothesis**: 50fps is too coarse for onset detection (only ±2 frames tolerance)
- **Change**: hop_length 480→240 everywhere
- **Metrics**: All metrics, memory usage, training speed
- **Expected**: Onset F1 +10-20%, pitch acc +5%
- **Control**: Same model architecture, only resolution changed
- **Stop/go**: If OOM, reduce segment length 5.0→3.0s

### Experiment 4: Per-Dataset Ablation
- **Hypothesis**: DALI label noise is hurting onset precision
- **Change**: Train with `--datasets mir_st500 medleydb` (no DALI) and compare
- **Metrics**: Onset F1, pitch accuracy per dataset
- **Expected**: Onset precision may improve without DALI despite less data
- **Control**: Full dataset vs MIR-ST500-only vs DALI-only
- **Stop/go**: If MIR-ST500-only onset F1 > full dataset, DALI labels need cleaning

### Experiment 5: CQT/Mel Input (HU1)
- **Hypothesis**: MERT features are suboptimal for pitch resolution
- **Change**: Replace MERT with 256-bin CQT or 128-bin mel → 4-layer CNN encoder
- **Metrics**: Pitch accuracy, onset F1, training speed
- **Expected**: Faster training (no frozen encoder), potentially better pitch
- **Control**: MERT vs CQT with same U-Net/Conformer/heads
- **Stop/go**: If pitch accuracy < 0.50, MERT features are actually helping

## 6. Metrics and Evaluation Critique

### Current Metrics: Insufficient

| What We Measure | Problem |
|----------------|---------|
| Frame-level onset F1 | Penalizes timing errors double (FP+FN), misleadingly low |
| Frame F1 | OK for voicing, but doesn't measure pitch |
| Pitch accuracy | Only on GT voiced frames — doesn't reflect real inference |

### Recommended Metrics

| Metric | Why |
|--------|-----|
| **Event-level onset F1 (±50ms)** | Standard in MIR. One onset event = one detection. |
| **Note-level F1 (onset only, ±50ms, ±50 cents)** | mir_eval standard. Tests onset + pitch jointly. |
| **Note-level F1 (with offset, 20% or 50ms)** | Full note evaluation. |
| **Raw Pitch Accuracy (RPA)** | Frame-level: % of voiced frames where pitch is within ±50 cents |
| **Raw Chroma Accuracy (RCA)** | Like RPA but ignoring octave — reveals octave error rate |
| **Voicing Recall/FA** | How well the model detects singing vs silence |
| **Per-dataset breakdown** | Already supported via `--per_dataset` |
| **Pitch error histogram** | Distribution of pitch errors in cents — reveals if errors are ±1 semitone vs octave |
| **Note duration distribution** | Predicted vs GT — reveals fragmentation |

### Error Analysis Dashboard
Build a script that for each val track produces:
1. Piano roll visualization (GT vs predicted)
2. Pitch error scatter plot
3. Onset timing error histogram
4. Per-track metrics table sorted by worst

## 7. Actionable Deliverables

### Top 10 Action List (Prioritized)

1. **Install mir_eval on GPU farm** — 1 min, unblocks note-level eval
2. **Add peak-picking + min note duration to `frames_to_notes()`** — 1 hour, biggest impact on onset F1
3. **Add event-level onset F1 metric** — 2 hours, honest measurement of onset quality
4. **Run per-dataset evaluation** — 30 min, identifies if DALI labels are the bottleneck
5. **Gaussian-smoothed onset targets** — 4 hours, addresses onset sparsity problem
6. **Fix val crop bias** (center crop instead of start=0) — 30 min, more reliable metrics
7. **Increase to 100fps** — 1 day, fundamental resolution improvement
8. **Add pitch error histogram / piano roll visualization** — 1 day, diagnosis
9. **Train without DALI** (ablation) — run existing script, answers data quality question
10. **Investigate CQT/mel input vs MERT** — 1 week, could be transformative

### If You Have Only One Week

1. **Day 1**: Install mir_eval, add peak-picking + NMS + min duration filter, add event-level onset metric. Re-evaluate existing best.pt without retraining. This alone may show onset F1 jumping from 0.12 to 0.30-0.50.

2. **Days 2-3**: Implement Gaussian onset targets + 100fps resolution. Retrain.

3. **Days 4-5**: Run per-dataset ablation (all combinations). Generate piano roll visualizations. Analyze where errors concentrate.

### The Single Most Likely Reason This System Is Underperforming

**Missing post-processing.** The model outputs raw frame-level probabilities, and the evaluation treats every frame above threshold as an independent onset prediction. There is no peak-picking, no NMS, no minimum note duration, no pitch smoothing. The model may actually be learning reasonable onset locations, but the "smeared" activations around true onsets generate 10-15x false positives per true onset, destroying precision.

### The Single Change Most Likely to Produce the Largest Gain

**Add onset peak-picking with non-maximum suppression.** In `frames_to_notes()`, instead of treating every frame > threshold as an onset, find local maxima in the onset probability curve with a minimum gap of 50ms. This alone should improve onset F1 from ~0.12 to ~0.40-0.60 with zero retraining.

### Bottleneck Ranking (Biggest → Smallest)

1. **No post-processing** (onset peak-picking, NMS, min duration) — biggest gap
2. **Frame-level onset metric inflating error** — metrics look worse than model quality
3. **Onset target sparsity** (1:250 ratio at 50fps) — hard learning problem
4. **Frame resolution** (50fps too coarse for onsets) — limits timing precision
5. **Pitch representation** (89 bins, semitone) — too coarse for real-world pitch
6. **Label noise** (DALI alignment, MedleyDB F0→note artifacts) — ceiling on what model can learn
7. **MERT features** (designed for music understanding, not pitch tracking) — may not be optimal
8. **No temporal decoding** (frame-independent) — causes fragmentation
9. **Training data scale** (~4.3k tracks) — moderate for this task
10. **Architecture capacity** — probably adequate, not the bottleneck

### Minimum Viable Path to SOTA-ish

```
Week 1: Post-processing + metrics fix → onset F1 0.12 → 0.40+
Week 2: Gaussian onsets + 100fps retrain → onset F1 0.40 → 0.60+
Week 3: HMM decoding + pitch smoothing → note F1 0.50+
Week 4: Data audit + clean DALI or drop + CQT experiment → note F1 0.65+
Week 5: Synthetic data + fine-resolution pitch → note F1 0.75+
```

This gets you from "broken" to "competitive" in ~5 weeks. True SOTA (~0.85+ note F1) would require additional work on label quality, test-time augmentation, and potentially architecture exploration.

---

## Appendix: V1 Training Curves

```
Epoch  Train_Loss  Val_Loss  Onset_F1  Frame_F1  Pitch_Acc
  1      4.458      1.373    0.013     0.212     0.304
  2      3.283      0.990    0.080     0.352     0.440
  3      2.776      0.872    0.079     0.403     0.515
  4      2.585      0.814    0.097     0.577     0.520
  5      2.495      0.807    0.096     0.603     0.532
  6      2.399      0.801    0.108     0.677     0.550
  7      2.328      0.730    0.114     0.702     0.560
  8      2.274      0.758    0.097     0.670     0.564
  9      2.255      0.750    0.105     0.697     0.574
 10*     2.262      0.755    0.121     0.707     0.576   ← best
 11      2.245      0.759    0.088     0.611     0.583
 12      2.238      0.740    0.104     0.684     0.581
 13      2.210      0.738    0.105     0.662     0.591
 14      2.193      0.740    0.099     0.646     0.579
```
* = best model (saved). Training crashed at epoch 15 (mir_eval missing).

**Observations:**
- Val loss plateaued by epoch 7 (~0.73-0.76)
- Train loss still slowly decreasing → model has capacity but learning signal is weak
- Onset F1 extremely noisy between epochs → metric instability from frame-level evaluation
- Pitch accuracy slowly climbing (0.30 → 0.59) — model is learning pitch, just slowly
- Frame F1 peaked at epoch 10 (0.707) — voicing detection is reasonable
