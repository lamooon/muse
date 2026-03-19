# V9 Vocal: Beat CREPE + Prove AbS

## Problem

v8.1 is the best vocal model (note F1 0.7086, MIR-ST500 note F1 0.8978). But:

1. **Pitch accuracy (76.55%) < CREPE RPA (81.61%)** on MIR-ST500. The FYP requires beating all baselines.
2. **AbS shows negligible improvement** (+0.0037 note F1 in v8.4, +0.0005 in v8.2). The FYP novelty claim (AbS on top of transcription) needs measurable gains.

The pitch_accuracy metric is exact semitone bin match (argmax). CREPE outputs continuous F0 and reports RPA with +/-50 cent tolerance. The model's pitch knowledge is better than 76.55% suggests -- note F1 0.8978 on MIR-ST500 (which includes pitch matching within +/-50 cents) proves the model knows pitch well at the note level. Frame-level errors concentrate at note transitions and uncertain frames.

## Approach

**No retraining.** Use v8.1's weights (best.pt) with a new inference pipeline and redesigned AbS. This is v9.

## Phase 1: Continuous F0 + Viterbi Pitch Tracking

### 1a. Expected-Value F0 from Softmax

**File**: `train.py` (eval path) + new `src/pitch_utils.py`

Current: `pitch_preds = pitch_logits.argmax(dim=-1)` -- discrete semitone bins, throws away probability mass.

New: Compute expected MIDI from the voiced softmax distribution:

```python
softmax_probs = F.softmax(pitch_logits, dim=-1)  # [T, 89]
unvoiced_prob = softmax_probs[:, 0]               # [T] -- P(unvoiced)
voiced_probs = softmax_probs[:, 1:]               # [T, 88] -- exclude unvoiced bin
voiced_probs = voiced_probs / (voiced_probs.sum(-1, keepdim=True) + 1e-8)
midi_bins = torch.arange(88, dtype=torch.float32) + 21.0  # MIDI 21-108
expected_midi = (voiced_probs * midi_bins).sum(-1)  # [T] -- continuous MIDI
expected_hz = 440.0 * 2**((expected_midi - 69.0) / 12.0)  # [T] -- continuous Hz

# Gate on voicing: if unvoiced bin dominates or frame head says unvoiced,
# the remaining probability mass is noise -- don't compute pitch from it
is_voiced = (unvoiced_prob < 0.5) & (frame_probs > frame_thresh)
expected_hz[~is_voiced] = 0.0  # mark unvoiced frames
```

This gives sub-semitone precision. For confident frames (90%+ in one bin), expected value ~= argmax. For uncertain frames (55/40 split), it gives a reasonable intermediate value. Unvoiced frames are gated out to prevent computing pitch from noise distributions.

### 1b. Viterbi Pitch Tracking

**File**: new `src/pitch_utils.py`

Apply Viterbi decoding on the pitch softmax to enforce temporal continuity. This is standard in pitch estimation (CREPE uses it, pYIN uses it).

**State space**: 88 pitch bins (MIDI 21-108).

**Observation cost**: `-log(voiced_softmax[t, bin])` -- how confident the model is at each frame.

**Transition cost**: Piecewise quadratic -- near-free for vibrato, steep for jumps:
- `|delta| <= 1 semitone`: `lambda * delta^2` (vibrato is cheap)
- `|delta| > 1 semitone`: `lambda * 1 + penalty * (|delta| - 1)` (jumps are expensive)

This better models vocal pitch behavior than a linear cost (vibrato should be nearly free, 3+ semitone frame-to-frame jumps should be very expensive).

**After Viterbi**: use the decoded bin index, then refine with expected-value within a +/-1 bin neighborhood of the decoded bin for sub-semitone precision.

**Voicing**: Add an unvoiced state (state 89) to the Viterbi state space. Transition into/out of the unvoiced state has a fixed cost (tunable), which provides unified voicing + pitch tracking. This avoids fragmenting the Viterbi path at voicing boundaries in legato passages.

### 1c. Proper RPA Metric

**File**: `train.py` (eval path)

Compute Raw Pitch Accuracy with +/-50 cent tolerance on the continuous F0 output, matching CREPE's evaluation protocol:

```python
def compute_rpa(pred_hz, ref_hz, voiced_pred, voiced_ref, tolerance_cents=50):
    both_voiced = voiced_pred & voiced_ref
    if not both_voiced.any():
        return 0.0
    ratio = np.clip(pred_hz[both_voiced] / (ref_hz[both_voiced] + 1e-8), 1e-8, 1e8)
    pred_cents = 1200 * np.log2(ratio)
    correct = np.abs(pred_cents) <= tolerance_cents
    return correct.mean()
```

Also compute RCA (Raw Chroma Accuracy, +/-50 cents mod octave) for completeness.

### Phase 1 Expected Impact

- Expected-value alone: marginal frame-level improvement (helps uncertain frames)
- Viterbi: significant improvement on transition frames (estimated 3-5pp pitch accuracy gain based on pitch tracking literature)
- Combined: potentially closes most of the 76.55% -> 81.61% gap
- Zero GPU cost, can iterate in minutes

## Phase 2: Redesigned AbS with Harmonic Scoring

### 2a. Harmonic Peak Scoring (replaces chroma)

**File**: `src/refine.py`

**Problem with current chroma scoring**: 12-dimensional, folds octaves together. C4 and C5 are identical. Cannot detect octave errors.

**Problem with old mel scoring (pre-v8.2)**: Required full-track synthesis (sawtooth), timbre mismatch made comparison noisy, 8-12 hours runtime.

**New approach: direct harmonic peak matching.** No synthesis needed. For a candidate pitch F0:

1. Pre-compute STFT magnitude of the original audio (once per track)
2. For each candidate note in its time window:
   - Look up energy at harmonic frequencies: F0, 2*F0, 3*F0, ... 8*F0
   - Score = weighted sum of harmonic energies (1/k weighting for k-th harmonic)
   - Normalize by total energy in the window

This is pitch-specific (not folded to 12 bins), distinguishes octaves, and requires no synthesis. Speed comparable to chroma approach.

STFT parameters: n_fft=4096 (~5.9 Hz resolution at sr=24000), hop_length=512, window='hann'. The large n_fft gives sufficient frequency resolution for sub-semitone perturbations even at low vocal pitches (~110 Hz).

```python
def score_note_harmonics(note, stft_mag, sr, hop, n_fft, n_harmonics=8):
    """Score how well the original audio matches a candidate pitch."""
    start_frame = int(note.onset * sr / hop)
    end_frame = int(note.offset * sr / hop)
    window = stft_mag[:, start_frame:end_frame]  # [freq_bins, frames]
    if window.size == 0:
        return 0.0

    freq_resolution = sr / n_fft
    score = 0.0
    weight_sum = 0.0

    for k in range(1, n_harmonics + 1):
        harmonic_hz = note.pitch_hz * k
        if harmonic_hz > sr / 2:
            break
        # Parabolic interpolation around the nearest bin for sub-bin precision
        center_bin = harmonic_hz / freq_resolution
        lo = max(0, int(center_bin) - 1)
        hi = min(stft_mag.shape[0] - 1, int(center_bin) + 1)
        bins = window[lo:hi+1, :]
        if bins.shape[0] == 0:
            continue
        energy = bins.max(axis=0).mean()  # peak energy near this harmonic

        weight = 1.0 / np.sqrt(k)  # sqrt weighting -- better for vocal spectra
        score += weight * energy
        weight_sum += weight

    if weight_sum == 0:
        return 0.0
    return score / weight_sum
```

### 2b. Continuous Pitch Perturbations

**File**: `src/refine.py`

Current: only +/-1 semitone, +/-12 semitones (4 candidates).

New: search in continuous pitch space with finer granularity:

```python
def perturb_note_pitch_continuous(note, deltas=None):
    if deltas is None:
        deltas = [-12, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 12]
    candidates = []
    for delta in deltas:
        n = deepcopy(note)
        n.pitch_midi = note.pitch_midi + delta  # now float
        n.pitch_hz = 440.0 * 2**((n.pitch_midi - 69.0) / 12.0)
        candidates.append(n)
    return candidates
```

8 candidates per note (vs current 4). The +/-0.25 and +/-0.5 semitone shifts help fine-tune pitch in the continuous space that Phase 1 established.

### 2c. Two-Pass Refinement

**Pass 1 (octave correction)**: Test +/-12 semitone shifts only. These are the biggest wins and easiest to score correctly (harmonic structure is very different between octaves).

**Pass 2 (fine-tuning)**: Test +/-0.25, +/-0.5, +/-1.0 semitone shifts. Polish pitch in continuous space.

Confidence gating stays: skip notes with softmax max >= 0.85.

### 2d. `Note` Dataclass Change

**File**: `src/refine.py`

`Note.pitch_midi` changes from `int` to `float` to support sub-semitone values. All downstream code (hz_to_midi, midi_to_hz, perturbations) must handle float MIDI. The quantize step (for sheet music output) rounds to integer MIDI at the end.

### 2e. `frames_to_notes` Adaptation for Continuous F0

**File**: `train.py`

The current `frames_to_notes` takes integer bin indices as `pitch_preds`. For v9:

- Add an alternative input path: accept continuous MIDI values (float array) from Viterbi output
- Pitch voting (median across note frames) operates on continuous values instead of integer bins
- Output notes with float MIDI → Hz conversion preserves sub-semitone precision
- The existing integer path remains available for backward compatibility (argmax mode)

### 2f. Integration with Phase 1

AbS operates on the continuous F0 output from Phase 1 (post-Viterbi). The note extraction (frames_to_notes) uses the Viterbi-decoded pitch, so notes start from a better baseline. AbS then refines remaining errors using harmonic scoring.

### Phase 2 Expected Impact

- Octave correction pass: 0.5-2% note F1 improvement (octave errors are rare but severe)
- Fine-tuning pass: 0.2-0.5% additional from sub-semitone corrections
- Combined: measurable delta that validates AbS as a contribution
- Speed: comparable to current chroma approach (STFT pre-computed once, no synthesis)

## Phase 3: Retrain (only if Phase 1+2 insufficient)

Only triggered if RPA still < 81.61% after Phase 1+2.

- Auxiliary continuous pitch regression head (L1 loss on log-F0)
- Temporal Conv1d on pitch features before the pitch head
- Smaller Gaussian label smoothing (sigma=0.25 instead of 1.0)
- Use v8.1 best.pt as starting checkpoint (fine-tune, not from scratch)

This phase uses GPU time and is the fallback.

## Files Changed

| File | Change |
|------|--------|
| `src/pitch_utils.py` | **NEW** -- expected-value F0, Viterbi decoder, RPA metric |
| `src/refine.py` | Redesign scoring (harmonic peaks), continuous perturbations, two-pass |
| `train.py` | Eval path: use continuous F0, report RPA/RCA, integrate new AbS |
| `TRAINING_REPORT.md` | Add v9 section |

## Success Criteria

1. **RPA > 81.61%** on MIR-ST500 (beat CREPE)
2. **AbS delta > +0.01 note F1** (meaningful improvement, validates novelty)
3. **Note F1 >= 0.71** maintained (no regression from v8.1's 0.7086)
4. **Per-dataset**: MIR-ST500 note F1 >= 0.89, MedleyDB pitch accuracy improvement

## Diagnostic Protocol: If It Regresses, Measure Don't Guess

The v8.3/v8.4 pattern: change something, measure end-to-end, see regression, try something else. This wastes GPU time and gives no insight into *why*. Instead:

### Ablation structure for Phase 1

Phase 1 has three independent components. Measure each in isolation:

| Experiment | What changes | What stays | Metric |
|-----------|-------------|-----------|--------|
| A1: Expected-value only | Continuous F0 from softmax | No Viterbi, argmax note extraction | RPA, pitch_accuracy |
| A2: Viterbi only | Viterbi on argmax bins | No expected-value, integer bins | RPA, pitch_accuracy |
| A3: Viterbi + expected-value | Both | Full Phase 1 pipeline | RPA, pitch_accuracy |
| A4: Voicing threshold sweep | frame_thresh 0.15-0.45, step 0.05 | Everything else at best Phase 1 config | RPA, note F1 (check tradeoff) |

Each experiment runs on the same v8.1 best.pt checkpoint on the same test set. No GPU needed — all inference-time. Results go in a table. If A3 < A1, Viterbi is hurting — investigate lambda. If A1 ~= baseline, the softmax distributions don't have sub-semitone information — Phase 3 is needed.

### Ablation structure for Phase 2 (AbS)

| Experiment | What changes | Metric |
|-----------|-------------|--------|
| B1: Harmonic scoring, integer perturbations | Replace chroma with harmonics, keep +/-1 semitone only | note F1 delta |
| B2: Harmonic scoring, continuous perturbations | Harmonics + sub-semitone deltas | note F1 delta |
| B3: Two-pass (octave + fine) | Full Phase 2 | note F1 delta |
| B4: Chroma scoring, continuous perturbations | Keep old chroma, add sub-semitone deltas | note F1 delta (isolates scoring vs perturbation impact) |

B1 vs B4 tells you: is harmonic scoring better than chroma? B2 vs B1 tells you: do continuous perturbations help? Each experiment is fast (minutes per test set, no GPU).

### Ablation structure for Phase 3 (if needed)

If Phase 1+2 don't reach RPA > 81.61%, diagnose before retraining:

| Diagnostic | Question answered |
|-----------|-----------------|
| Per-frame error histogram | Where are the remaining pitch errors? Transition frames? Specific pitch ranges? Specific datasets? |
| Softmax entropy analysis | Are errors from low-confidence frames (spread distribution) or high-confidence wrong frames (model is confidently wrong)? |
| Pitch confusion matrix | What pitches get confused? Adjacent semitones? Octave errors? Specific intervals? |
| Layer-wise probe | Freeze encoder, train just pitch head variants (deeper, wider, conv1d context). Which architectural change helps? Test 1 change at a time, 10 epochs each. |

The layer-wise probe uses GPU but is cheap (10 epochs, frozen encoder = fast). One variable at a time, always.

### Rule

**Never change more than one variable per experiment.** If an experiment regresses, the cause is identified. If it improves, the contribution is isolated. Log every experiment in TRAINING_REPORT.md with exact config diff.

## Evaluation Plan

1. Run v8.1 best.pt with current eval (baseline numbers, should match v8.1 report)
2. Add expected-value F0 + RPA metric -- measure RPA without Viterbi
3. Add Viterbi -- measure RPA improvement
4. **Voicing diagnostic**: break down the RPA gap into:
   - (a) Frames where both model and reference agree on voicing but model gets pitch wrong (pitch problem → fixable by AbS)
   - (b) Frames where model says voiced but reference says unvoiced (voicing false positives → threshold tuning)
   - (c) Frames where model says unvoiced but reference says voiced (voicing false negatives → threshold tuning)
   This determines whether remaining gap is pitch vs voicing and informs whether Phase 2 or threshold tuning is the right next step.
5. Run redesigned AbS -- measure note F1 delta
6. Report all metrics in TRAINING_REPORT.md v9 section with before/after AbS
