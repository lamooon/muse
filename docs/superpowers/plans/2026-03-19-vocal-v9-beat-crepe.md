# V9 Vocal: Beat CREPE + Prove AbS — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Beat CREPE's RPA 81.61% on MIR-ST500 and show AbS delivers measurable note F1 improvement, using v8.1 best.pt with inference-time changes only (no retraining).

**Architecture:** New `src/pitch_utils.py` module handles continuous F0 extraction (expected-value from softmax + Viterbi pitch tracking) and RPA metrics. Existing `src/refine.py` gets harmonic scoring (replaces chroma) and continuous pitch perturbations. `train.py` eval path wired to use both.

**Tech Stack:** Python, PyTorch, NumPy, librosa (STFT), mir_eval. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-03-19-vocal-v9-beat-crepe-design.md`

---

## File Map

| File | Role | Status |
|------|------|--------|
| `backend/ml_models/dev/vocal/src/pitch_utils.py` | Expected-value F0, Viterbi decoder, RPA/RCA metrics | **CREATE** |
| `backend/ml_models/dev/vocal/src/refine.py` | Harmonic scoring, continuous perturbations, two-pass refinement | **MODIFY** |
| `backend/ml_models/dev/vocal/train.py` | Eval path: continuous F0 pipeline, RPA reporting, AbS integration | **MODIFY** |
| `backend/ml_models/dev/vocal/TRAINING_REPORT.md` | v9 results section | **MODIFY** |

All paths relative to repo root. Working directory for commands: `backend/ml_models/dev/vocal/`.

---

## Task 0: Run Basic Pitch Baseline on All Test Sets

Establish a proper instrument-agnostic baseline by running Spotify's Basic Pitch on MIR-ST500, DALI, and MedleyDB test splits. This gives apples-to-apples note F1 comparison across all datasets. Also document all baselines in one place.

**Files:**
- Create: `backend/ml_models/dev/vocal/scripts/run_basic_pitch_baseline.py`
- Modify: `backend/ml_models/dev/vocal/TRAINING_REPORT.md`

- [ ] **Step 1: Install basic-pitch**

Run: `pip install basic-pitch`

- [ ] **Step 2: Write baseline evaluation script**

```python
"""Run Basic Pitch on the vocal test set and compute note F1 metrics."""
import json
import sys
import os
import numpy as np
from pathlib import Path

# basic-pitch for inference
from basic_pitch.inference import predict as bp_predict
from basic_pitch import ICASSP_2022_MODEL_PATH

# mir_eval for note metrics
import mir_eval


def load_test_manifest(data_dir, split='test'):
    """Load test split manifest."""
    manifest_path = os.path.join(data_dir, 'splits', f'{split}.json')
    with open(manifest_path) as f:
        return json.load(f)


def run_basic_pitch(audio_path):
    """Run Basic Pitch on an audio file, return list of (onset, offset, pitch_hz)."""
    model_output, midi_data, note_events = bp_predict(audio_path)
    # note_events is a list of (start_time, end_time, pitch_midi, amplitude, pitch_bends)
    notes = []
    for event in note_events:
        onset = event[0]
        offset = event[1]
        midi = event[2]
        hz = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        notes.append((onset, offset, hz))
    return notes


def evaluate_notes(pred_notes, ref_notes, onset_tol=0.05, pitch_tol=50):
    """Compute note-level metrics using mir_eval."""
    if not pred_notes or not ref_notes:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    ref_intervals = np.array([(n[0], n[1]) for n in ref_notes])
    ref_pitches = np.array([n[2] for n in ref_notes])
    pred_intervals = np.array([(n[0], n[1]) for n in pred_notes])
    pred_pitches = np.array([n[2] for n in pred_notes])

    p, r, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_pitches,
        pred_intervals, pred_pitches,
        onset_tolerance=onset_tol,
        pitch_tolerance=pitch_tol,
    )
    return {'precision': p, 'recall': r, 'f1': f1}


def main():
    data_dir = os.environ.get('DATA_DIR', './data')
    manifest = load_test_manifest(data_dir)

    per_dataset = {}
    all_f1s = []

    for entry in manifest:
        audio_path = os.path.join(data_dir, entry['audio'])
        label_path = os.path.join(data_dir, entry['label'])
        source = entry.get('source', 'unknown')

        if not os.path.exists(audio_path):
            continue

        # Load reference notes from CSV
        import csv
        ref_notes = []
        with open(label_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                ref_notes.append((
                    float(row['onset_sec']),
                    float(row['offset_sec']),
                    float(row['pitch_hz']),
                ))

        # Run Basic Pitch
        try:
            pred_notes = run_basic_pitch(audio_path)
        except Exception as e:
            print(f"  SKIP {audio_path}: {e}")
            continue

        metrics = evaluate_notes(pred_notes, ref_notes)
        all_f1s.append(metrics['f1'])

        if source not in per_dataset:
            per_dataset[source] = []
        per_dataset[source].append(metrics['f1'])

        print(f"  [{source}] {os.path.basename(audio_path)}: F1={metrics['f1']:.4f}")

    print(f"\n=== Basic Pitch Baseline Results ===")
    print(f"Overall Note F1: {np.mean(all_f1s):.4f} (n={len(all_f1s)})")
    for ds in sorted(per_dataset):
        vals = per_dataset[ds]
        print(f"  [{ds}] Note F1: {np.mean(vals):.4f} (n={len(vals)})")


if __name__ == '__main__':
    main()
```

- [ ] **Step 3: Run on test set**

Run: `cd backend/ml_models/dev/vocal && python scripts/run_basic_pitch_baseline.py`

Record per-dataset note F1 for MIR-ST500, DALI, MedleyDB.

- [ ] **Step 4: Document all vocal baselines in TRAINING_REPORT.md**

Add a consolidated baselines section:

```markdown
## Vocal Transcription Baselines

### Pitch Estimation (frame-level, no note segmentation)
| System | MIR-ST500 RPA | MIR-1K RPA | Task |
|--------|--------------|------------|------|
| CREPE (Kim 2018) | 81.61% | 91.05% | Pitch only |
| RMVPE (2023) | 93.62% | — | Pitch only |

### Note Transcription (onset + pitch + offset)
| System | MIR-ST500 | DALI | MedleyDB | Overall |
|--------|-----------|------|----------|---------|
| Basic Pitch (Bittner 2022) | TBD | TBD | TBD | ~0.52 (Molina) |
| MT3 (Gardner 2022) | — | — | — | 0.62 (Slakh multi-inst) |
| **Muse v8.1** | **0.8978** | **0.6788** | **0.5929** | **0.7086** |
| **Muse v9 (target)** | **≥0.89** | **TBD** | **TBD** | **≥0.71** |
```

- [ ] **Step 5: Commit**

```bash
git add backend/ml_models/dev/vocal/scripts/run_basic_pitch_baseline.py backend/ml_models/dev/vocal/TRAINING_REPORT.md
git commit -m "feat(vocal): add Basic Pitch baseline script + consolidated baselines table"
```

---

## Task 1: RPA + RCA Metric Functions

Create the core metric functions that will be used to measure progress throughout.

**Files:**
- Create: `backend/ml_models/dev/vocal/src/pitch_utils.py`

- [ ] **Step 1: Create `src/pitch_utils.py` with RPA and RCA**

```python
"""
Pitch utilities for V9: continuous F0, Viterbi decoding, RPA/RCA metrics.
"""

import numpy as np


def compute_rpa(pred_hz, ref_hz, voiced_pred, voiced_ref, tolerance_cents=50):
    """
    Raw Pitch Accuracy: fraction of mutually voiced frames where
    |predicted - reference| <= tolerance in cents.
    Matches CREPE evaluation protocol.
    """
    both_voiced = voiced_pred & voiced_ref
    if not both_voiced.any():
        return 0.0, 0, 0  # rpa, correct, total
    p = pred_hz[both_voiced]
    r = ref_hz[both_voiced]
    ratio = np.clip(p / (r + 1e-8), 1e-8, 1e8)
    cents_diff = 1200.0 * np.log2(ratio)
    correct = np.abs(cents_diff) <= tolerance_cents
    return float(correct.mean()), int(correct.sum()), int(len(correct))


def compute_rca(pred_hz, ref_hz, voiced_pred, voiced_ref, tolerance_cents=50):
    """
    Raw Chroma Accuracy: like RPA but mod-octave (ignores octave errors).
    """
    both_voiced = voiced_pred & voiced_ref
    if not both_voiced.any():
        return 0.0
    p = pred_hz[both_voiced]
    r = ref_hz[both_voiced]
    ratio = np.clip(p / (r + 1e-8), 1e-8, 1e8)
    cents_diff = 1200.0 * np.log2(ratio)
    # Fold to nearest chroma: mod 1200, then take closest to 0
    chroma_diff = cents_diff % 1200.0
    chroma_diff = np.minimum(chroma_diff, 1200.0 - chroma_diff)
    correct = chroma_diff <= tolerance_cents
    return float(correct.mean())


def voicing_metrics(voiced_pred, voiced_ref):
    """
    Break down voicing agreement for diagnostics.
    Returns dict with counts for: both_voiced, both_unvoiced,
    false_positive (pred voiced, ref unvoiced), false_negative.
    """
    tp = (voiced_pred & voiced_ref).sum()
    tn = (~voiced_pred & ~voiced_ref).sum()
    fp = (voiced_pred & ~voiced_ref).sum()
    fn = (~voiced_pred & voiced_ref).sum()
    return {
        'voicing_tp': int(tp), 'voicing_tn': int(tn),
        'voicing_fp': int(fp), 'voicing_fn': int(fn),
    }
```

- [ ] **Step 2: Verify module imports cleanly**

Run: `cd backend/ml_models/dev/vocal && python -c "from src.pitch_utils import compute_rpa, compute_rca, voicing_metrics; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/vocal/src/pitch_utils.py
git commit -m "feat(vocal): add RPA/RCA metrics and voicing diagnostics for v9"
```

---

## Task 2: Expected-Value F0 from Softmax

Add the continuous F0 extraction function to pitch_utils.

**Files:**
- Modify: `backend/ml_models/dev/vocal/src/pitch_utils.py`

- [ ] **Step 1: Add `expected_value_f0` function**

Append to `src/pitch_utils.py`:

```python
import torch
import torch.nn.functional as F


def expected_value_f0(pitch_logits, frame_probs, frame_thresh=0.25, min_pitch=21):
    """
    Compute continuous F0 from pitch softmax using expected value.

    Args:
        pitch_logits: [T, 89] raw logits from pitch head (89 = 88 MIDI + 1 unvoiced)
        frame_probs: [T] sigmoid output from frame head
        frame_thresh: voicing threshold for frame head
        min_pitch: lowest MIDI note (bin 1 = this MIDI note)

    Returns:
        expected_hz: [T] continuous F0 in Hz (0.0 for unvoiced frames)
        expected_midi: [T] continuous MIDI (0.0 for unvoiced frames)
        is_voiced: [T] boolean voicing decision
    """
    softmax_probs = F.softmax(pitch_logits, dim=-1)  # [T, 89]
    unvoiced_prob = softmax_probs[:, 0]               # [T]

    voiced_probs = softmax_probs[:, 1:]               # [T, 88]
    voiced_probs = voiced_probs / (voiced_probs.sum(-1, keepdim=True) + 1e-8)

    midi_bins = torch.arange(88, dtype=torch.float32, device=pitch_logits.device) + float(min_pitch)
    expected_midi = (voiced_probs * midi_bins).sum(-1)  # [T]
    expected_hz = 440.0 * (2.0 ** ((expected_midi - 69.0) / 12.0))

    # Gate: unvoiced bin dominates OR frame head says unvoiced
    is_voiced = (unvoiced_prob < 0.5) & (frame_probs > frame_thresh)
    expected_hz = torch.where(is_voiced, expected_hz, torch.zeros_like(expected_hz))
    expected_midi = torch.where(is_voiced, expected_midi, torch.zeros_like(expected_midi))

    return expected_hz, expected_midi, is_voiced
```

- [ ] **Step 2: Quick smoke test**

Run: `cd backend/ml_models/dev/vocal && python -c "
import torch
from src.pitch_utils import expected_value_f0
logits = torch.randn(100, 89)
# Make frame 50 strongly predict bin 49 (MIDI 69 = A4)
logits[50, :] = -10.0
logits[50, 49] = 10.0  # bin 49 = MIDI 69 (min_pitch=21, so bin index = 69-21+1=49)
frame_probs = torch.ones(100) * 0.8
hz, midi, voiced = expected_value_f0(logits, frame_probs)
print(f'Frame 50: MIDI={midi[50].item():.1f}, Hz={hz[50].item():.1f}, voiced={voiced[50].item()}')
assert abs(midi[50].item() - 69.0) < 0.5, f'Expected ~69, got {midi[50].item()}'
assert voiced[50].item() == True
print('PASS')
"`
Expected: Frame 50 MIDI ~69.0, Hz ~440, voiced=True, then PASS

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/vocal/src/pitch_utils.py
git commit -m "feat(vocal): add expected-value F0 extraction from softmax"
```

---

## Task 3: Viterbi Pitch Tracking

Add the Viterbi decoder with 89 states (88 pitch + 1 unvoiced).

**Files:**
- Modify: `backend/ml_models/dev/vocal/src/pitch_utils.py`

- [ ] **Step 1: Add Viterbi decoder**

Append to `src/pitch_utils.py`:

```python
def viterbi_decode_pitch(pitch_logits, frame_probs, frame_thresh=0.25,
                         min_pitch=21, transition_lambda=5.0,
                         jump_penalty=20.0, voicing_cost=8.0):
    """
    Viterbi pitch tracking with 89 states (88 pitch + 1 unvoiced).

    Args:
        pitch_logits: [T, 89] raw logits
        frame_probs: [T] sigmoid frame probabilities
        transition_lambda: cost multiplier for pitch transitions
        jump_penalty: extra cost per semitone beyond 1 for large jumps
        voicing_cost: fixed cost for transitioning between voiced/unvoiced

    Returns:
        decoded_midi: [T] float array of continuous MIDI values (0 = unvoiced)
        decoded_hz: [T] float array of Hz (0 = unvoiced)
        is_voiced: [T] boolean
    """
    T, num_classes = pitch_logits.shape  # T x 89
    assert num_classes == 89

    softmax = F.softmax(pitch_logits, dim=-1).cpu().numpy()  # [T, 89]
    frame_p = frame_probs.cpu().numpy()  # [T]

    # State 0..87 = pitched (MIDI 21-108), state 88 = unvoiced
    N = 89  # 88 pitch states + 1 unvoiced

    # Observation costs: -log(probability), symmetric formulation
    # Both pitched and unvoiced states combine pitch head + frame head
    obs_cost = np.zeros((T, N), dtype=np.float32)
    voiced_sum = softmax[:, 1:].sum(axis=1, keepdims=True)  # [T, 1]
    voiced_norm = softmax[:, 1:] / (voiced_sum + 1e-10)     # [T, 88]

    # Pitched states: -log(P_pitch_bin * P_frame_voiced)
    obs_cost[:, :88] = -np.log(voiced_norm + 1e-10) - np.log(frame_p[:, None] + 1e-10)
    # Unvoiced state: -log(P_pitch_unvoiced * P_frame_unvoiced)
    obs_cost[:, 88] = -np.log(softmax[:, 0] + 1e-10) - np.log(1.0 - frame_p + 1e-10)

    # Transition costs (precomputed, symmetric)
    trans = np.zeros((N, N), dtype=np.float32)
    for i in range(88):
        for j in range(88):
            delta = abs(i - j)
            if delta <= 1:
                trans[i, j] = transition_lambda * (delta ** 2)
            else:
                trans[i, j] = transition_lambda * 1.0 + jump_penalty * (delta - 1)
        trans[i, 88] = voicing_cost
        trans[88, i] = voicing_cost
    trans[88, 88] = 0.0

    # Viterbi forward pass (vectorized over states)
    V = np.full((T, N), np.inf, dtype=np.float32)
    backptr = np.zeros((T, N), dtype=np.int32)
    V[0] = obs_cost[0]

    for t in range(1, T):
        # V[t-1] is [N], trans is [N, N] -> cost_matrix is [N, N]
        cost_matrix = V[t-1, :, None] + trans  # [from_state, to_state]
        V[t] = cost_matrix.min(axis=0) + obs_cost[t]
        backptr[t] = cost_matrix.argmin(axis=0)

    # Backtrace
    states = np.zeros(T, dtype=np.int32)
    states[-1] = np.argmin(V[-1])
    for t in range(T - 2, -1, -1):
        states[t] = backptr[t + 1, states[t + 1]]

    # Convert to continuous MIDI using expected-value in neighborhood
    decoded_midi = np.zeros(T, dtype=np.float32)
    decoded_hz = np.zeros(T, dtype=np.float32)
    is_voiced = states < 88

    for t in range(T):
        if not is_voiced[t]:
            continue
        center = states[t]
        # Expected value within +/-1 bin of decoded state
        lo = max(0, center - 1)
        hi = min(87, center + 1)
        local_probs = softmax[t, lo+1:hi+2]  # +1 because softmax includes unvoiced at idx 0
        local_probs = local_probs / (local_probs.sum() + 1e-10)
        local_midi = np.arange(lo, hi + 1, dtype=np.float32) + min_pitch
        decoded_midi[t] = (local_probs * local_midi).sum()
        decoded_hz[t] = 440.0 * (2.0 ** ((decoded_midi[t] - 69.0) / 12.0))

    return decoded_midi, decoded_hz, is_voiced
```

- [ ] **Step 2: Smoke test Viterbi**

Run: `cd backend/ml_models/dev/vocal && python -c "
import torch
from src.pitch_utils import viterbi_decode_pitch
# 50 frames: first 20 voiced at A4 (MIDI 69), then 10 unvoiced, then 20 voiced at C5 (72)
T = 50
logits = torch.randn(T, 89) * 0.1
frame_probs = torch.zeros(T)
# Voiced section 1: MIDI 69, bin index in logits = 69-21+1 = 49
for t in range(20):
    logits[t, 49] = 10.0
    frame_probs[t] = 0.9
# Unvoiced section
for t in range(20, 30):
    logits[t, 0] = 10.0  # unvoiced bin
    frame_probs[t] = 0.05
# Voiced section 2: MIDI 72, bin index = 72-21+1 = 52
for t in range(30, 50):
    logits[t, 52] = 10.0
    frame_probs[t] = 0.9
midi, hz, voiced = viterbi_decode_pitch(logits, frame_probs)
print(f'Frame 10: MIDI={midi[10]:.1f}, voiced={voiced[10]}')
print(f'Frame 25: MIDI={midi[25]:.1f}, voiced={voiced[25]}')
print(f'Frame 40: MIDI={midi[40]:.1f}, voiced={voiced[40]}')
assert abs(midi[10] - 69.0) < 1.0, f'Expected ~69, got {midi[10]}'
assert voiced[25] == False, f'Expected unvoiced at frame 25'
assert abs(midi[40] - 72.0) < 1.0, f'Expected ~72, got {midi[40]}'
print('PASS')
"`
Expected: Frame 10 ~69, Frame 25 unvoiced, Frame 40 ~72, PASS

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/vocal/src/pitch_utils.py
git commit -m "feat(vocal): add Viterbi pitch decoder with 89 states (88 pitch + unvoiced)"
```

---

## Task 4: Note Dataclass + Continuous Perturbations in refine.py

Update `Note` to float MIDI and add the new perturbation function.

**Files:**
- Modify: `backend/ml_models/dev/vocal/src/refine.py:27-49` (Note class), `:254-262` (perturbation), `:42-49` (hz_to_midi/midi_to_hz)

- [ ] **Step 1: Update Note.pitch_midi type and conversion functions**

In `src/refine.py`, change `pitch_midi: int` to `pitch_midi: float` in the Note dataclass. Keep all other fields (`grid_level`, `duration` property, `to_tuple` method) intact:
```python
@dataclass
class Note:
    onset: float        # seconds
    offset: float       # seconds
    pitch_hz: float     # Hz
    pitch_midi: float   # MIDI note number (float for sub-semitone precision)
    grid_level: str = 'raw'  # 'raw', '4th', '8th', '16th', 'ghost'

    @property
    def duration(self):
        return self.offset - self.onset

    def to_tuple(self):
        return (self.onset, self.offset, self.pitch_hz)
```

And change `hz_to_midi`:
```python
def hz_to_midi(hz):
    if hz <= 0:
        return 0
    return int(round(69 + 12 * np.log2(hz / 440.0)))
```
to:
```python
def hz_to_midi(hz, quantize=True):
    """Convert Hz to MIDI. Returns int if quantize=True (backward compat), float otherwise."""
    if hz <= 0:
        return 0.0
    midi = 69.0 + 12.0 * np.log2(hz / 440.0)
    return int(round(midi)) if quantize else midi
```

Also fix `score_note_chroma` to handle float pitch_midi (needed for ablation B4):
```python
chroma_bin = note.pitch_midi % 12
```
becomes:
```python
chroma_bin = int(round(note.pitch_midi)) % 12
```

And change `midi_to_hz`:
```python
def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
```
to:
```python
def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))
```

- [ ] **Step 2: Add continuous perturbation function**

After the existing `perturb_note_pitch` function, add:

```python
def perturb_note_pitch_continuous(note: Note, deltas=None) -> List[Note]:
    """Generate pitch perturbations in continuous space (sub-semitone)."""
    if deltas is None:
        deltas = [-12, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 12]
    candidates = []
    for delta in deltas:
        n = deepcopy(note)
        n.pitch_midi = note.pitch_midi + delta
        n.pitch_hz = midi_to_hz(n.pitch_midi)
        candidates.append(n)
    return candidates
```

- [ ] **Step 3: Verify existing code still works**

Run: `cd backend/ml_models/dev/vocal && python -c "
from src.refine import Note, hz_to_midi, midi_to_hz, perturb_note_pitch, perturb_note_pitch_continuous
n = Note(onset=0.5, offset=1.0, pitch_hz=440.0, pitch_midi=69.0)
print(f'Note: MIDI={n.pitch_midi}, Hz={n.pitch_hz}')
old = perturb_note_pitch(n)
print(f'Old perturbations: {len(old)} candidates')
new = perturb_note_pitch_continuous(n)
print(f'New perturbations: {len(new)} candidates, MIDIs={[c.pitch_midi for c in new]}')
assert len(new) == 8
assert abs(new[3].pitch_midi - 68.75) < 0.01  # -0.25 semitone
print('PASS')
"`
Expected: 8 candidates, MIDI values including 68.75, PASS

- [ ] **Step 4: Commit**

```bash
git add backend/ml_models/dev/vocal/src/refine.py
git commit -m "feat(vocal): float MIDI in Note dataclass + continuous pitch perturbations"
```

---

## Task 5: Harmonic Peak Scoring

Replace chroma scoring with STFT harmonic peak matching.

**Files:**
- Modify: `backend/ml_models/dev/vocal/src/refine.py:197-224` (scoring section)

- [ ] **Step 1: Add harmonic scoring function**

After the existing `score_note_chroma` function (keep it for ablation B4), add:

```python
def score_note_harmonics(note: Note, stft_mag: np.ndarray,
                         sr: int = 24000, hop: int = 512,
                         n_fft: int = 4096, n_harmonics: int = 8) -> float:
    """
    Score a note by harmonic peak energy in the original audio's STFT.
    Unlike chroma, this distinguishes octaves and provides pitch-specific scoring.
    No synthesis needed — just look up energy at expected harmonic frequencies.

    Args:
        note: candidate note with pitch_hz
        stft_mag: pre-computed |STFT| magnitude, shape [freq_bins, frames]
        sr: sample rate
        hop: STFT hop length
        n_fft: STFT window size (determines frequency resolution)
        n_harmonics: number of harmonics to check

    Returns:
        score in [0, inf): higher = stronger harmonic evidence
    """
    start_frame = max(0, int(note.onset * sr / hop))
    end_frame = max(start_frame + 1, int(note.offset * sr / hop))
    end_frame = min(end_frame, stft_mag.shape[1])
    if start_frame >= stft_mag.shape[1]:
        return 0.0

    window = stft_mag[:, start_frame:end_frame]
    if window.size == 0:
        return 0.0

    freq_resolution = sr / n_fft
    score = 0.0
    weight_sum = 0.0

    for k in range(1, n_harmonics + 1):
        harmonic_hz = note.pitch_hz * k
        if harmonic_hz > sr / 2:
            break
        # Look at +/-1 bin around expected harmonic for sub-bin precision
        center_bin = harmonic_hz / freq_resolution
        lo = max(0, int(center_bin) - 1)
        hi = min(stft_mag.shape[0] - 1, int(center_bin) + 1)
        if lo > hi:
            continue
        energy = window[lo:hi+1, :].max(axis=0).mean()

        weight = 1.0 / np.sqrt(k)
        score += weight * energy
        weight_sum += weight

    if weight_sum == 0:
        return 0.0

    # Normalize by total energy in window to make scores comparable across notes
    total_energy = window.mean() + 1e-10
    return (score / weight_sum) / total_energy
```

- [ ] **Step 2: Smoke test**

Run: `cd backend/ml_models/dev/vocal && python -c "
import numpy as np
from src.refine import Note, score_note_harmonics
# Fake STFT with energy at A4 harmonics (440, 880, 1320...)
n_fft = 4096
sr = 24000
freq_res = sr / n_fft  # ~5.86 Hz
stft = np.zeros((n_fft // 2 + 1, 100), dtype=np.float32)
for k in range(1, 9):
    hz = 440.0 * k
    b = int(hz / freq_res)
    if b < stft.shape[0]:
        stft[b, :] = 1.0 / k
note_correct = Note(onset=0.0, offset=1.0, pitch_hz=440.0, pitch_midi=69.0)
note_wrong = Note(onset=0.0, offset=1.0, pitch_hz=300.0, pitch_midi=62.0)
s_correct = score_note_harmonics(note_correct, stft, sr, 512, n_fft)
s_wrong = score_note_harmonics(note_wrong, stft, sr, 512, n_fft)
print(f'Correct pitch score: {s_correct:.4f}')
print(f'Wrong pitch score: {s_wrong:.4f}')
assert s_correct > s_wrong, f'Correct ({s_correct}) should beat wrong ({s_wrong})'
print('PASS')
"`
Expected: Correct pitch scores higher than wrong pitch, PASS

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/vocal/src/refine.py
git commit -m "feat(vocal): add harmonic peak scoring for AbS (replaces chroma)"
```

---

## Task 6: Two-Pass Refinement Loop

Rewrite the main `refine_transcription` function to use harmonic scoring with two passes.

**Files:**
- Modify: `backend/ml_models/dev/vocal/src/refine.py:267-389` (refine_transcription)

- [ ] **Step 1: Rewrite `refine_transcription`**

Replace the existing `refine_transcription` function with:

```python
def refine_transcription(
    notes: List[Tuple[float, float, float]],
    audio: np.ndarray,
    sr: int = 24000,
    bpm: Optional[float] = None,
    max_iterations: int = 3,
    note_confidences: Optional[List[float]] = None,
    confidence_threshold: float = 0.85,
    scoring: str = 'harmonics',
    verbose: bool = True,
) -> dict:
    """
    Two-pass Analysis-by-Synthesis refinement:
      Pass 1: Octave correction (+/-12 semitones)
      Pass 2: Fine-tuning (+/-0.25, +/-0.5, +/-1.0 semitones)

    Args:
        notes: raw transcription as (onset, offset, pitch_hz) tuples
        audio: original audio signal
        sr: sample rate
        bpm: beats per minute (auto-detected if None)
        max_iterations: max iterations per pass
        note_confidences: per-note softmax max (for gating)
        confidence_threshold: skip notes above this confidence
        scoring: 'harmonics' (new) or 'chroma' (legacy, for ablation)
        verbose: print progress

    Returns:
        dict with 'notes', 'notes_quantized', 'history', 'bpm', 'num_iterations'
    """
    import librosa

    note_objs = [Note(onset=n[0], offset=n[1], pitch_hz=n[2],
                      pitch_midi=hz_to_midi(n[2], quantize=False))
                 for n in notes]

    if not note_objs:
        return {'notes': [], 'history': [], 'bpm': bpm or 120.0}

    if bpm is None:
        bpm_audio = estimate_tempo(audio, sr)
        bpm_notes = estimate_tempo_from_notes(note_objs)
        bpm = (bpm_audio + bpm_notes) / 2
        if verbose:
            print(f"[AbS] Estimated BPM: {bpm:.1f}")

    # Pre-compute features once
    _hop = 512
    _n_fft = 4096
    if scoring == 'harmonics':
        stft = np.abs(librosa.stft(audio, n_fft=_n_fft, hop_length=_hop))
        score_fn = lambda note: score_note_harmonics(note, stft, sr, _hop, _n_fft)
    else:
        orig_chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=_hop)
        score_fn = lambda note: score_note_chroma(note, orig_chroma, sr, _hop)

    current = list(note_objs)
    history = []

    def should_skip(idx):
        if note_confidences is None or idx >= len(note_confidences):
            return False
        return note_confidences[idx] >= confidence_threshold

    # --- Pass 1: Octave correction ---
    if verbose:
        print("[AbS] Pass 1: Octave correction")

    for iteration in range(max_iterations):
        note_scores = [score_fn(n) for n in current]
        mean_score = float(np.mean(note_scores)) if note_scores else 0.0
        history.append({'pass': 1, 'iteration': iteration,
                        'mean_score': mean_score, 'num_notes': len(current)})

        indexed = sorted(enumerate(note_scores), key=lambda x: x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, _ in indexed[:n_to_fix]:
            if should_skip(idx):
                continue
            best = improved[idx]
            best_score = score_fn(best)
            for delta in [-12, 12]:
                cand = deepcopy(improved[idx])
                cand.pitch_midi = improved[idx].pitch_midi + delta
                cand.pitch_hz = midi_to_hz(cand.pitch_midi)
                s = score_fn(cand)
                if s > best_score:
                    best = cand
                    best_score = s
            if best is not improved[idx]:
                improved[idx] = best
                changes += 1

        if verbose:
            print(f"[AbS]   Pass 1 iter {iteration}: {changes} octave fixes")
        current = improved
        if changes == 0:
            break

    # --- Pass 2: Fine-tuning ---
    if verbose:
        print("[AbS] Pass 2: Fine pitch tuning")

    for iteration in range(max_iterations):
        note_scores = [score_fn(n) for n in current]
        mean_score = float(np.mean(note_scores)) if note_scores else 0.0
        history.append({'pass': 2, 'iteration': iteration,
                        'mean_score': mean_score, 'num_notes': len(current)})

        indexed = sorted(enumerate(note_scores), key=lambda x: x[1])
        n_to_fix = max(1, len(indexed) // 3)
        improved = deepcopy(current)
        changes = 0

        for idx, _ in indexed[:n_to_fix]:
            if should_skip(idx):
                continue
            best = improved[idx]
            best_score = score_fn(best)
            for cand in perturb_note_pitch_continuous(
                    improved[idx], deltas=[-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]):
                s = score_fn(cand)
                if s > best_score:
                    best = cand
                    best_score = s
            if best is not improved[idx]:
                improved[idx] = best
                changes += 1

        if verbose:
            print(f"[AbS]   Pass 2 iter {iteration}: {changes} pitch tweaks")
        current = improved
        if changes == 0:
            break

    refined_notes = [(n.onset, n.offset, n.pitch_hz) for n in current]
    quantized = quantize_notes(current, bpm)
    quantized_notes = [(n.onset, n.offset, n.pitch_hz) for n in quantized]

    return {
        'notes': refined_notes,
        'notes_quantized': quantized_notes,
        'notes_obj': current,
        'history': history,
        'bpm': bpm,
        'num_iterations': len(history),
    }
```

- [ ] **Step 2: Verify the old `scoring='chroma'` path still works**

Run: `cd backend/ml_models/dev/vocal && python -c "
from src.refine import refine_transcription
import numpy as np
audio = np.random.randn(24000).astype(np.float32)  # 1 sec noise
notes = [(0.1, 0.5, 440.0), (0.6, 0.9, 523.25)]
result = refine_transcription(notes, audio, scoring='chroma', verbose=True)
print(f'Refined: {len(result[\"notes\"])} notes, iterations={result[\"num_iterations\"]}')
result2 = refine_transcription(notes, audio, scoring='harmonics', verbose=True)
print(f'Harmonics: {len(result2[\"notes\"])} notes')
print('PASS')
"`
Expected: Both paths run without error, PASS

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/vocal/src/refine.py
git commit -m "feat(vocal): two-pass AbS refinement with harmonic scoring"
```

---

## Task 7: Wire Phase 1 + Phase 2 into train.py Eval Path

Integrate continuous F0, Viterbi, RPA metrics, and the new AbS into the eval function.

**Files:**
- Modify: `backend/ml_models/dev/vocal/train.py:618-696` (eval function note-level section)

- [ ] **Step 1: Add import and continuous F0 path to eval**

At the top of `train.py`, add import:
```python
from src.pitch_utils import expected_value_f0, viterbi_decode_pitch, compute_rpa, compute_rca, voicing_metrics
```

In the `evaluate()` function, after line 622 (`pitch_preds_np = pitch_out.argmax(dim=-1).cpu().numpy()`), add the v9 continuous F0 pipeline. The key changes:

1. After getting `pitch_out`, compute Viterbi-decoded continuous MIDI per sample
2. Use the continuous MIDI in `frames_to_notes` instead of argmax bins
3. Accumulate per-frame continuous Hz + voicing for RPA computation after the loop
4. Report RPA, RCA, voicing diagnostics alongside existing metrics

This is the largest integration point. The existing argmax path stays for backward compatibility — controlled by a flag `use_viterbi` (default True for v9 eval).

- [ ] **Step 2: Add `frames_to_notes` continuous MIDI support**

Add a `continuous_pitch` parameter to `frames_to_notes` (line 253):

```python
def frames_to_notes(onset_probs, frame_probs, pitch_preds,
                    num_frames, fps, min_pitch=21,
                    onset_thresh=0.45, frame_thresh=0.25,
                    min_note_dur_sec=0.05, continuous_pitch=False):
```

In the pitch voting section (line 308-313), change:
```python
voted_pitch = int(np.median(nonzero))
```
to:
```python
voted_pitch = np.median(nonzero)
if not continuous_pitch:
    voted_pitch = int(voted_pitch)
```

And the Hz conversion (line 319-320), change:
```python
midi = voted_pitch + min_pitch - 1
```
to:
```python
if continuous_pitch:
    midi = voted_pitch  # already absolute MIDI from Viterbi
else:
    midi = voted_pitch + min_pitch - 1  # bin index to MIDI
```

- [ ] **Step 3: Add RPA/RCA to metrics output**

After the note-level metrics aggregation (line 666-671), add:
```python
if note_level and all_rpa_data:
    rpa_correct = sum(d['correct'] for d in all_rpa_data)
    rpa_total = sum(d['total'] for d in all_rpa_data)
    metrics['rpa'] = rpa_correct / (rpa_total + 1e-8)
    metrics['rca'] = sum(d['rca_correct'] for d in all_rpa_data) / (rpa_total + 1e-8)
    voicing = {}
    for k in ['voicing_tp', 'voicing_tn', 'voicing_fp', 'voicing_fn']:
        voicing[k] = sum(d.get(k, 0) for d in all_rpa_data)
    metrics['voicing'] = voicing
```

- [ ] **Step 4: Test eval with v8.1 checkpoint**

This step requires the v8.1 best.pt on the GPU farm. The test command:
```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset
```
Expected: should print RPA, RCA, voicing metrics alongside existing metrics. RPA should be >= pitch_accuracy (since RPA has tolerance).

- [ ] **Step 5: Commit**

```bash
git add backend/ml_models/dev/vocal/train.py backend/ml_models/dev/vocal/src/pitch_utils.py
git commit -m "feat(vocal): wire v9 pipeline into eval — continuous F0, Viterbi, RPA metrics"
```

---

## Task 8: Run Phase 1 Ablation (A1-A4)

Execute the ablation experiments from the spec to measure each component's contribution.

**Files:**
- Modify: `backend/ml_models/dev/vocal/TRAINING_REPORT.md`

- [ ] **Step 1: Run A1 (expected-value only, no Viterbi)**

Add a `--no_viterbi` flag to train.py. Run:
```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset --no_viterbi
```
Record: RPA, pitch_accuracy, note F1

- [ ] **Step 2: Run A2 (Viterbi only, integer bins)**

Add a `--no_expected_value` flag. Run:
```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset --no_expected_value
```
Record: RPA, pitch_accuracy, note F1

- [ ] **Step 3: Run A3 (both — full Phase 1)**

```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset
```
Record: RPA, pitch_accuracy, note F1

- [ ] **Step 4: Run A4 (voicing threshold sweep)**

Loop frame_thresh from 0.15 to 0.45 step 0.05:
```bash
for thresh in 0.15 0.20 0.25 0.30 0.35 0.40 0.45; do
  echo "=== frame_thresh=$thresh ==="
  python train.py --eval_only --checkpoint outputs/v8.1/best.pt --frame_threshold $thresh
done
```

- [ ] **Step 5: Record results in TRAINING_REPORT.md**

Add v9 Phase 1 ablation table to TRAINING_REPORT.md.

- [ ] **Step 6: Commit**

```bash
git add backend/ml_models/dev/vocal/TRAINING_REPORT.md
git commit -m "docs(vocal): v9 Phase 1 ablation results"
```

---

## Task 9: Run Phase 2 AbS Ablation (B1-B4) + Final Eval

Run the AbS experiments and record final v9 metrics.

**Files:**
- Modify: `backend/ml_models/dev/vocal/TRAINING_REPORT.md`

- [ ] **Step 1: Run B1 (harmonics + integer perturbations)**

```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset --refine --refine_scoring harmonics --refine_deltas integer
```

- [ ] **Step 2: Run B2 (harmonics + continuous perturbations)**

```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset --refine --refine_scoring harmonics
```

- [ ] **Step 3: Run B3 (full two-pass)**

```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset --refine
```

- [ ] **Step 4: Run B4 (chroma + continuous perturbations — ablation control)**

```bash
python train.py --eval_only --checkpoint outputs/v8.1/best.pt --per_dataset --refine --refine_scoring chroma
```

- [ ] **Step 5: Record all results in TRAINING_REPORT.md v9 section**

Include: before-AbS vs after-AbS note F1 delta, per-dataset breakdown, RPA, RCA, voicing diagnostics. Compare to success criteria.

- [ ] **Step 6: Commit and push**

```bash
git add backend/ml_models/dev/vocal/TRAINING_REPORT.md backend/ml_models/dev/vocal/train.py backend/ml_models/dev/vocal/src/
git commit -m "docs(vocal): v9 final results — Phase 1 + Phase 2 ablations"
git push
```

---

## Task 10: Decision Point — Phase 3 or Done?

After Tasks 8-9, check success criteria:

- [ ] **Step 1: Check RPA > 81.61% on MIR-ST500**

If YES → CREPE beaten. Move to step 3.
If NO → Run Phase 3 diagnostics (per-frame error histogram, softmax entropy, pitch confusion matrix). Plan retraining based on findings.

- [ ] **Step 2: Check AbS delta > +0.01 note F1**

If YES → AbS novelty validated.
If NO → Check ablation B1-B4: is the problem scoring (B1 vs B4) or perturbation granularity (B1 vs B2)? Adjust the weaker component.

- [ ] **Step 3: Upload v9 best.pt to HuggingFace if criteria met**

```bash
python scripts/upload_to_hf.py --version v9
```

- [ ] **Step 4: Final commit with TRAINING_REPORT.md v9 section complete**

```bash
git add -A && git commit -m "v9 complete: beat CREPE RPA, AbS validated"
git push
```
