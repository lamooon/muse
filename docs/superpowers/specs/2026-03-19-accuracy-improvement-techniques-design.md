# Accuracy Improvement Techniques: Design Specification

**Date:** 2026-03-19
**Scope:** Three additive techniques to improve vocal and bass transcription accuracy
**Instruments:** Bass (primary), Vocal (secondary). Drums excluded (already beating benchmark).

### Prerequisites

**MERT model ID mismatch:** `bass_train_v4_hf.py` uses `MERT-v1-330M` (1024-dim) while `inference.py` loads `MERT-v1-95M` (768-dim). This must be reconciled before Bass V5 retraining — update inference code to match whatever MERT variant is used for training.

**MERT sample rate mismatch:** `bass_train_v4_hf.py` feeds MERT at 16kHz (`SAMPLE_RATE = 16000`) while `inference.py` uses 24kHz (`mert_sample_rate = 24000`). This is intertwined with the model ID choice — MERT-v1-330M and MERT-v1-95M may expect different sample rates. Both mismatches must be resolved together before V5 retraining.

**Vocal architecture:** The current prod model (`VocalTranscriber`: CNN+BiLSTM, 48 pitch bins, 50fps, mel input at 16kHz) differs from the dev training architecture (`VocalTranscriptionModel`: MERT + U-Net + Conformer, 88 pitch bins, 100fps, 24kHz). This spec's TTA design targets the **prod architecture** (48 bins, 50fps). If the vocal 번외 experiment changes architecture, TTA parameters (bin count, frame rate, input pipeline) must be updated accordingly.

---

## Overview

Three techniques that layer on top of the existing Muse pipeline without replacing core architecture:

1. **Test-Time Augmentation (TTA)** via pitch-shifted aggregation — inference-only improvement
2. **Demucs-separated training data** — close the clean-stem vs separated-stem distribution gap
3. **DDSP bass data augmentation** — expand labelled bass data with realistic neural synthesis

### Execution Order

```
Technique 1 (TTA)          → immediate, no dependencies
Technique 3 (DDSP gen)     → fine-tune DDSP, generate stems, upload to HF
Technique 2 (Demucs sep)   → stream Slakh mixes, run Demucs, upload to HF
Retrain bass (번외)          → clean + Demucs-separated + DDSP-generated
Retrain vocal (번외)         → clean + Demucs-separated MIR-ST500
```

### Storage Budget

| Location | Capacity | Current Usage | Available |
|----------|----------|---------------|-----------|
| HuggingFace | 8TB+ | ~75GB | ~7.9TB |
| GPU farm | 50GB | ~23GB (streamed) | ~27GB |

GPU farm uses WebDataset streaming — only current batch in memory, no full download.

---

## Technique 1: Test-Time Pitch-Shifted Aggregation

### Summary

At inference time, create pitch-shifted copies of the input audio, run each through the transcription model, shift predictions back to original pitch, and aggregate soft probabilities before post-processing.

**Paper:** McLeod, "No Data Required: Zero-Shot Domain Adaptation for Automatic Music Transcription," ICASSP 2025.

### Scope

- Modifies: `backend/ml_models/prod/inference.py` only
- Applies to: `transcribe_bass()` and `transcribe_vocals()`
- No retraining, no new data, no HF changes

### Design

#### Pitch Shifting

Use `torchaudio.functional.pitch_shift()` (GPU-accelerated, no disk I/O).

Default shifts: `[-2, -1, 0, +1, +2]` semitones (5 versions).

Configurable via `TranscriptionConfig`:
```python
tta_shifts: list[int] = [-2, -1, 0, +1, +2]  # set to [0] to disable
```

#### Dual Sample Rate Handling (Bass)

Bass inference uses two sample rates: 24kHz (MERT) and 22kHz (HCQT). The correct approach:

1. Pitch-shift the **raw source audio once** at its original sample rate
2. Resample the pitch-shifted audio to 24kHz for MERT and 22kHz for HCQT independently
3. This ensures both branches see the same pitch-shifted content without phase misalignment

This mirrors the existing `transcribe_bass()` flow which already loads and resamples from a single source file.

#### CQT Shift Equivariance (Bass HCQT)

The HCQT uses CQT with 12 bins per octave. A semitone pitch shift in the audio maps to exactly 1 bin shift in the CQT frequency axis. This means the HCQT representation is inherently shift-equivariant for integer semitone shifts — the probability column rolling in the aggregation step correctly aligns the HCQT-derived features. This property is specific to log-frequency representations and would NOT hold for linear-frequency spectrograms.

#### Aggregation Strategy

Aggregate at the **soft probability level** (before thresholding), not on hard binary decisions. This preserves onset peak shapes for downstream NMS peak-picking.

**Bass aggregation** (independent binary probabilities per pitch bin):

```
For each shift s in tta_shifts:
    1. Pitch-shift source audio by s semitones
    2. Resample to 24kHz (MERT) and 22kHz (HCQT)
    3. Run model forward → onset_probs (T, 40), frame_probs (T, 40)
    4. Roll probability columns by -s to align back to original pitch
    5. Mask edge bins that have no valid data for this shift
    6. Accumulate with uniform weight: onset_sum += onset_probs
                                       frame_sum += frame_probs
                                       count_map += valid_mask

Final probs = onset_sum / count_map  (per-bin, accounts for edge masking)
→ Continue with existing post-processing (NMS, thresholding, note extraction)
```

**Vocal aggregation** (softmax categorical pitch + binary voiced):

The vocal model outputs pitch as a softmax distribution (probabilities sum to 1 across bins). Averaging shifted softmax distributions would over-smooth peaks. Instead, aggregate in **logit space**:

```
For each shift s in tta_shifts:
    1. Pitch-shift audio by s semitones
    2. Run model forward → pitch_logits (T, 48), voiced_probs (T, 1)
    3. Roll pitch_logits columns by -s (logits, not probabilities)
    4. Mask edge bins
    5. Accumulate: logit_sum += pitch_logits
                   voiced_sum += voiced_probs

Final pitch_probs = softmax(logit_sum / N_valid)  (average logits, then softmax)
Final voiced_probs = voiced_sum / N_shifts
→ Continue with existing post-processing
```

**Why uniform weights:** Confidence-weighted averaging (e.g., weighting by mean activation) would bias toward shifts that produce spuriously high activations from artefacts, amplifying false positives. Uniform weights are more robust.

#### Edge Handling

- Bass: 40 pitch bins (MIDI 28-67). Shifting +2 means top 2 bins have no data from that version. Mask those bins (set weight to 0) during aggregation for that version.
- Vocal: 48 pitch bins (MIDI 36-83). Same masking logic.
- Drums: Not applicable (no pitch dimension). TTA skipped for drums.

#### Inference Time Impact

- 5x model forward passes per audio chunk
- Pitch shifting is fast (~10ms per shift on GPU)
- Bass overhead is higher than 5x due to HCQT recomputation per shift (CPU-bound `librosa.cqt`)
- Realistic estimate: **5-7x wall-clock time** for bass, ~5x for vocal
- Configurable: user can reduce to 3 shifts or disable entirely

### Integration Point

Wraps around the existing chunked inference loop. New function:

```python
def transcribe_with_tta(audio, model, config, tta_shifts):
    """
    Runs model on pitch-shifted versions and aggregates probabilities.
    Called from transcribe_bass() and transcribe_vocals() when tta_shifts != [0].
    """
```

The existing `transcribe_bass()` / `transcribe_vocals()` methods gain a conditional:
- If `config.tta_shifts == [0]`: existing behavior (no change)
- Otherwise: call `transcribe_with_tta()` which returns aggregated probabilities

---

## Technique 2: Train on Demucs-Separated Audio

### Summary

Run Demucs on polyphonic mixes to produce separated stems, then train transcription models on a mix of clean isolated stems and Demucs-separated stems. This closes the distribution gap between training (clean) and inference (Demucs-processed).

### Data Sources

#### Bass

- **Source mixes:** `DreamyWanderer/Slakh2100-FLAC-Redux-Reduced` on HuggingFace (1,289 tracks with `mix.flac`). Public dataset.
- **Labels:** Existing MIDI from `lamooon/u3571824-fyp-backup/bass_dataset_v4/slakh_bass/` — matched by Slakh track ID.
- **Coverage:** 1,289 of 1,572 bass tracks have corresponding mixes (~82%). The remaining 283 tracks use clean stems only.
- **Output:** ~1,289 Demucs-separated `bass.wav` files → uploaded to HF as `bass_dataset_v4/slakh_bass_demucs/{split}/Track{N}/bass.flac`

#### Vocal

- **Source mixes:** MIR-ST500 (385 tracks). Polyphonic mixes downloaded via yt-dlp.
- **Labels:** Existing note-level CSVs on `lamooon/vocal-v1`.
- **Output:** 385 Demucs-separated `vocals.wav` files → uploaded to HF under `lamooon/vocal-v1` as a new tar (`vocal_v1_mir_st500_demucs.tar`).
- **DALI:** ~4,927 tracks could also be Demucs-separated, but deprioritized (noisy labels, large volume). MIR-ST500 first.

### Preprocessing Pipeline

Run locally (not on GPU farm). One-time offline step. Requires a local GPU for Demucs inference (~4GB VRAM) and temporary disk space for separated stems (~20GB for 4 stems per track, only bass/vocal retained).

```
Phase 1: Bass separation
    Stream mix.flac from DreamyWanderer/Slakh2100-FLAC-Redux-Reduced
      ↓
    For each track with a matching bass MIDI in bass_dataset_v4:
      Run htdemucs(mix.flac) → extract bass stem only
      Save as FLAC (same sample rate as original)
      ↓
    Batch upload to HF:
      CommitOperationAdd, 50 files/commit
      Target: bass_dataset_v4/slakh_bass_demucs/{split}/Track{N}/bass.flac
      Resume log: slakh_demucs_uploaded.log

Phase 2: Vocal separation
    Download MIR-ST500 mixes (yt-dlp, already have script)
      ↓
    Run htdemucs on each → extract vocals stem
      ↓
    Package as vocal_v1_mir_st500_demucs.tar
    Upload to lamooon/vocal-v1
```

### Training Dataloader Changes

#### Bass (`bass_train_v4_hf.py`)

Add to config:
```python
USE_DEMUCS_STEMS: bool = True
DEMUCS_MIX_RATIO: float = 0.5  # probability of using Demucs stem vs clean stem
```

**Manifest integration:** The existing manifest JSON maps `{split, track} → {hf_audio, hf_midi}`. Extend each entry with an optional `hf_audio_demucs` field pointing to the Demucs-separated path. The dataloader resolves via `hf_hub_download()` as it does today:

```python
# In manifest (extended):
{
    "split": "train", "track": "Track00466",
    "hf_audio": "bass_dataset_v4/slakh_bass/train/Track00466/bass.flac",
    "hf_audio_demucs": "bass_dataset_v4/slakh_bass_demucs/train/Track00466/bass.flac",
    "hf_midi": "bass_dataset_v4/slakh_bass/train/Track00466/bass.mid"
}

# In dataloader __getitem__:
if self.use_demucs and random.random() < self.demucs_mix_ratio:
    audio_key = "hf_audio_demucs"
else:
    audio_key = "hf_audio"

# Falls back to clean stem if Demucs path doesn't exist (283 tracks without mixes)
audio_path = hf_hub_download(repo_id, entry.get(audio_key, entry["hf_audio"]))
# MIDI labels are identical either way
```

**Note:** The 283 tracks without Demucs-separated versions (non-Slakh: 17 IDMT + 45 augmented + ~221 Slakh tracks not in DreamyWanderer dataset) will always use clean stems. Their manifest entries will have no `hf_audio_demucs` field.

#### Vocal (`train.py` / `dataset.py`)

Same pattern: add `demucs_mix_ratio` config, randomly swap clean ↔ Demucs-separated per sample.

### Estimated Data Size

- Bass Demucs stems: ~1,289 FLAC files × ~10MB avg = ~13GB
- Vocal Demucs stems: 385 WAV files × ~5MB avg = ~2GB
- Total new HF upload: ~15GB

---

## Technique 3: DDSP Bass Data Augmentation

### Summary

Fine-tune a DDSP (Differentiable Digital Signal Processing) model on real bass recordings, then use it to synthesize new bass audio from existing Slakh MIDI files with realistic timbres. This expands the labelled bass training set with audio that sounds like real instruments rather than synthetic renders.

**Reference:** Engel et al., "DDSP: Differentiable Digital Signal Processing," ICLR 2020.

### Why DDSP

- Bass is **monophonic** — DDSP's core design assumption (harmonic + noise model)
- Pitch/timing alignment is **guaranteed by architecture** — DDSP takes f0 + loudness as input and synthesizes audio, so MIDI labels remain exact ground truth
- **Timbre transfer**: train on real recordings, render new MIDI sequences in that timbre
- Pretrained checkpoints available (Magenta ships violin/flute/trumpet) — fine-tuning with transfer learning reduces data requirements
- **Caveat:** Pretrained models are for bowed/blown sustaining instruments. Bass guitar has percussive attacks, string buzz, and short sustain. Transfer learning may require more adaptation than expected — treat DDSP quality validation as an early go/no-go gate (see Validation section)

### Training Data for DDSP

**Primary:** 17 IDMT-SMT real recorded bass tracks (isolated, with note-level XML annotations). These are genuinely real recordings, not synthetic renders.

**Optional expansion:**
- GuitarSet (real bass guitar recordings, public dataset)
- URMP (real double bass recordings, public dataset)
- The 45 Scarbee MM augmented tracks are high-quality sampled but not "real" — can include as supplementary

### DDSP Fine-Tuning Pipeline

```
Phase 1: Prepare DDSP training data
    Load 17 IDMT bass tracks
      ↓
    Extract f0 from audio via CREPE (not from XML annotations — DDSP
      needs continuous frame-level f0 with natural micro-variations,
      not discrete note events)
    Extract loudness (A-weighted dB)
    Extract audio frames (aligned with f0/loudness)
      ↓
    Format as DDSP TFRecord dataset

Phase 2: Fine-tune DDSP
    Load pretrained DDSP autoencoder checkpoint (Magenta)
      ↓
    Fine-tune decoder on IDMT bass data
    Encoder learns timbre embeddings (z_timbre) per track
      ↓
    ~2-3 hours on single GPU
    Output: fine-tuned DDSP model + 17 timbre embeddings

Phase 3: Generate bass audio
    For each of 1,572 Slakh bass MIDI files:
      Extract f0 contour from MIDI at DDSP frame rate (~250fps)
        - Note transitions: instantaneous step (bass is plucked, not legato)
        - Rest periods: f0 = 0 (DDSP silent mode)
        - Add random micro-pitch modulation (±5-10 cents, ~5Hz LFO)
          to avoid mechanical-sounding flat pitch
      Extract loudness envelope from MIDI velocity
        - Note onset: sharp attack (~10ms ramp)
        - Sustain: exponential decay (plucked string model)
        - Rest: silence
        ↓
      For each of N timbre embeddings (select 2-3 diverse timbres):
        DDSP.decode(f0, loudness, z_timbre) → audio waveform
        Apply acoustic augmentation (reverb, noise, EQ — existing pipeline)
        Save as FLAC
          ↓
    Result: 1,572 × 2-3 timbres = ~3,100-4,700 new stems

Phase 4: Upload to HF
    Batch upload via CommitOperationAdd (50 files/commit)
    Target: bass_dataset_v4/ddsp_generated/{timbre_id}/Track{N}/bass.flac
    Include metadata: source_midi, timbre_source (which IDMT track), generation params
```

### Timbre Selection

From the 17 IDMT tracks, cluster timbre embeddings and select 2-3 maximally diverse timbres:
- Likely candidates: finger bass (warm), picked bass (bright/attack-heavy), fretless (smooth)
- Can also interpolate between embeddings for novel timbres

### Training Integration

Add to bass dataloader alongside clean and Demucs stems:

```python
# Per-sample random selection (initial conservative ratios):
# 50% clean isolated stem (existing)
# 25% Demucs-separated stem (Technique 2)
# 25% DDSP-generated stem (Technique 3)
```

Ratios configurable as hyperparameters. Start conservative with DDSP at 25% (not 30%) — increase after validating that generated data improves rather than degrades validation metrics. MIDI labels are exact for all three sources.

### Estimated Data Size

- 3,100-4,700 FLAC files × ~8MB avg = ~25-38GB
- HF upload: ~100-150 batch commits (well under 128/hr with pacing)
- GPU farm: streamed via WebDataset, not fully downloaded

### Validation

**Early go/no-go gate** — run BEFORE committing to full generation pipeline:

1. **Fine-tune DDSP on 17 IDMT tracks** (~2-3h)
2. **Generate 5-10 test samples** using diverse Slakh MIDI files
3. **Listening test**: Do they sound like real bass recordings, not synthetic?
4. **Spectral comparison**: Compare mel spectrograms of DDSP output vs IDMT originals — check for artefacts, missing transient attacks, unrealistic harmonics
5. **Transcription sanity check**: Run existing bass model on generated audio — if onset F1 < 0.5 on these samples, generation quality is too low

**If DDSP quality fails the gate:** Fall back to FluidSynth + diverse SoundFonts for bulk generation (lower quality but guaranteed to work). The FluidSynth fallback still provides timbre diversity even if it doesn't close the synthetic-real gap as well.

**After passing the gate, before full training:**
6. Generate full dataset (~3,100-4,700 stems)
7. Spot-check 20-30 random samples across different timbres and MIDI files

---

## Combined Training Strategy

### Bass 번외 (Experimental)

**Dataset composition:**
| Source | Count | Type | Purpose |
|--------|-------|------|---------|
| Slakh clean stems | 1,572 | Isolated FLAC | Core labelled data |
| IDMT real bass | 17 | Real recorded | Real-world anchor |
| FL Studio augmented | 45 | Scarbee MM Kontakt | Timbre diversity |
| Demucs-separated (new) | ~1,289 | Demucs output | Domain gap closure |
| DDSP-generated (new) | ~3,100-4,700 | Neural synthesis | Volume + realism |
| **Total** | **~6,000-7,600** | | **~4x current size** |

**Sampling strategy during training:**
- Weighted sampling to prevent DDSP data from dominating
- Per-epoch: ensure all clean + IDMT stems seen at least once
- Demucs + DDSP stems sampled proportionally

**Acoustic augmentation:** Applied on-the-fly to ALL sources (existing pipeline: reverb, noise, EQ, compression).

### Vocal 번외 (Experimental)

**Dataset composition:**
| Source | Count | Type |
|--------|-------|------|
| MIR-ST500 clean | 385 | Polyphonic mix (existing) |
| MIR-ST500 Demucs-separated (new) | 385 | Separated vocal |
| DALI | ~4,927 | Existing |
| MedleyDB | 61 | Existing |

**Note:** Vocal training already uses polyphonic mixes processed through Demucs at inference time. Adding explicit Demucs-separated stems to training makes the model see Demucs artefacts during training, not just at inference.

### Inference Pipeline (with TTA)

```
User uploads audio
  ↓
Demucs separation (existing, unchanged)
  ↓
For each stem (bass, vocals):
  TTA: pitch-shift to [-2, -1, 0, +1, +2] semitones
  Run model on all 5 versions
  Aggregate soft probabilities (uniform-weighted average)
  ↓
  Existing post-processing (NMS, thresholding, note extraction)
  ↓
MIDI output
```

---

## Dependencies and Risks

| Risk | Mitigation |
|------|------------|
| DDSP fine-tuning fails on 17 tracks (percussive attack mismatch from bowed-instrument pretraining) | Early go/no-go gate after 5-10 test samples. Fall back to FluidSynth + SoundFonts |
| Demucs-separated stems too noisy for bass | Adjust mix ratio (reduce from 25% to 10-15%) |
| TTA increases inference time too much | Reduce to 3 shifts or disable via config |
| DreamyWanderer Slakh repo taken down | Download and cache locally before starting |
| GPU farm storage exceeded during training | WebDataset streaming avoids full download |
| HF rate limit on upload | Existing pattern: 50 files/commit, resume log, stay under 128 commits/hr |

---

## Success Criteria

| Metric | Current | Target | Measured on |
|--------|---------|--------|-------------|
| Bass onset F1 | ≥0.62 (MT3 baseline) | +2-5% improvement | Slakh test split |
| Bass note F1 | Current best | Improvement over current | Slakh test split |
| Vocal RPA | Beat CREPE 81.61% | Further improvement | MIR-ST500 test split |
| Vocal note F1 | Current best | Improvement over current | MIR-ST500 test split |

### Evaluation Protocol (Ablation Matrix)

Each technique evaluated independently and in combination. All evaluations run on held-out test splits.

| Experiment | TTA | Demucs-trained | DDSP data | Measured on |
|------------|-----|----------------|-----------|-------------|
| Baseline (current model) | off | no | no | Bass test, Vocal test |
| TTA only | on | no | no | Bass test, Vocal test |
| Demucs-trained only | off | yes | no | Bass test, Vocal test |
| DDSP data only | off | no | yes | Bass test |
| Demucs + DDSP | off | yes | yes | Bass test |
| All three | on | yes | yes | Bass test, Vocal test |

For TTA experiments, also report results with TTA off on the retrained model to isolate the training vs inference contributions.
