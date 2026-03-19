# Accuracy Improvement Techniques: Design Specification

**Date:** 2026-03-19
**Scope:** Three additive techniques to improve vocal and bass transcription accuracy
**Instruments:** Bass (primary), Vocal (secondary). Drums excluded (already beating benchmark).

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
Retrain bass                → clean + Demucs-separated + DDSP-generated
Retrain vocal               → clean + Demucs-separated MIR-ST500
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

#### Aggregation Strategy

Aggregate at the **soft probability level** (before thresholding), not on hard binary decisions. This preserves onset peak shapes for downstream NMS peak-picking.

```
For each shift s in tta_shifts:
    1. Pitch-shift audio by s semitones
    2. Run model forward → onset_probs (T, N_PITCHES), frame_probs (T, N_PITCHES)
    3. Roll probability columns by -s to align back to original pitch
    4. Compute confidence weight = mean(max(onset_probs, axis=1))
    5. Accumulate: weighted_onset += weight * onset_probs
                   weighted_frame += weight * frame_probs

Final probs = weighted_sum / sum(weights)
→ Continue with existing post-processing (NMS, thresholding, note extraction)
```

#### Edge Handling

- Bass: 40 pitch bins (MIDI 28-67). Shifting +2 means top 2 bins have no data from that version. Mask those bins (set weight to 0) during aggregation for that version.
- Vocal: 48 pitch bins (MIDI 36-83). Same masking logic.
- Drums: Not applicable (no pitch dimension). TTA skipped for drums.

#### Inference Time Impact

- 5x model forward passes per audio chunk
- Pitch shifting is fast (~10ms per shift on GPU)
- Total: ~5x wall-clock time for bass/vocal transcription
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

Run locally (not on GPU farm). One-time offline step.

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

In the dataset `__getitem__`:
```python
if self.use_demucs and random.random() < self.demucs_mix_ratio:
    audio_path = self.get_demucs_path(track_id)  # slakh_bass_demucs/...
else:
    audio_path = self.get_clean_path(track_id)    # slakh_bass/...
# MIDI labels are identical either way
```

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
- Pretrained checkpoints available (Magenta ships violin/flute/trumpet) — fine-tuning on 17 bass tracks is sufficient with transfer learning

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
    Extract f0 (from audio via CREPE, or from XML annotations)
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
      Extract f0 contour from MIDI (exact pitch, no estimation needed)
      Extract loudness envelope from MIDI velocity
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
# Per-sample random selection:
# 40% clean isolated stem (existing)
# 30% Demucs-separated stem (Technique 2)
# 30% DDSP-generated stem (Technique 3)
```

Ratios configurable. MIDI labels are exact for all three sources.

### Estimated Data Size

- 3,100-4,700 FLAC files × ~8MB avg = ~25-38GB
- HF upload: ~100-150 batch commits (well under 128/hr with pacing)
- GPU farm: streamed via WebDataset, not fully downloaded

### Validation

Before using DDSP-generated data for training:
1. **Listening test**: Manually verify 10-20 generated samples sound realistic
2. **Spectral comparison**: Compare mel spectrograms of DDSP output vs IDMT originals
3. **Transcription sanity check**: Run existing bass model on generated audio — if it can't transcribe its own training data source, the generation quality is too low

---

## Combined Training Strategy

### Bass V5 Training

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

### Vocal V9 Training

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
  Aggregate soft probabilities (confidence-weighted)
  ↓
  Existing post-processing (NMS, thresholding, note extraction)
  ↓
MIDI output
```

---

## Dependencies and Risks

| Risk | Mitigation |
|------|------------|
| DDSP fine-tuning fails on 17 tracks | Fall back to FluidSynth + SoundFonts for bulk generation |
| Demucs-separated stems too noisy for bass | Adjust mix ratio (reduce from 50% to 20-30%) |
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

Each technique should be evaluated independently (ablation) and in combination.
