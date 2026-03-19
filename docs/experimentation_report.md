# Muse Experimentation Report

Tracks experimental techniques explored outside the main version pipeline (번외).

---

## 번외 #1: Accuracy Improvement Techniques (2026-03-19)

**Status:** Design complete, pending implementation
**Spec:** [docs/superpowers/specs/2026-03-19-accuracy-improvement-techniques-design.md](superpowers/specs/2026-03-19-accuracy-improvement-techniques-design.md)
**Instruments:** Bass (primary), Vocal (secondary)

### Techniques

| # | Technique | Type | Status |
|---|-----------|------|--------|
| 1 | Test-time pitch-shifted aggregation | Inference-only | Not started |
| 2 | Train on Demucs-separated audio | Data pipeline | Not started |
| 3 | DDSP bass data augmentation | Data generation | Not started |

### Motivation

Three additive techniques layered on top of existing models (no architecture replacement):

1. **TTA (Test-Time Augmentation):** Run inference on 5 pitch-shifted versions of the audio, aggregate soft probabilities. Free accuracy boost with no retraining. Based on McLeod (ICASSP 2025).

2. **Demucs-separated training data:** Models currently train on clean isolated stems but receive Demucs-separated audio at inference (distribution mismatch). Running Demucs on Slakh full mixes and training on a 50/50 mix of clean + separated closes this gap.

3. **DDSP bass data augmentation:** Fine-tune Google's DDSP on 17 real IDMT bass recordings, then synthesize ~3,000-4,700 new bass stems from existing Slakh MIDI with realistic timbres. Expands labelled bass data ~4x.

### Key Decisions

- **Demucs fine-tuning rejected** — literature review showed marginal gains for note-level tasks; joint training (not cascade fine-tuning) is where improvements come from. See [docs/demucs_finetuning_analysis.md](demucs_finetuning_analysis.md).
- **MusicFM encoder** deferred to after all 3 techniques settle — replacement risk too high during experimentation.
- **DDSP over FluidSynth** — neural synthesis from real bass recordings produces more realistic audio than SoundFont rendering. FluidSynth is the fallback if DDSP quality fails the go/no-go gate.
- **Uniform TTA weights** over confidence-weighted — avoids amplifying false positives from shifted artefacts.
- **Logit-space aggregation** for vocal TTA — prevents softmax peak smoothing.

### Prerequisites (bugs found during design)

- MERT model ID mismatch: training uses 330M, inference loads 95M
- MERT sample rate mismatch: training feeds 16kHz, inference uses 24kHz
- Both must be reconciled before bass retraining

### Results

*Pending — will be filled in after experiments run.*

| Experiment | Bass Onset F1 | Bass Note F1 | Vocal RPA | Vocal Note F1 |
|------------|---------------|--------------|-----------|----------------|
| Baseline (current) | | | | |
| TTA only | | | | |
| Demucs-trained only | | | | |
| DDSP data only | | | | |
| Demucs + DDSP | | | | |
| All three combined | | | | |

---

## Future Experiments

### MusicFM Encoder Backbone (deferred)

Replace MERT/BEATs with MusicFM (Conformer, BEST-RQ pretraining). Won 2025 AMT Challenge as MIROS encoder. Deferred until 번외 #1 settles — architecture replacement carries higher risk than additive techniques.

### Other Techniques Considered (not pursued)

See [docs/novel_techniques_to_explore.md](novel_techniques_to_explore.md) for full list. Notable:
- **PF2N periodicity-frequency fusion** — plug-in module, +3.3% Onset F1 on Slakh
- **Pseudo-labelling** on unlabelled data — leverages limited labelled bass/vocal
- **Adversarial domain confusion** — bridges synth-to-real gap for bass
- **Separate onset/offset decoders** — different temporal features for each task
