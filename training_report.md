# Training Report

Experiment log for the chord recognition FYP. Each entry records hyperparameters, results, and observations. Append new entries — don't overwrite old ones.

---

## Project Setup (2026-03-14)

### Dataset
- **Source:** Isophonics Beatles annotations (180 songs, 13 albums)
- **Audio:** Downloaded via yt-dlp, 180/180 tracks
- **Splits:** 135 train / 27 val / 18 test (random, seed=42)
- **MERT features:** raw 24kHz waveforms, labels at 75fps (MERT stride=320)
- **CRNN features:** log-mel spectrograms (128 bins), labels at ~43fps
- **Hosted on HuggingFace:**
  - `lamooon/chords-isophonics` — MERT waveforms + annotations + chord LMs
  - `lamooon/chords-isophonics-crnn` — CRNN log-mel features

### Augmentation Data
- **MIDI → .lab pipeline:** 10,742 synthetic chord annotations generated
  - PML MIDI Progression Pack: 159 chord files
  - Chord MIDI pt2: 10,560 files (Major/Minor keys, multiple styles)
  - Ghost Syndicate SHAPES: 23 files
- **Chord LM (bigram transitions):**
  - `chord_lm_isophonics.json`: from 180 Beatles .lab files, 14,441 transitions
  - `chord_lm_synth.json`: from 2,294 synth .lab files, 9,663 transitions
- **Note:** Synth annotations are labels only — audio rendering in FL Studio (Keyscape/Kontakt) pending

### Models
| Model | Architecture | Input | Params (trainable) | Notes |
|-------|-------------|-------|-------------------|-------|
| MERT  | m-a-p/MERT-v1-95M + linear head | 24kHz waveform | ~30M (last 4 layers + head) | Fine-tune last 4 of 12 transformer layers |
| CRNN  | CNN (5 conv) + BiLSTM + linear | 128-bin log-mel | ~2M | Baseline for comparison |

### Vocabulary
- **majmin7:** 37 classes (N + 12 major + 12 minor + 12 dominant 7th)
- **Evaluation metrics:** WCSR (thirds), MajMin, Root accuracy — duration-weighted via mir_eval

---

## Experiments

### Experiment 1: [PENDING]
- **Model:** MERT
- **Config:** default.yaml (lr=1e-4, batch_size=4, chunk_seconds=10)
- **Epochs:**
- **WCSR:**
- **MajMin:**
- **Root:**
- **Notes:**

### Experiment 2: [PENDING]
- **Model:** CRNN (baseline)
- **Config:** default.yaml (lr=3e-4, batch_size=32, seq_len=128)
- **Epochs:**
- **WCSR:**
- **MajMin:**
- **Root:**
- **Notes:**
