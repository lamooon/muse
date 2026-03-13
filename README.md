# Automatic Chord Recognition — FYP MVP

A deep-learning system for automatic chord recognition from audio files.
Detects chords over time and outputs time-aligned chord labels.

## Architecture

```
Audio (.wav/.mp3/.flac)
  → Log-mel spectrogram (128 bins, 22050 Hz, 512-frame hop ≈ 43 fps)
    → CRNN: CNN (3 blocks) + BiLSTM (2 layers, 256 hidden)
      → Framewise softmax → 37 chord classes
        → Median filter smoothing
          → Time-aligned .lab output
```

**Chord vocabulary (37 classes):**
- `N` — no chord
- 12 major: `C:maj` … `B:maj`
- 12 minor: `C:min` … `B:min`
- 12 dominant 7th: `C:7` … `B:7`

Switch to `vocab.type: majmin` in config for the standard 25-class benchmark vocabulary.

## Setup

```bash
# Requires Python 3.10+
pip install -r requirements.txt
```

## Quick Start: Smoke Test (No Data Needed)

Verify the training pipeline works before touching real audio:

```bash
python train.py --synthetic
```

Expected output: loss decreasing over ~20 epochs on random data. If this works, the pipeline is wired correctly.

## Real Data Setup

### Option 1: McGill Billboard (Recommended Starting Point)

Free chord annotations for ~740 songs. You supply matching audio.

1. Download annotations:
   ```
   https://ddmal.music.mcgill.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/
   ```
2. Place audio files under `data/audio/`, annotations under `data/annotations/`.
3. Build manifest:
   ```bash
   python -m src.data.prepare \
       --audio_dir data/audio \
       --ann_dir data/annotations \
       --output data/manifest.csv
   ```

### Option 2: Isophonics

Free annotations for Beatles / Queen / Carole King. Pair with audio from your own CDs.

```
https://isophonics.net/content/reference-annotations
```

### Annotation file format (.lab)

```
0.000000    1.163265    C:maj
1.163265    2.790476    A:min
2.790476    4.417687    F:maj
4.417687    5.804308    G:7
```

Tab-separated: `start_sec`, `end_sec`, `chord_label`.

## Training

```bash
# Train CRNN on real data
python train.py --manifest data/manifest.csv

# Resume from checkpoint
python train.py --resume checkpoints/latest.pt

# Override config
python train.py --config config/default.yaml
```

Checkpoints saved to `checkpoints/best.pt` and `checkpoints/latest.pt`.

## Inference

```bash
# Single file → stdout
python inference.py audio/song.wav --checkpoint checkpoints/best.pt

# Single file → save .lab
python inference.py audio/song.wav --checkpoint checkpoints/best.pt \
    --output predictions/song.lab

# Directory of files
python inference.py audio/ --checkpoint checkpoints/best.pt \
    --output_dir predictions/

# With Viterbi smoothing instead of median filter
python inference.py audio/song.wav --checkpoint checkpoints/best.pt \
    --smooth viterbi
```

## Evaluation

```bash
# Evaluate CRNN predictions
python evaluate.py \
    --predictions predictions/ \
    --ground_truth data/annotations/

# Run and evaluate baseline
python baseline_compare.py \
    --manifest data/manifest.csv \
    --split test

python evaluate.py \
    --predictions predictions/baseline/ \
    --ground_truth data/annotations/
```

**Metrics:**
- **WCSR** (Weighted Chord Symbol Recall) — primary metric. State-of-the-art: 75–85%. Reasonable FYP target: 50–60%.
- **MajMin** — root + maj/min quality only.
- **Root** — root note accuracy only.

## Configuration

Edit `config/default.yaml` to tune:

| Parameter | Default | Notes |
|---|---|---|
| `vocab.type` | `majmin7` | `majmin` for 25-class benchmark |
| `audio.n_mels` | 128 | Increase to 256 for richer features |
| `model.lstm_hidden` | 256 | Reduce to 128 for faster training |
| `training.seq_len` | 128 | ~3 seconds per training chunk |
| `training.epochs` | 60 | Reduce to 20 for quick experiments |
| `training.batch_size` | 32 | Reduce if memory limited |

## Repository Structure

```
chords/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml
├── src/
│   ├── vocab.py              ← Chord vocabulary + string parser
│   ├── data/
│   │   ├── annotations.py    ← .lab / Billboard annotation parsers
│   │   ├── dataset.py        ← PyTorch Dataset + SyntheticDataset
│   │   └── prepare.py        ← Build manifest CSV from directories
│   ├── features/
│   │   └── extract.py        ← Log-mel + chroma feature extraction
│   ├── models/
│   │   ├── crnn.py           ← CRNN model (main)
│   │   └── baseline.py       ← Chroma template matching (comparison)
│   └── utils/
│       └── smooth.py         ← Median filter, Viterbi, interval merging
├── train.py                  ← Training script
├── inference.py              ← Inference on audio files
├── evaluate.py               ← WCSR evaluation via mir_eval
└── baseline_compare.py       ← Classical baseline runner
```

## Roadmap

| Stage | Status | Goal |
|---|---|---|
| 0 | TODO | Data: download Billboard/Isophonics, build manifest |
| 1 | Done | Non-DL baseline (chroma template matching) |
| 2 | Done | CRNN MVP — train and evaluate |
| 3 | TODO | Data augmentation: pitch shift, time stretch, noise |
| 4 | TODO | Larger vocab (add inversions, sus, dim) |
| 5 | TODO | Pre-training on MAPS synthetic piano data |
| 6 | TODO | Replace BiLSTM with Conformer block for FYP extension |

## Known Limitations

- Trained on whatever audio you provide — performance degrades on genres not in training data.
- No onset detection — chord boundaries come from fixed-rate frame predictions.
- Dominant 7th chords are harder to distinguish from major; expect lower accuracy on dom7.
- No real-time processing (batch inference only).
