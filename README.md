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

## Quickstart Validation Checklist

Run these in order after cloning. Each step must succeed before the next.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate the full pipeline (no data needed, ~10 seconds)
python validate.py

# 3. Smoke-test training on synthetic random data (~2 min on CPU)
python train.py --synthetic

# 4. Prepare a manifest from your audio + annotation directories
python -m src.data.prepare \
    --audio_dir data/audio \
    --ann_dir data/annotations \
    --output data/manifest.csv

# 5. Train CRNN on real data
python train.py --manifest data/manifest.csv

# 6. Run inference on an audio file
python inference.py audio/song.wav --checkpoint checkpoints/best.pt \
    --output predictions/song.lab

# 7. Evaluate predictions against ground truth
python evaluate.py \
    --predictions predictions/ \
    --ground_truth data/annotations/
```

Steps 1–3 work with zero data. Step 4 onward requires audio files and annotation files on disk.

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
├── validate.py               ← Pipeline dry-run validation (run first!)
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

## Assumptions

**Audio input:**
- Mono or stereo `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aiff`
- Resampled internally to 22050 Hz mono
- No minimum/maximum duration requirement (long files are chunked automatically)

**Annotation input:**
- `.lab` files: tab or space separated `start_sec  end_sec  chord_label` per line
- Chord labels must use Harte notation with colon separator: `C:maj`, `A:min`, `G:7`, `N`
- Shorthands like `Cm`, `G7`, `Bb` (without colon) are accepted by the vocab parser but **ground truth files used for evaluation must use Harte notation** (e.g. `C:min` not `Cm`) because `mir_eval` requires it

**Chord vocabulary (v1):**
- `majmin7` (default): N + 12 major + 12 minor + 12 dominant 7th = **37 classes**
- `majmin` (benchmark): N + 12 major + 12 minor = **25 classes**
- Annotations with other qualities (dim, aug, sus, etc.) are folded into the nearest class or N — see `src/vocab.py` for the full mapping table

**Evaluation metrics:**
- **WCSR (thirds):** fraction of audio duration where the predicted chord root + third intervals match the reference. The primary metric in MIR chord evaluation. A score of 0.60 means 60% of the audio duration is labelled correctly at the thirds level.
- **MajMin:** like WCSR but only compares root + major/minor quality (ignores 7th). Useful if dom7 accuracy drags overall scores down.
- **Root:** only checks whether the root note is correct, ignoring quality. Useful for debugging — if root accuracy is high but WCSR is low, the model struggles with quality discrimination.
- All metrics are **duration-weighted** across files.

## Known Limitations

- Trained on whatever audio you provide — performance degrades on genres not in training data.
- No onset detection — chord boundaries come from fixed-rate frame predictions (~23ms resolution).
- Dominant 7th chords are acoustically similar to major; expect lower per-class accuracy on dom7.
- No real-time processing (batch inference only).
- Annotations with qualities outside the vocabulary (dim, aug, sus4, etc.) are collapsed, which discards information present in the ground truth.
- The frame-boundary conversion uses truncation (`int(time * fps)`), so chords shorter than one frame (~23ms) may be lost.
