# Drum Transcription V2.1 — Handoff (인수인계)

## What Was Built

### Architecture
**BEATs encoder → BiGRU → dual-head (frame + onset)**

| Component | Detail |
|---|---|
| Encoder | BEATs (90M params, AudioSet-finetuned, frozen by default) |
| Temporal | 2-layer BiGRU (768→384×2 = 768 output dim) |
| Frame head | Linear(768→384) → LayerNorm → GELU → Dropout → Linear(384→9) |
| Onset head | Linear(768→192) → LayerNorm → GELU → Dropout → Linear(192→9) |
| Input | 8s raw audio @ 16kHz = 128,000 samples |
| Output | 800 frames × 9 classes (100Hz frame rate) |
| Classes | kick, snare, closed_hh, open_hh, low_tom, mid_tom, high_tom, crash, ride |

### Files in `v2.1/`

| File | Size | Purpose |
|---|---|---|
| [drum_train_v2.1.py](file:///Volumes/T7/dataset/training%20scripts/v2.1/drum_train_v2.1.py) | 34KB | Training script (BEATs+BiGRU, focal loss, augmentation, early stopping) |
| [curate_drum_v2.1.py](file:///Volumes/T7/dataset/training%20scripts/v2.1/curate_drum_v2.1.py) | 17KB | Curation: reads pre-paired JSON, produces tar+npz, thermal cooldown |
| `BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt` | 346MB | Pretrained BEATs checkpoint |
| `BEATs.py` | 7KB | BEATs model definition (from Microsoft) |
| `backbone.py` | 30KB | BEATs backbone (from Microsoft) |
| `modules.py` | 7KB | BEATs modules (from Microsoft) |

**Total v2.1/ folder: ~350MB** (dominated by BEATs checkpoint)

### What Was Curated So Far

The curated output goes to `/Volumes/T7/dataset/drum/curated_v2.1/`:
- `drum_train.tar` — WebDataset tar (for fast GPU training)
- `npz/` — individual `.npz` files (for debugging/directory-mode training)
- `manifest.json` — class distribution and stats

**Source datasets**: E-GMD (45,537 files), IDMT-SMT-DRUMS (560 files), Slakh drum subset (1,710 files)

---

## How to Transfer and Train

### Directory Structure on School GPU

```
fyp/v2.1/
├── drum_train_v2.1.py
├── BEATs.py
├── backbone.py
├── modules.py
├── BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt
├── curated/                    ← copy from curated_v2.1/
│   ├── drum_train.tar
│   └── npz/
│       ├── 0000000.npz
│       └── ...
└── checkpoints_v2.1/           ← created automatically during training
```

### Training Command (WebDataset tar mode)

```bash
cd fyp/v2.1

# If you have a separate val tar:
python drum_train_v2.1.py \
  --train_tar curated/drum_train.tar \
  --val_tar curated/val.tar \
  --beats_ckpt BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \
  --batch_size 8 \
  --epochs 100 \
  --device cuda
```

### Training Command (NPZ directory mode — recommended for first run)

```bash
cd fyp/v2.1

python drum_train_v2.1.py \
  --train_tar curated/npz \
  --beats_ckpt BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \
  --batch_size 8 \
  --val_split 0.2 \
  --epochs 100 \
  --device cuda
```

> [!IMPORTANT]
> **NPZ directory mode is easier**: it auto-splits train/val (80/20) so you don't need a separate val tar. `--train_tar` accepts either a `.tar` file or a directory path — the script detects which based on the `.tar` extension.

### Resume Training

```bash
python drum_train_v2.1.py \
  --train_tar curated/npz \
  --beats_ckpt BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \
  --resume checkpoints_v2.1/ckpt_latest.pt \
  --batch_size 8 \
  --device cuda
```

### Key Hyperparameters

| Param | Default | Notes |
|---|---|---|
| `--batch_size` | 4 | Increase to 8-16 on RTX 4080 (16GB VRAM) |
| `--lr` | 5e-4 | Head learning rate |
| `--encoder_lr_mult` | 0.1 | BEATs LR = 5e-5 |
| `--freeze_layers` | -1 (all frozen) | Try 0 (all trainable) if underfitting |
| `--patience` | 15 | Early stopping epochs |
| `--grad_clip` | 1.0 | Gradient clipping |

### Dependencies (pip install on school GPU)

```bash
pip install torch torchaudio librosa numpy scipy pretty_midi tqdm scikit-learn soundfile webdataset
```

---

## Curation Status

> [!WARNING]
> **Curation is running at ~27 segments/min = ~18 files/min.**
> With 47,807 files, estimated completion: **~30-40 hours** (not 8-10h as hoped).
> The script has **resume support** — if it dies, just relaunch and it picks up from existing npz files.

### Monitor Progress
```bash
tail -f /tmp/curate_log.txt
ls /Volumes/T7/dataset/drum/curated_v2.1/npz/ | wc -l
```

### If You Need to Restart
```bash
cd "/Volumes/T7/dataset/training scripts/v2.1"
nohup python3 -u curate_drum_v2.1.py --cooldown-secs 30 --batch-size 200 > /tmp/curate_log.txt 2>&1 & disown
```

---

## Updated `inference.py`

The `DrumTranscriber` class in `inference.py` was updated to match v2.1:
- Replaced WavLM encoder with BEATs
- Added BiGRU temporal layer
- Updated from 3s → 8s chunks
- `load_drum_model()` auto-finds BEATs checkpoint alongside weights

---

## What You Transfer to School GPU

1. **Entire `v2.1/` folder** (~350MB without curated data)
2. **Curated data** (after curation finishes):
   - `drum_train.tar` OR `npz/` directory
   - Estimated curated size: **5-10 GB**
