# Data Onboarding Guide — Isophonics Beatles

## Recommended Dataset: Isophonics Beatles

| Factor | Isophonics Beatles | McGill Billboard | JAAH |
|---|---|---|---|
| Annotations free? | Yes | Yes | Yes |
| Audio easy to get? | Beatles albums are everywhere | Need ~740 specific songs | Jazz, harder to source |
| Annotation quality | Gold standard, hand-verified | Good but noisier | Good |
| Annotation format | `.lab` — exactly what this repo expects | Custom, needs conversion | JAMS format, needs conversion |
| Songs per album | 12–14 songs per album | 1 song per entry | Mixed |
| Community use | Most-cited chord eval dataset in MIR | Second most common | Niche |
| FYP defensibility | "We evaluate on the Isophonics Beatles dataset, the standard benchmark in automatic chord recognition" | Fine but less canonical | Weak |
| Audio pairing | 1 album = 1 folder, filenames match | 740 individual songs to find | Painful |

**The decisive advantage:** You need approximately 2 Beatles albums to have a working experiment. That's ~25 songs. The annotations are high-quality `.lab` files that work with zero conversion.

## Folder Structure

```
chords/
├── data/
│   ├── audio/
│   │   ├── The Beatles - A Hard Day's Night/
│   │   │   ├── 01 - A Hard Day's Night.wav
│   │   │   ├── 02 - I Should Have Known Better.wav
│   │   │   └── ...
│   │   └── The Beatles - Abbey Road/
│   │       ├── 01 - Come Together.wav
│   │       ├── 02 - Something.wav
│   │       └── ...
│   └── annotations/
│       ├── 03_-_A_Hard_Day's_Night/
│       │   ├── 01_-_A_Hard_Day's_Night.lab
│       │   ├── 02_-_I_Should_Have_Known_Better.lab
│       │   └── ...
│       └── 11_-_Abbey_Road/
│           ├── 01_-_Come_Together.lab
│           ├── 02_-_Something.lab
│           └── ...
└── ...
```

Audio and annotation files are matched by **normalized filename stem** (underscores ↔ spaces, case-insensitive). The subfolder names do not need to match.

## Manifest Format

```csv
audio_path,annotation_path,split
data/audio/01 - A Hard Day's Night.wav,data/annotations/03_-_A_Hard_Day's_Night/01_-_A_Hard_Day's_Night.lab,train
data/audio/02 - I Should Have Known Better.wav,data/annotations/03_-_A_Hard_Day's_Night/02_-_I_Should_Have_Known_Better.lab,train
data/audio/03 - Come Together.wav,data/annotations/11_-_Abbey_Road/01_-_Come_Together.lab,val
```

## Exact Commands

```bash
# 1. Download annotations (~2 min)
cd chords
bash scripts/download_isophonics.sh

# 2. Create your audio directory
mkdir -p data/audio

# 3. Copy your Beatles audio files into data/audio/
#    (any folder structure works — matching is recursive and fuzzy)
cp /path/to/your/beatles/*.wav data/audio/
# or
cp -r /path/to/your/beatles/albums/* data/audio/

# 4. Build the manifest
python -m src.data.prepare \
    --audio_dir data/audio \
    --ann_dir data/annotations \
    --output data/manifest.csv

# 5. Verify alignment BEFORE training
python scripts/check_alignment.py --manifest data/manifest.csv --verbose

# 6. Train
python train.py --manifest data/manifest.csv
```

## 5-Song Pilot Experiment Plan

Pick 5 Beatles songs you have audio for. Recommended for simple, clean chord progressions:

| Song | Album | Why |
|---|---|---|
| Let It Be | Let It Be | Simple major/minor chords, slow tempo |
| Come Together | Abbey Road | Clear chord structure, iconic |
| Yesterday | Help! | Almost entirely major/minor, acoustic |
| Hey Jude | Past Masters* | Long song, repetitive chords — good for training |
| Something | Abbey Road | Mix of major, minor, and dom7 |

*Hey Jude may not be in the Isophonics set (it's a single). Substitute with any album track.

```bash
# After placing just 5 audio files in data/audio/:

# Build manifest
python -m src.data.prepare \
    --audio_dir data/audio \
    --ann_dir data/annotations \
    --output data/manifest.csv

# Check alignment
python scripts/check_alignment.py --manifest data/manifest.csv --verbose

# Train (will finish in minutes on CPU with 5 songs)
python train.py --manifest data/manifest.csv

# Run inference on one of those same files
# (overfitting is expected — the point is to verify the pipeline)
python inference.py data/audio/some_song.wav \
    --checkpoint checkpoints/best.pt \
    --output predictions/some_song.lab

# Check the output
cat predictions/some_song.lab
```

With 5 songs (~5 minutes of audio, ~13,000 frames), the model will overfit. That's fine — the goal is to confirm:
1. Features extract correctly from real audio
2. Annotations align with audio
3. Loss decreases (not stuck at random chance)
4. Inference produces sensible chord labels

## Alignment Sanity-Check Procedure

```bash
# Step 1: Run the automated checker
python scripts/check_alignment.py --manifest data/manifest.csv --verbose
```

What to look for:
- **`[OK]`** — audio duration and annotation span match within 2 seconds. Good.
- **`[WARN]`** — 2–5 second difference. Usually fine (intros/outros).
- **`[FAIL]`** — >5 second difference. Wrong pairing. Remove from manifest.
- **`N > 50%`** — too much silence. Annotation may be sparse or files misaligned.
- **`classes=1`** — only one chord detected. Annotation is probably corrupt.

```bash
# Step 2: Spot-check one file manually
# Open the audio in any player, note when chord changes happen
# Compare with the .lab file timestamps
cat data/annotations/11_-_Abbey_Road/01_-_Come_Together.lab | head -10
```

If the first chord change in the .lab file happens at ~the same time you hear it in the audio, alignment is correct.

## Fallback Plan If Audio Is Hard to Obtain

### Option 1: yt-dlp (personal research/educational use only)

```bash
pip install yt-dlp
yt-dlp -x --audio-format wav -o "data/audio/%(title)s.%(ext)s" "YOUTUBE_URL"
```

Cite this as a limitation in your FYP report. The normalized matching will handle most title variations.

### Option 2: mirdata library

```bash
pip install mirdata
python -c "
import mirdata
ds = mirdata.list_datasets()
print([d for d in ds if 'chord' in d or 'guitar' in d or 'beatles' in d])
"
```

Can download annotations and handle file matching, though you still need your own audio.

### Option 3: Record yourself

Record yourself playing 5–10 songs on guitar/piano. Annotate manually using [Sonic Visualiser](https://www.sonicvisualiser.org/) with the Chordino plugin. Slow (~30 min per song) but completely self-contained with no licensing issues — very defensible in an FYP.

**Practical recommendation:** Option 1 for 5 pilot songs to validate the pipeline, then scale up with properly sourced audio for the final experiments.

## Isophonics Annotation Details

- **179 songs** across 13 album folders (White Album counts as two)
- **Download URL:** `http://isophonics.net/files/annotations/The%20Beatles%20Annotations.tar.gz`
- **Format:** space-separated `.lab` files: `start_sec end_sec chord_label`
- **Chord syntax:** Harte notation — `E` = E major, `E:min`, `A:7`, `E:7/3` (with bass), `N` = no chord
- **Filename convention:** `01_-_Song_Title.lab` (underscores for spaces)
- **Quirks:** White Album CD2 tracks prefixed with `CD2_-_`, `Help!` folder has literal `!`, apostrophes are literal in filenames
