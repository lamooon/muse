# Muse

**Muse** is an automatic music transcription system built as a Final Year Project. Upload a song, and Muse separates it into individual stems, transcribes each instrument using specialized ML models, and outputs standard music notation.

## How It Works

```
Audio (MP3/WAV/FLAC)
  → Demucs v4 source separation (vocals, bass, drums, other)
    → Per-instrument transcription:
        Vocals:  MERT-95M → U-Net → Conformer
        Bass:    MERT-95M → Transformer + HCQT
        Drums:   BEATs → BiGRU (kick, snare, hi-hat, tom, cymbal)
    → Post-processing (peak picking, quantization, beat alignment)
      → MIDI → MusicXML → PDF sheet music
```

## Supported Instruments

| Instrument | Encoder | Output |
|-----------|---------|--------|
| Vocals | MERT-95M | Pitch + onset/offset (MIDI 36-84) |
| Bass | MERT-95M + HCQT | Pitch + onset/offset (MIDI 28-67) |
| Drums | BEATs | 5-class onset detection |

## Quick Start

Requires [Docker](https://www.docker.com/products/docker-desktop/) installed and running.

```bash
git clone https://github.com/leehamin/muse.git
cd muse
./start.sh
```

This builds two containers (backend on port 8000, frontend on port 3000) and opens the app in your browser. Model weights are automatically downloaded from HuggingFace during the build.

To stop:
```bash
docker compose down
```

## Usage

1. Open http://localhost:3000
2. Upload an audio file (MP3, WAV, or FLAC — up to 500MB, under 30 minutes)
3. Wait for processing (source separation → transcription → post-processing)
4. View the transcribed score, listen to individual stems, and download results as MIDI, MusicXML, or PDF

## Project Structure

```
muse/
├── backend/              # Django REST API + ML inference
│   ├── api/              # REST endpoints
│   ├── ml_models/
│   │   ├── prod/         # Production inference (models, post-processing)
│   │   └── dev/          # Training & experiments (per-instrument)
│   └── requirements.txt
├── frontend/             # Next.js 15 + React 19
│   └── src/
│       ├── app/          # Pages (upload, analysis dashboard)
│       └── components/   # AudioUpload, ScoreViewer, StemSelector
├── docker-compose.yml
└── start.sh              # One-command startup
```

## Tech Stack

- **ML**: PyTorch, MERT, BEATs, Demucs v4, librosa
- **Backend**: Django REST Framework, music21, pretty_midi, LilyPond
- **Frontend**: Next.js 15, Tone.js, OpenSheetMusicDisplay, Tailwind CSS
- **Deployment**: Docker (2 containers, SQLite)
