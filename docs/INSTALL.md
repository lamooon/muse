# Installation Guide

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (includes Docker Compose)
- ~10 GB free disk space (for Docker images + ML model weights)

## 1. Clone the repository

```bash
git clone https://github.com/lamooon/muse.git
cd muse
```

## 2. Download ML model weights

The model weights are too large for GitHub and must be downloaded separately.
Place them in `backend/ml_models/weights/`:

```
backend/ml_models/weights/
├── bass_v2.pth              (~1.4 GB)
├── drums.safetensors        (~362 MB)
└── best_onset_f1_metadata.pth  (~4 KB)
```

> Ask the project maintainer for the download link if you don't have the weights.

## 3. Build and run

```bash
docker compose up --build
```

This will:
- Build the backend (Django + audio processing libraries)
- Build the frontend (Next.js)
- Start both services

The first build takes a while (~10-15 min) since it installs PyTorch, Demucs, and other ML dependencies. Subsequent starts are fast.

## 4. Open the app

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000

Upload an audio file (MP3, WAV, FLAC, M4A, or OGG) and the app will separate it into stems and transcribe each one to sheet music.

## Stopping the app

```bash
docker compose down
```

## Troubleshooting

### Port already in use

If port 3000 or 8000 is already taken, edit `docker-compose.yml` and change the left side of the port mapping:

```yaml
ports:
  - "3001:3000"  # access frontend on localhost:3001 instead
```

### Out of memory

Audio processing is memory-intensive. Make sure Docker Desktop has at least **4 GB RAM** allocated (Settings > Resources).

### Weights not found

If transcription fails with model loading errors, verify that the weights directory is populated:

```bash
ls -lh backend/ml_models/weights/
```

You should see `bass_v2.pth`, `drums.safetensors`, and `best_onset_f1_metadata.pth`.
