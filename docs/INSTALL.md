# Installation Guide

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (includes Docker Compose)
- ~10 GB free disk space (for Docker images + ML model weights)

## Setup

```bash
git clone https://github.com/lamooon/muse.git
cd muse
docker compose up --build
```

That's it. The first build takes a while (~15-20 min) because it:
- Installs PyTorch, Demucs, and audio processing libraries
- Downloads ML model weights (~1.8 GB) from [HuggingFace](https://huggingface.co/lamooon/muse-weights)

Subsequent starts are fast since everything is cached.

## Usage

Once running, open **http://localhost:3000**.

Upload an audio file (MP3, WAV, FLAC, M4A, or OGG) and the app will separate it into stems and transcribe each one to sheet music.

## Stopping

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
