# CLAUDE.md

## Auto-push to GitHub

After completing a set of related code changes, always commit and push to GitHub automatically. Do not ask for permission — just do it. Use descriptive commit messages.

## Project conventions

- Primary model: MERT (`--model mert`), fallback: CRNN (`--model crnn`)
- Config lives in `config/default.yaml`
- Dataset prep: `scripts/prepare_dataset.py` with `--feature waveform` (MERT) or `--feature logmel` (CRNN)
- Training: `python train.py --model mert --preextracted <data_dir> --device cuda`
- HuggingFace repo: `lamooon/chords-isophonics` (private)
