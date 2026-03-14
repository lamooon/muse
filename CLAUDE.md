# CLAUDE.md

## Auto-push to GitHub

After completing a set of related code changes, always commit and push to GitHub automatically. Do not ask for permission — just do it. Use descriptive commit messages.

## Training report

`training_report.md` is the living document for tracking experiments, results, and decisions. After any training run, evaluation, or significant experiment:
1. Update `training_report.md` with the results, hyperparameters, and observations
2. Use it as version control for experiment history — append new entries, don't overwrite old ones
3. Commit and push it alongside any code changes

## Project conventions

- Primary model: MERT (`--model mert`), fallback: CRNN (`--model crnn`)
- Config lives in `config/default.yaml`
- Dataset prep: `scripts/prepare_dataset.py` with `--feature waveform` (MERT) or `--feature logmel` (CRNN)
- Training: `python train.py --model mert --preextracted <data_dir> --device cuda`
- HuggingFace repos:
  - `lamooon/chords-isophonics` — MERT waveforms + Isophonics annotations + chord LMs (private)
  - `lamooon/chords-isophonics-crnn` — CRNN log-mel features (private)
  - `lamooon/chords-synth-annotations` — synthetic .lab annotations from MIDI pipeline (private)
- Evaluation metrics: WCSR (thirds), MajMin, Root accuracy — all duration-weighted via mir_eval
- Chord LM: `data/chord_lm_isophonics.json` (from Beatles) and `data/chord_lm_synth.json` (from MIDI packs)

## GPU farm

- University HPC, user: `u3571824`
- Conda environment: `conda activate bass`
- Run training: `sbatch run.sh` (or `bash run.sh` if already on gpu-interactive node)
- Repo cloned on cluster, pull latest with `git pull` before runs
