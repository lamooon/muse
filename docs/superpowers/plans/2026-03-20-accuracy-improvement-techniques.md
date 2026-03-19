# 번외 #1: Accuracy Improvement Techniques — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement three additive accuracy improvements for bass and vocal transcription: test-time augmentation, Demucs-separated training data, and DDSP-generated bass data.

**Architecture:** Three independent techniques that layer on the existing pipeline. TTA modifies inference only. Demucs separation and DDSP generation create new training data uploaded to HuggingFace, consumed via modified dataloaders.

**Tech Stack:** PyTorch, torchaudio, librosa, demucs, ddsp (Google Magenta), huggingface_hub, CREPE

**Spec:** `docs/superpowers/specs/2026-03-19-accuracy-improvement-techniques-design.md`

---

## File Structure

### Technique 1 (TTA) — inference modification
- Modify: `backend/ml_models/prod/inference.py` — add TTA wrapper, modify `transcribe_bass()` and `transcribe_vocals()`

### Technique 2 (Demucs separation) — data pipeline + training
- Create: `backend/ml_models/dev/bass/scripts/` directory (does not exist yet — `mkdir -p` before creating files)
- Create: `backend/ml_models/dev/bass/scripts/demucs_separate_slakh.py` — stream Slakh mixes, run Demucs, upload to HF
- Create: `backend/ml_models/dev/vocal/scripts/demucs_separate_mir_st500.py` — run Demucs on MIR-ST500 mixes, upload
- Modify: `backend/ml_models/dev/bass/training_scripts/bass_train_v4_hf.py` — add Demucs stem toggle to dataloader
- Modify: `backend/ml_models/dev/vocal/src/dataset.py` — add Demucs stem toggle

### Technique 3 (DDSP) — data generation
- Create: `backend/ml_models/dev/bass/scripts/ddsp_prepare_data.py` — extract f0/loudness from IDMT tracks for DDSP training
- Create: `backend/ml_models/dev/bass/scripts/ddsp_finetune.py` — fine-tune DDSP on IDMT bass
- Create: `backend/ml_models/dev/bass/scripts/ddsp_generate.py` — generate bass audio from Slakh MIDI + DDSP timbres
- Create: `backend/ml_models/dev/bass/scripts/ddsp_upload_hf.py` — batch upload generated stems to HF
- Create: `backend/ml_models/dev/bass/scripts/ddsp_validate.py` — go/no-go gate quality check

---

## Task 1: TTA — Add pitch-shifted aggregation to bass inference

**Files:**
- Modify: `backend/ml_models/prod/inference.py:29-44` (TranscriptionConfig)
- Modify: `backend/ml_models/prod/inference.py:1369-1505` (transcribe_bass)

- [ ] **Step 1: Add TTA config to TranscriptionConfig**

In `backend/ml_models/prod/inference.py`, add to `TranscriptionConfig` (after line 44):

```python
    # TTA config
    tta_shifts: Tuple[int, ...] = (-2, -1, 0, 1, 2)  # semitone shifts; (0,) to disable
```

Also add `import torchaudio.functional as AF` at the top of inference.py (module-level import, not inside the helper function).

- [ ] **Step 2: Add `_pitch_shift_audio` helper**

Add after the `TranscriptionConfig` class (around line 72), before the NoteEvent dataclass:

```python
def _pitch_shift_audio(waveform: np.ndarray, sr: int, n_steps: int) -> np.ndarray:
    """Pitch-shift audio by n_steps semitones using torchaudio."""
    if n_steps == 0:
        return waveform
    wav_t = torch.from_numpy(waveform).unsqueeze(0).float()
    shifted = AF.pitch_shift(wav_t, sr, n_steps)
    return shifted.squeeze(0).numpy()
```

- [ ] **Step 3: Add bass TTA aggregation function**

Add after the helper:

```python
def _aggregate_bass_tta(
    audio_path: str,
    model: nn.Module,
    config: TranscriptionConfig,
    device: torch.device,
    tta_shifts: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Run bass inference on pitch-shifted versions, aggregate soft probabilities.
    Returns (onset_probs, frame_probs, duration_s) with shape (T, N_PITCHES).
    """
    n_pitches = config.bass_n_pitches  # 40

    # Load source audio once at original sample rate (use 24kHz as reference)
    waveform_src, _ = librosa.load(audio_path, sr=config.mert_sample_rate)
    duration_s = len(waveform_src) / config.mert_sample_rate

    # Calculate chunk sizes
    chunk_frames = config.bass_sequence_length
    chunk_duration_s = chunk_frames / config.bass_target_fps
    chunk_samples_24k = int(chunk_duration_s * config.mert_sample_rate)
    chunk_samples_22k = int(chunk_duration_s * config.hcqt_sample_rate)
    hop_samples_24k = chunk_samples_24k // 2

    # Determine total frames from unshifted pass
    n_chunks = max(1, int(np.ceil(len(waveform_src) / hop_samples_24k)))

    onset_sum = None
    frame_sum = None
    count_map = None

    for shift in tta_shifts:
        # Pitch-shift source audio, then resample to both rates
        shifted_src = _pitch_shift_audio(waveform_src, config.mert_sample_rate, shift)
        waveform_24k = shifted_src  # already at 24kHz
        waveform_22k = librosa.resample(shifted_src, orig_sr=config.mert_sample_rate,
                                         target_sr=config.hcqt_sample_rate)

        # Chunked inference (same as existing transcribe_bass logic)
        all_onset = []
        all_frame = []
        hop_24k = chunk_samples_24k // 2
        hop_22k = chunk_samples_22k // 2

        for i in range(n_chunks):
            s24 = i * hop_24k
            e24 = min(s24 + chunk_samples_24k, len(waveform_24k))
            s22 = i * hop_22k
            e22 = min(s22 + chunk_samples_22k, len(waveform_22k))

            c24 = waveform_24k[s24:e24]
            c22 = waveform_22k[s22:e22]
            if len(c24) < chunk_samples_24k:
                c24 = np.pad(c24, (0, chunk_samples_24k - len(c24)))
            if len(c22) < chunk_samples_22k:
                c22 = np.pad(c22, (0, chunk_samples_22k - len(c22)))

            hcqt = compute_hcqt(c22, sr=config.hcqt_sample_rate,
                                hop_length=config.bass_hop_length,
                                harmonics=config.bass_harmonics,
                                n_bins=config.bass_n_bins, fmin=config.bass_fmin)
            hcqt_t = torch.FloatTensor(hcqt).permute(0, 2, 1).unsqueeze(0).to(device)
            wav_t = torch.FloatTensor(c24).unsqueeze(0).to(device)

            with torch.no_grad():
                ol, fl = model(wav_t, hcqt_t)
                all_onset.append(torch.sigmoid(ol).cpu().numpy()[0])
                all_frame.append(torch.sigmoid(fl).cpu().numpy()[0])

        onset_merged = merge_overlapping_predictions(all_onset, overlap_frames=50)
        frame_merged = merge_overlapping_predictions(all_frame, overlap_frames=50)

        # Roll columns by -shift to align back to original pitch
        if shift != 0:
            onset_merged = np.roll(onset_merged, -shift, axis=1)
            frame_merged = np.roll(frame_merged, -shift, axis=1)

        # Build valid mask: mask edge bins that wrapped around
        valid = np.ones(n_pitches, dtype=np.float32)
        if shift > 0:
            valid[-shift:] = 0.0  # top bins invalid after positive shift
        elif shift < 0:
            valid[:-shift] = 0.0  # bottom bins invalid after negative shift (note: -shift is positive)

        # Zero out invalid bins
        onset_merged *= valid[np.newaxis, :]
        frame_merged *= valid[np.newaxis, :]

        # Accumulate
        T = onset_merged.shape[0]
        if onset_sum is None:
            onset_sum = np.zeros((T, n_pitches), dtype=np.float32)
            frame_sum = np.zeros((T, n_pitches), dtype=np.float32)
            count_map = np.zeros((T, n_pitches), dtype=np.float32)

        # Handle potential length mismatch between shifts
        min_t = min(T, onset_sum.shape[0])
        onset_sum[:min_t] += onset_merged[:min_t]
        frame_sum[:min_t] += frame_merged[:min_t]
        count_map[:min_t] += np.tile(valid, (min_t, 1))

    # Average
    count_map = np.maximum(count_map, 1.0)
    return onset_sum / count_map, frame_sum / count_map, duration_s
```

- [ ] **Step 4: Integrate TTA into `transcribe_bass()`**

In `transcribe_bass()` (line 1369), add TTA conditional after model loading. Replace lines 1378-1447 (audio loading through chunk merging) with:

```python
        # TTA or standard inference
        if self.config.tta_shifts != (0,):
            print(f"  TTA enabled: {len(self.config.tta_shifts)} shifts {self.config.tta_shifts}")
            onset_probs_merged, frame_probs_merged, duration_s = _aggregate_bass_tta(
                audio_path, model, self.config, self.device, self.config.tta_shifts
            )
            n_chunks = -1  # not tracked in TTA mode
        else:
            # --- existing inference code (unchanged) ---
```

Wrap the existing lines 1378-1447 inside the `else` block (indent by 4 spaces). Keep all code from line 1449 onward unchanged.

- [ ] **Step 5: Test bass TTA manually**

```bash
cd /Users/leehamin/github.com/muse/backend
python -c "
from ml_models.prod.inference import TranscriptionEngine, TranscriptionConfig
# Test with TTA disabled (should match existing behavior)
config = TranscriptionConfig(tta_shifts=(0,))
print('TTA disabled config:', config.tta_shifts)
config_tta = TranscriptionConfig(tta_shifts=(-2, -1, 0, 1, 2))
print('TTA enabled config:', config_tta.tta_shifts)
# Note: TranscriptionEngine requires weights_dir -- this just validates config parsing
print('Config objects created successfully')
"
"
```

Expected: prints config without errors. Full inference test requires audio + weights.

- [ ] **Step 6: Commit**

```bash
git add backend/ml_models/prod/inference.py
git commit -m "feat(inference): add TTA pitch-shifted aggregation for bass"
```

---

## Task 2: TTA — Add pitch-shifted aggregation to vocal inference

**Files:**
- Modify: `backend/ml_models/prod/inference.py:1507-1582` (transcribe_vocals)

- [ ] **Step 1: Add vocal TTA aggregation function**

Add after `_aggregate_bass_tta()`:

```python
def _aggregate_vocal_tta(
    audio_path: str,
    model: nn.Module,
    config: TranscriptionConfig,
    device: torch.device,
    tta_shifts: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Run vocal inference on pitch-shifted versions, aggregate in logit space.
    Returns (pitch_probs, voiced_probs, duration_s).
    """
    n_pitches = config.vocal_num_pitches  # 48
    waveform_src, _ = librosa.load(audio_path, sr=config.sample_rate)
    duration_s = len(waveform_src) / config.sample_rate

    chunk_samples = int(config.vocal_chunk_duration * config.sample_rate)
    hop_samples = chunk_samples // 2
    n_chunks = max(1, int(np.ceil(len(waveform_src) / hop_samples)))

    logit_sum = None
    voiced_sum = None
    count_map = None

    for shift in tta_shifts:
        shifted = _pitch_shift_audio(waveform_src, config.sample_rate, shift)

        all_logits = []
        all_voiced = []

        for i in range(n_chunks):
            start = i * hop_samples
            end = min(start + chunk_samples, len(shifted))
            chunk = shifted[start:end]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            mel = compute_mel_spectrogram(
                chunk, sr=config.sample_rate,
                hop_length=config.vocal_hop_length,
                n_mels=config.vocal_n_mels,
                fmin=config.vocal_f_min, fmax=config.vocal_f_max
            )
            mel_t = torch.FloatTensor(mel).unsqueeze(0).to(device)

            with torch.no_grad():
                pitch_logits, voiced_logits = model(mel_t)
                # Keep logits (NOT softmax) for aggregation
                all_logits.append(pitch_logits.cpu().numpy()[0])
                all_voiced.append(torch.sigmoid(voiced_logits).squeeze(-1).cpu().numpy()[0])

        logits_merged = merge_overlapping_predictions(all_logits, overlap_frames=20)
        voiced_merged = merge_overlapping_predictions(all_voiced, overlap_frames=20)

        # Roll logit columns by -shift
        if shift != 0:
            logits_merged = np.roll(logits_merged, -shift, axis=1)

        # Valid mask
        valid = np.ones(n_pitches, dtype=np.float32)
        if shift > 0:
            valid[-shift:] = 0.0
        elif shift < 0:
            valid[:-shift] = 0.0

        # Zero invalid logit bins (set to large negative so they don't affect softmax)
        invalid_mask = valid == 0.0
        logits_merged[:, invalid_mask] = -1e9

        T = logits_merged.shape[0]
        if logit_sum is None:
            logit_sum = np.zeros((T, n_pitches), dtype=np.float32)
            voiced_sum = np.zeros(T, dtype=np.float32)
            count_map = np.zeros((T, n_pitches), dtype=np.float32)

        min_t = min(T, logit_sum.shape[0])
        logit_sum[:min_t] += logits_merged[:min_t]
        voiced_sum[:min_t] += voiced_merged[:min_t]
        count_map[:min_t] += np.tile(valid, (min_t, 1))

    n_shifts = len(tta_shifts)
    # Average logits, then softmax
    count_safe = np.maximum(count_map, 1.0)
    avg_logits = logit_sum / count_safe
    # Softmax across pitch dimension
    exp_logits = np.exp(avg_logits - avg_logits.max(axis=1, keepdims=True))
    pitch_probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    voiced_probs = voiced_sum / n_shifts

    return pitch_probs, voiced_probs, duration_s
```

- [ ] **Step 2: Integrate TTA into `transcribe_vocals()`**

In `transcribe_vocals()` (line 1507), add TTA conditional after model loading. Replace lines 1512-1558 with:

```python
        if self.config.tta_shifts != (0,):
            print(f"  TTA enabled: {len(self.config.tta_shifts)} shifts {self.config.tta_shifts}")
            pitch_probs_merged, voiced_probs_merged, duration_s = _aggregate_vocal_tta(
                audio_path, model, self.config, self.device, self.config.tta_shifts
            )
            n_chunks = -1
        else:
            # --- existing inference code (lines 1512-1558 unchanged) ---
```

Keep line 1560 onward (vocal_predictions_to_notes) unchanged.

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/prod/inference.py
git commit -m "feat(inference): add TTA pitch-shifted aggregation for vocals"
```

---

## Task 3: Demucs separation — Bass stem extraction script

**Files:**
- Create: `backend/ml_models/dev/bass/scripts/demucs_separate_slakh.py`

- [ ] **Step 1: Create the Demucs separation script**

```python
#!/usr/bin/env python3
"""
demucs_separate_slakh.py — Run Demucs on Slakh full mixes, extract bass stems, upload to HF.

Source: DreamyWanderer/Slakh2100-FLAC-Redux-Reduced (1,289 tracks with mix.flac)
Output: bass_dataset_v4/slakh_bass_demucs/{split}/Track{N}/bass.flac

Usage:
    python demucs_separate_slakh.py                    # full run
    python demucs_separate_slakh.py --dry_run          # list tracks without processing
    python demucs_separate_slakh.py --limit 10         # process first 10 only
"""

import os
import json
import argparse
import logging
import tempfile
import soundfile as sf
import numpy as np
import torch
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download, list_repo_tree

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# Config
SLAKH_REPO = "DreamyWanderer/Slakh2100-FLAC-Redux-Reduced"
# NOTE: Manifest may be at dev/bass/ or dev/archive/bass/ — check both locations
BASS_MANIFEST = os.path.join(os.path.dirname(__file__), "..", "slakh_bass_manifest_local.json")
if not os.path.exists(BASS_MANIFEST):
    BASS_MANIFEST = os.path.join(os.path.dirname(__file__), "..", "..", "archive", "bass", "slakh_bass_manifest_local.json")
TARGET_REPO = "lamooon/u3571824-fyp-backup"
TARGET_PREFIX = "bass_dataset_v4/slakh_bass_demucs"
COMMIT_BATCH = 50
LOG_FILE = os.path.join(os.path.dirname(__file__), "slakh_demucs_uploaded.log")


def load_uploaded() -> set:
    if not os.path.exists(LOG_FILE):
        return set()
    with open(LOG_FILE) as f:
        return {l.strip() for l in f if l.strip()}


def load_bass_manifest() -> dict:
    """Load existing bass manifest → {track_id: {split, hf_midi, ...}}."""
    with open(BASS_MANIFEST) as f:
        manifest = json.load(f)
    return {entry["track"]: entry for entry in manifest}


def load_demucs_model():
    """Load htdemucs model once."""
    from demucs.pretrained import get_model
    model = get_model("htdemucs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, device


def run_demucs_on_mix(mix_path: str, output_dir: str, model, device) -> str:
    """Run htdemucs on a mix file, return path to separated bass stem."""
    from demucs.apply import apply_model

    wav, sr = sf.read(mix_path)
    if wav.ndim == 1:
        wav = wav[:, np.newaxis]
    wav_t = torch.from_numpy(wav.T).float()

    with torch.no_grad():
        stems = apply_model(model, wav_t[None].to(device), device=device,
                           overlap=0.25, shifts=1, split=True)[0]

    # Find bass stem index
    bass_idx = list(model.sources).index("bass")
    bass_audio = stems[bass_idx].cpu().numpy().T

    bass_path = os.path.join(output_dir, "bass.flac")
    sf.write(bass_path, bass_audio, sr)
    return bass_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    api = HfApi()
    uploaded = load_uploaded()
    manifest = load_bass_manifest()

    # List available Slakh mixes
    log.info(f"Listing tracks in {SLAKH_REPO}...")
    # DreamyWanderer dataset has structure: {split}/Track{N}/mix.flac
    all_files = list(api.list_repo_tree(SLAKH_REPO, repo_type="dataset", recursive=True))
    mix_files = [f.rfilename for f in all_files if f.rfilename.endswith("mix.flac")]
    log.info(f"Found {len(mix_files)} mix files")

    # Match with bass manifest
    tracks_to_process = []
    for mix_path in mix_files:
        # Extract track ID: e.g., "train/Track00466/mix.flac" -> "Track00466"
        parts = mix_path.split("/")
        if len(parts) >= 2:
            track_id = parts[-2]  # Track{N}
            split = parts[0] if parts[0] in ("train", "validation", "test") else None
            if track_id in manifest and split:
                hf_target = f"{TARGET_PREFIX}/{split}/{track_id}/bass.flac"
                if hf_target not in uploaded:
                    tracks_to_process.append({
                        "track_id": track_id,
                        "split": split,
                        "mix_hf_path": mix_path,
                        "target_hf_path": hf_target,
                    })

    log.info(f"Tracks to process: {len(tracks_to_process)} (already done: {len(uploaded)})")

    if args.dry_run:
        for t in tracks_to_process[:20]:
            log.info(f"  Would process: {t['track_id']} ({t['split']})")
        return

    if args.limit > 0:
        tracks_to_process = tracks_to_process[:args.limit]

    # Load Demucs model once
    demucs_model, demucs_device = load_demucs_model()

    # Process in batches — use a persistent temp dir so files survive until upload
    pending_ops = []
    log_fh = open(LOG_FILE, "a")
    batch_tmpdir = tempfile.mkdtemp(prefix="demucs_batch_")

    for idx, track in enumerate(tracks_to_process):
        log.info(f"[{idx+1}/{len(tracks_to_process)}] {track['track_id']} ({track['split']})")

        # Download mix from HF (uses HF cache, no temp needed)
        mix_local = hf_hub_download(
            SLAKH_REPO, track["mix_hf_path"],
            repo_type="dataset"
        )

        # Run Demucs
        track_outdir = os.path.join(batch_tmpdir, track["track_id"])
        os.makedirs(track_outdir, exist_ok=True)
        bass_local = run_demucs_on_mix(mix_local, track_outdir, demucs_model, demucs_device)

        # Queue for batch upload
        pending_ops.append(
            CommitOperationAdd(
                path_in_repo=track["target_hf_path"],
                path_or_fileobj=bass_local,
            )
        )

        # Batch commit — files persist in batch_tmpdir until uploaded
        if len(pending_ops) >= COMMIT_BATCH:
                log.info(f"  Uploading batch of {len(pending_ops)} files...")
                api.create_commit(
                    repo_id=TARGET_REPO, repo_type="dataset",
                    operations=pending_ops,
                    commit_message=f"Add {len(pending_ops)} Demucs-separated bass stems"
                )
                for op in pending_ops:
                    log_fh.write(op.path_in_repo + "\n")
                log_fh.flush()
                pending_ops = []

    # Final batch
    if pending_ops:
        log.info(f"  Uploading final batch of {len(pending_ops)} files...")
        api.create_commit(
            repo_id=TARGET_REPO, repo_type="dataset",
            operations=pending_ops,
            commit_message=f"Add {len(pending_ops)} Demucs-separated bass stems (final)"
        )
        for op in pending_ops:
            log_fh.write(op.path_in_repo + "\n")
        log_fh.flush()

    log_fh.close()
    log.info("Done!")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test with --dry_run**

```bash
cd /Users/leehamin/github.com/muse/backend/ml_models/dev/bass/scripts
python demucs_separate_slakh.py --dry_run
```

Expected: lists tracks to process, no uploads.

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/bass/scripts/demucs_separate_slakh.py
git commit -m "feat(data): add Demucs bass separation script for Slakh mixes"
```

---

## Task 4: Demucs separation — Vocal stem extraction script

**Files:**
- Create: `backend/ml_models/dev/vocal/scripts/demucs_separate_mir_st500.py`

- [ ] **Step 1: Create the vocal Demucs separation script**

Same pattern as Task 3 but for vocal stems from MIR-ST500 mixes. The key difference: MIR-ST500 mixes are local files (downloaded via yt-dlp), not on HF. Extract vocals stem, package as tar, upload to `lamooon/vocal-v1`.

```python
#!/usr/bin/env python3
"""
demucs_separate_mir_st500.py — Run Demucs on MIR-ST500 polyphonic mixes, upload separated vocals.

Expects MIR-ST500 mixes already downloaded (via yt-dlp / download_mir_st500.py).
Output: vocal_v1_mir_st500_demucs.tar uploaded to lamooon/vocal-v1

Usage:
    python demucs_separate_mir_st500.py --mix_dir /path/to/mir_st500/audio
    python demucs_separate_mir_st500.py --mix_dir /path/to/mir_st500/audio --dry_run
"""

import os
import tarfile
import argparse
import logging
import tempfile
import soundfile as sf
import numpy as np
import torch
from pathlib import Path
from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

TARGET_REPO = "lamooon/vocal-v1"
TARGET_FILENAME = "vocal_v1_mir_st500_demucs.tar"


def run_demucs_vocals(mix_path: str, output_dir: str, model, device) -> str:
    """Run htdemucs, return path to separated vocals."""
    from demucs.apply import apply_model

    wav, sr = sf.read(mix_path)
    if wav.ndim == 1:
        wav = wav[:, np.newaxis]
    wav_t = torch.from_numpy(wav.T).float()

    with torch.no_grad():
        stems = apply_model(model, wav_t[None].to(device), device=device,
                           overlap=0.25, shifts=1, split=True)[0]

    vocal_idx = list(model.sources).index("vocals")
    vocal_audio = stems[vocal_idx].cpu().numpy().T

    vocal_path = os.path.join(output_dir, Path(mix_path).stem + "_vocals.wav")
    sf.write(vocal_path, vocal_audio, sr)
    return vocal_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix_dir", required=True, help="Directory with MIR-ST500 mix audio files")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    mix_dir = Path(args.mix_dir)
    mix_files = sorted(list(mix_dir.glob("*.wav")) + list(mix_dir.glob("*.mp3")))
    log.info(f"Found {len(mix_files)} mix files in {mix_dir}")

    if args.dry_run:
        for f in mix_files[:10]:
            log.info(f"  Would process: {f.name}")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        separated_dir = os.path.join(tmpdir, "mir_st500_demucs")
        os.makedirs(separated_dir)

        for idx, mix_path in enumerate(mix_files):
            log.info(f"[{idx+1}/{len(mix_files)}] {mix_path.name}")
            vocal_path = run_demucs_vocals(str(mix_path), separated_dir)

        # Package as tar
        tar_path = os.path.join(tmpdir, TARGET_FILENAME)
        log.info(f"Packaging {len(mix_files)} separated vocals into {TARGET_FILENAME}...")
        with tarfile.open(tar_path, "w") as tar:
            tar.add(separated_dir, arcname="mir_st500_demucs")

        # Upload
        log.info(f"Uploading {TARGET_FILENAME} to {TARGET_REPO}...")
        api = HfApi()
        api.upload_file(
            path_or_fileobj=tar_path,
            path_in_repo=TARGET_FILENAME,
            repo_id=TARGET_REPO,
            repo_type="dataset",
        )

    log.info("Done!")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add backend/ml_models/dev/vocal/scripts/demucs_separate_mir_st500.py
git commit -m "feat(data): add Demucs vocal separation script for MIR-ST500"
```

---

## Task 5: Demucs separation — Modify bass dataloader for mixed training

**Files:**
- Modify: `backend/ml_models/dev/bass/training_scripts/bass_train_v4_hf.py`

- [ ] **Step 1: Add Demucs config fields**

In the `Config` class (around line 99), add:

```python
    # Demucs-separated training (번외)
    USE_DEMUCS_STEMS: bool = False
    DEMUCS_MIX_RATIO: float = 0.5  # probability of using Demucs stem per sample
    DEMUCS_HF_PREFIX: str = "bass_dataset_v4/slakh_bass_demucs"
```

- [ ] **Step 2: Extend manifest with Demucs paths**

In the `build_manifest()` function, after building the standard manifest entries, add Demucs path for each Slakh track:

```python
    # Add Demucs-separated paths where available (Slakh entries only — identified by
    # hf_audio path starting with "bass_dataset_v4/slakh_bass/", not IDMT or augmented)
    if config.USE_DEMUCS_STEMS:
        for entry in manifest:
            audio_path = entry.get("hf_audio", entry.get("audio_path", ""))
            if "slakh_bass/" in audio_path and "slakh_bass_demucs" not in audio_path:
                demucs_path = f"{config.DEMUCS_HF_PREFIX}/{entry['split']}/{entry['track']}/bass.flac"
                entry["hf_audio_demucs"] = demucs_path
```

- [ ] **Step 3: Modify `__getitem__` to randomly select clean vs Demucs stem**

In the dataset class's audio loading section, add the random selection:

```python
        # Choose clean or Demucs-separated stem
        audio_key = "hf_audio"
        if (self.use_demucs and "hf_audio_demucs" in entry
                and random.random() < self.demucs_mix_ratio):
            audio_key = "hf_audio_demucs"

        try:
            audio_path = hf_hub_download(self.repo_id, entry[audio_key],
                                         repo_type="dataset")
        except Exception:
            # Fall back to clean stem if Demucs version not available
            audio_path = hf_hub_download(self.repo_id, entry["hf_audio"],
                                         repo_type="dataset")
```

- [ ] **Step 4: Add CLI flags**

In `argparse` setup, add:

```python
    parser.add_argument("--use_demucs", action="store_true", help="Mix in Demucs-separated stems")
    parser.add_argument("--demucs_ratio", type=float, default=0.5, help="Demucs stem probability")
```

- [ ] **Step 5: Commit**

```bash
git add backend/ml_models/dev/bass/training_scripts/bass_train_v4_hf.py
git commit -m "feat(bass): add Demucs-separated stem toggle to dataloader"
```

---

## Task 5b: Demucs separation — Modify vocal dataloader for mixed training

**Files:**
- Modify: `backend/ml_models/dev/vocal/src/dataset.py`
- Modify: `backend/ml_models/dev/vocal/train.py`

- [ ] **Step 1: Add Demucs config to vocal training**

In `train.py` argparse setup, add:

```python
    parser.add_argument("--use_demucs", action="store_true", help="Mix in Demucs-separated vocals")
    parser.add_argument("--demucs_ratio", type=float, default=0.5, help="Demucs stem probability")
```

Pass these to the dataset constructor.

- [ ] **Step 2: Modify VocalTranscriptionDataset to support Demucs stems**

In `dataset.py`, add logic to `__getitem__` similar to bass Task 5:

```python
        # Choose clean or Demucs-separated audio
        if self.use_demucs and hasattr(self, 'demucs_audio_dir') and random.random() < self.demucs_ratio:
            # Look for Demucs-separated version
            demucs_path = self.demucs_audio_dir / audio_path.name.replace(".wav", "_vocals.wav")
            if demucs_path.exists():
                audio_path = demucs_path
        # Labels remain identical
```

The Demucs-separated vocals tar (`vocal_v1_mir_st500_demucs.tar`) is extracted to a local directory. The dataset checks for the Demucs version and falls back to clean if not available.

- [ ] **Step 3: Commit**

```bash
git add backend/ml_models/dev/vocal/src/dataset.py backend/ml_models/dev/vocal/train.py
git commit -m "feat(vocal): add Demucs-separated stem toggle to vocal dataloader"
```

---

## Task 6: DDSP — Prepare training data from IDMT

**Files:**
- Create: `backend/ml_models/dev/bass/scripts/ddsp_prepare_data.py`

- [ ] **Step 1: Create DDSP data preparation script**

This extracts f0 (via CREPE) and loudness from 17 IDMT bass tracks, saving as numpy arrays for DDSP training.

```python
#!/usr/bin/env python3
"""
ddsp_prepare_data.py — Extract f0 + loudness from IDMT bass tracks for DDSP training.

Uses CREPE for f0 extraction (continuous frame-level pitch with natural micro-variations).
Output: ddsp_training_data/{track_name}/{f0.npy, loudness.npy, audio.npy}

Usage:
    python ddsp_prepare_data.py
"""

import os
import numpy as np
import librosa
import crepe
import logging
from pathlib import Path
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HF_REPO = "lamooon/u3571824-fyp-backup"
IDMT_PREFIX = "bass_dataset_v4/IDMT"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "ddsp_training_data")
SAMPLE_RATE = 16000  # DDSP standard
FRAME_RATE = 250     # DDSP standard frame rate


def extract_f0_loudness(audio_path: str):
    """Extract CREPE f0 and A-weighted loudness."""
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    # CREPE f0 extraction
    _, f0, confidence, _ = crepe.predict(
        y, SAMPLE_RATE,
        step_size=1000.0 / FRAME_RATE,  # ms per frame
        viterbi=True,  # smooth f0 track
        model_capacity="medium"
    )

    # A-weighted loudness (dB)
    hop = SAMPLE_RATE // FRAME_RATE
    n_frames = len(f0)
    loudness = np.zeros(n_frames)
    for i in range(n_frames):
        start = i * hop
        end = min(start + hop * 4, len(y))  # ~4 frame window
        frame = y[start:end]
        if len(frame) > 0:
            rms = np.sqrt(np.mean(frame ** 2) + 1e-9)
            loudness[i] = 20 * np.log10(rms + 1e-9)

    # Resample audio to exact frame alignment
    n_samples = n_frames * (SAMPLE_RATE // FRAME_RATE)
    audio_trimmed = y[:n_samples]

    return f0, loudness, confidence, audio_trimmed


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # List IDMT tracks from HF
    from huggingface_hub import HfApi
    api = HfApi()
    files = list(api.list_repo_tree(HF_REPO, path_prefix=IDMT_PREFIX, repo_type="dataset", recursive=True))
    audio_files = [f.rfilename for f in files if f.rfilename.endswith((".wav", ".flac"))]

    log.info(f"Found {len(audio_files)} IDMT audio files")

    for audio_hf_path in audio_files:
        track_name = Path(audio_hf_path).stem
        track_dir = os.path.join(OUTPUT_DIR, track_name)

        if os.path.exists(os.path.join(track_dir, "f0.npy")):
            log.info(f"  Skipping {track_name} (already processed)")
            continue

        log.info(f"  Processing {track_name}...")
        local_path = hf_hub_download(HF_REPO, audio_hf_path, repo_type="dataset")

        f0, loudness, confidence, audio = extract_f0_loudness(local_path)

        os.makedirs(track_dir, exist_ok=True)
        np.save(os.path.join(track_dir, "f0.npy"), f0)
        np.save(os.path.join(track_dir, "loudness.npy"), loudness)
        np.save(os.path.join(track_dir, "confidence.npy"), confidence)
        np.save(os.path.join(track_dir, "audio.npy"), audio)
        log.info(f"    Saved: {len(f0)} frames, f0 range: {f0[f0>0].min():.1f}-{f0[f0>0].max():.1f} Hz")

    log.info(f"Done! Data saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add backend/ml_models/dev/bass/scripts/ddsp_prepare_data.py
git commit -m "feat(ddsp): add IDMT bass f0/loudness extraction for DDSP training"
```

---

## Task 7: DDSP — Fine-tune on IDMT bass

**Files:**
- Create: `backend/ml_models/dev/bass/scripts/ddsp_finetune.py`

- [ ] **Step 1: Create DDSP fine-tuning script**

```python
#!/usr/bin/env python3
"""
ddsp_finetune.py — Fine-tune pretrained DDSP autoencoder on IDMT bass recordings.

Loads Magenta pretrained DDSP checkpoint, fine-tunes decoder on bass data.
Outputs: fine-tuned model + per-track timbre embeddings.

Usage:
    python ddsp_finetune.py --data_dir ../ddsp_training_data --epochs 1000
"""

import os
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# NOTE: This script uses ddsp-pytorch (https://github.com/acids-ircam/ddsp_pytorch)
# or the DDSP library. The exact import depends on which DDSP implementation is available.
# Install: pip install ddsp  (TensorFlow-based) or pip install ddsp-pytorch (PyTorch-based)
#
# If using ddsp-pytorch:
#   from ddsp_pytorch.synth import Harmonic, FilteredNoise
#   from ddsp_pytorch.core import mlp, gru
#
# If TF-based ddsp is preferred (Magenta pretrained checkpoints):
#   import ddsp
#   import ddsp.training
#
# The implementation below outlines the PyTorch path.
# Adapt imports based on which library is installed.


class SimpleDDSPDecoder(nn.Module):
    """
    Simplified DDSP decoder: f0 + loudness + z_timbre -> harmonic + noise params.
    """

    def __init__(self, n_harmonics=60, n_noise_bands=65, z_dim=16):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.n_noise_bands = n_noise_bands

        # MLP: (f0, loudness, z_timbre) -> hidden
        input_dim = 1 + 1 + z_dim  # f0_scaled + loudness_scaled + z
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(),
        )
        self.gru = nn.GRU(512, 512, batch_first=True)
        self.harmonic_head = nn.Linear(512, n_harmonics + 1)  # amplitudes + overall amp
        self.noise_head = nn.Linear(512, n_noise_bands)

    def forward(self, f0, loudness, z_timbre):
        """
        f0: (B, T, 1) in Hz
        loudness: (B, T, 1) in dB
        z_timbre: (B, 1, z_dim) broadcast to all frames
        """
        B, T, _ = f0.shape
        z_expanded = z_timbre.expand(B, T, -1)

        # Normalize inputs
        f0_scaled = (f0 / 500.0)  # rough normalization
        loud_scaled = (loudness + 120.0) / 120.0  # dB to [0, 1] range

        x = torch.cat([f0_scaled, loud_scaled, z_expanded], dim=-1)
        h = self.mlp(x)
        h, _ = self.gru(h)

        harm_params = self.harmonic_head(h)  # (B, T, n_harmonics + 1)
        noise_params = self.noise_head(h)     # (B, T, n_noise_bands)

        return harm_params, noise_params


def train(args):
    data_dir = Path(args.data_dir)
    tracks = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    log.info(f"Found {len(tracks)} tracks in {data_dir}")

    # Load all data
    all_data = []
    for track_dir in tracks:
        f0 = np.load(track_dir / "f0.npy")
        loudness = np.load(track_dir / "loudness.npy")
        audio = np.load(track_dir / "audio.npy")
        all_data.append({
            "name": track_dir.name,
            "f0": torch.from_numpy(f0).float(),
            "loudness": torch.from_numpy(loudness).float(),
            "audio": torch.from_numpy(audio).float(),
        })

    # Initialize model + per-track timbre embeddings
    z_dim = 16
    model = SimpleDDSPDecoder(z_dim=z_dim)
    timbre_embeddings = nn.Embedding(len(all_data), z_dim)
    nn.init.normal_(timbre_embeddings.weight, 0, 0.1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    timbre_embeddings.to(device)

    optimizer = optim.Adam(
        list(model.parameters()) + list(timbre_embeddings.parameters()),
        lr=1e-3
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    segment_frames = 1000  # ~4 seconds at 250fps
    for epoch in range(args.epochs):
        total_loss = 0
        n_batches = 0

        for track_idx, data in enumerate(all_data):
            f0 = data["f0"].to(device)
            loud = data["loudness"].to(device)

            # Random segment
            if len(f0) > segment_frames:
                start = np.random.randint(0, len(f0) - segment_frames)
                f0_seg = f0[start:start + segment_frames].unsqueeze(0).unsqueeze(-1)
                loud_seg = loud[start:start + segment_frames].unsqueeze(0).unsqueeze(-1)
            else:
                f0_seg = f0.unsqueeze(0).unsqueeze(-1)
                loud_seg = loud.unsqueeze(0).unsqueeze(-1)

            z = timbre_embeddings(torch.tensor([track_idx], device=device)).unsqueeze(1)

            harm_params, noise_params = model(f0_seg, loud_seg, z)

            # Multi-resolution spectral loss (simplified)
            # NOTE: Full implementation requires DDSP synthesizer to convert
            # harm_params + noise_params -> audio, then compute spectral loss.
            # This skeleton shows the training structure; actual synthesis
            # requires harmonic_synth(f0, harm_params) + filtered_noise(noise_params).
            # Use ddsp-pytorch or implement additive synthesis.
            loss = harm_params.abs().mean() + noise_params.abs().mean()  # placeholder

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        if (epoch + 1) % 50 == 0:
            log.info(f"Epoch {epoch+1}/{args.epochs}, loss: {total_loss/n_batches:.6f}")

    # Save model + timbre embeddings
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "ddsp_bass_decoder.pt")
    torch.save(timbre_embeddings.state_dict(), output_dir / "timbre_embeddings.pt")

    # Save individual timbre vectors for generation
    for idx, data in enumerate(all_data):
        z = timbre_embeddings.weight[idx].detach().cpu().numpy()
        np.save(output_dir / f"z_timbre_{data['name']}.npy", z)

    log.info(f"Saved model and {len(all_data)} timbre embeddings to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../ddsp_training_data")
    parser.add_argument("--output_dir", default="../ddsp_checkpoints")
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
```

**SCAFFOLD NOTE:** Tasks 7-9 (DDSP fine-tune, validate, generate) are architectural scaffolds. The loss function and synthesis are placeholders — they require a working DDSP synthesizer (harmonic + noise) to convert params to audio. Install `ddsp-pytorch` and fill in the synthesis + loss before running. Do NOT report these as "Scripts ready" until synthesis is implemented.

**Implementation requires:
1. A harmonic synthesizer that converts f0 + harmonic amplitudes -> audio
2. A filtered noise generator
3. Multi-resolution STFT loss comparing synthesized vs target audio

This depends on which DDSP library is installed. Check `ddsp-pytorch` (pip install ddsp-pytorch) for a PyTorch-native implementation, or the original TF-based `ddsp` library.

- [ ] **Step 2: Commit**

```bash
git add backend/ml_models/dev/bass/scripts/ddsp_finetune.py
git commit -m "feat(ddsp): add DDSP fine-tuning script for bass timbre learning"
```

---

## Task 8: DDSP — Go/no-go validation gate

**Files:**
- Create: `backend/ml_models/dev/bass/scripts/ddsp_validate.py`

- [ ] **Step 1: Create validation script**

This generates 5-10 test samples and runs quality checks. Must pass before full generation.

```python
#!/usr/bin/env python3
"""
ddsp_validate.py — Go/no-go quality gate for DDSP-generated bass audio.

Generates a few test samples from the fine-tuned DDSP model and checks:
1. Spectral similarity to IDMT originals
2. Transcription sanity (existing bass model can detect notes)
3. Saves spectrograms for manual listening test

Usage:
    python ddsp_validate.py --checkpoint_dir ../ddsp_checkpoints --n_samples 10
"""

import os
import argparse
import logging
import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def compare_spectrograms(generated_path: str, reference_path: str, output_path: str):
    """Compare mel spectrograms of generated vs reference audio."""
    y_gen, sr = librosa.load(generated_path, sr=22050)
    y_ref, sr = librosa.load(reference_path, sr=22050)

    mel_gen = librosa.feature.melspectrogram(y=y_gen, sr=sr, n_mels=128)
    mel_ref = librosa.feature.melspectrogram(y=y_ref, sr=sr, n_mels=128)

    mel_gen_db = librosa.power_to_db(mel_gen, ref=np.max)
    mel_ref_db = librosa.power_to_db(mel_ref, ref=np.max)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].set_title("Generated (DDSP)")
    librosa.display.specshow(mel_gen_db, sr=sr, ax=axes[0], x_axis="time", y_axis="mel")
    axes[1].set_title("Reference (IDMT)")
    librosa.display.specshow(mel_ref_db, sr=sr, ax=axes[1], x_axis="time", y_axis="mel")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    # Compute spectral distance
    min_len = min(mel_gen_db.shape[1], mel_ref_db.shape[1])
    dist = np.mean(np.abs(mel_gen_db[:, :min_len] - mel_ref_db[:, :min_len]))
    return dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="../ddsp_checkpoints")
    parser.add_argument("--n_samples", type=int, default=10)
    parser.add_argument("--output_dir", default="../ddsp_validation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("DDSP QUALITY GATE")
    log.info("=" * 60)
    log.info(f"Generate {args.n_samples} test samples, compare spectrograms")
    log.info(f"Output: {output_dir}")
    log.info("")

    # TODO: Load DDSP model, generate samples from random Slakh MIDI files,
    # compare against IDMT reference tracks, compute metrics.
    # This is a skeleton — fill in after ddsp_finetune.py produces a working model.

    log.info("GATE RESULT: [MANUAL CHECK REQUIRED]")
    log.info("  1. Listen to generated samples in output_dir/")
    log.info("  2. Compare spectrograms (*.png)")
    log.info("  3. If quality is acceptable, proceed with ddsp_generate.py")
    log.info("  4. If quality is poor, fall back to FluidSynth")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add backend/ml_models/dev/bass/scripts/ddsp_validate.py
git commit -m "feat(ddsp): add quality validation gate script"
```

---

## Task 9: DDSP — Generate bass stems from Slakh MIDI

**Files:**
- Create: `backend/ml_models/dev/bass/scripts/ddsp_generate.py`

- [ ] **Step 1: Create generation script**

```python
#!/usr/bin/env python3
"""
ddsp_generate.py — Generate bass audio from Slakh MIDI files using fine-tuned DDSP.

For each MIDI file, synthesize with N timbre embeddings (extracted from IDMT tracks).
Adds micro-pitch modulation and plucked-string loudness envelopes.

Output: ddsp_generated/{timbre_id}/Track{N}/bass.flac

Usage:
    python ddsp_generate.py --checkpoint_dir ../ddsp_checkpoints --n_timbres 3
    python ddsp_generate.py --checkpoint_dir ../ddsp_checkpoints --limit 10  # test run
"""

import os
import json
import argparse
import logging
import numpy as np
import mido
import soundfile as sf
from pathlib import Path
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HF_REPO = "lamooon/u3571824-fyp-backup"
MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "..", "slakh_bass_manifest_local.json")
SAMPLE_RATE = 16000
FRAME_RATE = 250


def midi_to_f0_loudness(midi_path: str, duration_s: float) -> tuple:
    """
    Convert MIDI note events to continuous f0 + loudness contours.
    Bass-specific: instantaneous step transitions, exponential decay.
    """
    n_frames = int(duration_s * FRAME_RATE)
    f0 = np.zeros(n_frames)
    loudness = np.full(n_frames, -120.0)  # silence in dB

    mid = mido.MidiFile(midi_path)
    tempo = 500000  # default 120 BPM
    current_time = 0.0
    active_notes = {}

    for msg in mido.merge_tracks(mid.tracks):
        current_time += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)

        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active_notes[msg.note] = {
                "start_time": current_time,
                "velocity": msg.velocity,
            }
        elif msg.type in ("note_off", "note_on") and (msg.type == "note_off" or msg.velocity == 0):
            if msg.note in active_notes:
                note = active_notes.pop(msg.note)
                start_frame = int(note["start_time"] * FRAME_RATE)
                end_frame = min(int(current_time * FRAME_RATE), n_frames)

                if start_frame < n_frames:
                    freq = 440.0 * (2.0 ** ((msg.note - 69) / 12.0))

                    for f in range(start_frame, min(end_frame, n_frames)):
                        f0[f] = freq
                        # Exponential decay (plucked string model)
                        t_since_onset = (f - start_frame) / FRAME_RATE
                        decay = np.exp(-t_since_onset * 3.0)  # ~0.3s decay constant
                        vel_db = -60 + (note["velocity"] / 127.0) * 50  # map velocity to dB
                        loudness[f] = vel_db * decay

                        # Micro-pitch modulation (±5-10 cents, ~5Hz LFO)
                        modulation = np.random.uniform(5, 10)  # cents
                        lfo = np.sin(2 * np.pi * 5.0 * t_since_onset)
                        f0[f] *= 2.0 ** (modulation * lfo / 1200.0)

    return f0, loudness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="../ddsp_checkpoints")
    parser.add_argument("--output_dir", default="../ddsp_generated")
    parser.add_argument("--n_timbres", type=int, default=3, help="Number of timbre variants")
    parser.add_argument("--limit", type=int, default=0, help="Limit tracks for testing")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)

    # Load timbre embeddings
    timbre_files = sorted(checkpoint_dir.glob("z_timbre_*.npy"))
    log.info(f"Found {len(timbre_files)} timbre embeddings")

    # Select most diverse timbres
    # TODO: Cluster embeddings and pick N most distant
    selected_timbres = timbre_files[:args.n_timbres]
    log.info(f"Using {len(selected_timbres)} timbres: {[t.stem for t in selected_timbres]}")

    # Load manifest
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    tracks = [e for e in manifest if e.get("split") in ("train", "validation")]
    if args.limit > 0:
        tracks = tracks[:args.limit]

    log.info(f"Generating for {len(tracks)} tracks × {len(selected_timbres)} timbres")

    for tidx, timbre_path in enumerate(selected_timbres):
        timbre_name = timbre_path.stem.replace("z_timbre_", "")
        z_timbre = np.load(timbre_path)

        for idx, entry in enumerate(tracks):
            track_id = entry["track"]
            split = entry["split"]
            out_path = output_dir / f"timbre_{tidx}" / split / track_id / "bass.flac"

            if out_path.exists():
                continue

            if (idx + 1) % 100 == 0:
                log.info(f"  Timbre {tidx}: [{idx+1}/{len(tracks)}]")

            # Download MIDI
            midi_local = hf_hub_download(
                HF_REPO, entry["hf_midi"], repo_type="dataset"
            )

            # Get duration from MIDI
            mid = mido.MidiFile(midi_local)
            duration_s = mid.length

            if duration_s < 1.0:
                continue

            # Convert MIDI to f0 + loudness
            f0, loudness = midi_to_f0_loudness(midi_local, duration_s)

            # TODO: Run DDSP decoder to synthesize audio from (f0, loudness, z_timbre)
            # Placeholder: generate silence for now
            audio = np.zeros(int(duration_s * SAMPLE_RATE))

            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, SAMPLE_RATE)

    log.info(f"Generation complete. Output: {output_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add backend/ml_models/dev/bass/scripts/ddsp_generate.py
git commit -m "feat(ddsp): add bass audio generation from MIDI + DDSP timbres"
```

---

## Task 10: DDSP — Upload generated stems to HF

**Files:**
- Create: `backend/ml_models/dev/bass/scripts/ddsp_upload_hf.py`

- [ ] **Step 1: Create upload script**

Same pattern as `slakh_bass_extract_upload.py`: CommitOperationAdd, 50 files/commit, resume log.

```python
#!/usr/bin/env python3
"""
ddsp_upload_hf.py — Batch upload DDSP-generated bass stems to HuggingFace.

Usage:
    python ddsp_upload_hf.py --generated_dir ../ddsp_generated
    python ddsp_upload_hf.py --generated_dir ../ddsp_generated --dry_run
"""

import os
import argparse
import logging
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HF_REPO = "lamooon/u3571824-fyp-backup"
HF_PREFIX = "bass_dataset_v4/ddsp_generated"
COMMIT_BATCH = 50
LOG_FILE = os.path.join(os.path.dirname(__file__), "ddsp_uploaded.log")


def load_uploaded() -> set:
    if not os.path.exists(LOG_FILE):
        return set()
    with open(LOG_FILE) as f:
        return {l.strip() for l in f if l.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated_dir", required=True)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    gen_dir = Path(args.generated_dir)
    uploaded = load_uploaded()
    api = HfApi()

    # Collect all FLAC files
    all_files = sorted(gen_dir.rglob("*.flac"))
    pending = []

    for fpath in all_files:
        rel = fpath.relative_to(gen_dir)
        hf_path = f"{HF_PREFIX}/{rel}"
        if hf_path not in uploaded:
            pending.append((str(fpath), hf_path))

    log.info(f"Files to upload: {len(pending)} (already done: {len(uploaded)})")

    if args.dry_run:
        for _, hf_path in pending[:20]:
            log.info(f"  Would upload: {hf_path}")
        return

    log_fh = open(LOG_FILE, "a")
    batch = []

    for idx, (local, hf_path) in enumerate(pending):
        batch.append(CommitOperationAdd(path_in_repo=hf_path, path_or_fileobj=local))

        if len(batch) >= COMMIT_BATCH:
            log.info(f"  [{idx+1}/{len(pending)}] Uploading batch of {len(batch)}...")
            api.create_commit(
                repo_id=HF_REPO, repo_type="dataset",
                operations=batch,
                commit_message=f"Add {len(batch)} DDSP-generated bass stems"
            )
            for op in batch:
                log_fh.write(op.path_in_repo + "\n")
            log_fh.flush()
            batch = []

    if batch:
        log.info(f"  Uploading final batch of {len(batch)}...")
        api.create_commit(
            repo_id=HF_REPO, repo_type="dataset",
            operations=batch,
            commit_message=f"Add {len(batch)} DDSP-generated bass stems (final)"
        )
        for op in batch:
            log_fh.write(op.path_in_repo + "\n")
        log_fh.flush()

    log_fh.close()
    log.info("Done!")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add backend/ml_models/dev/bass/scripts/ddsp_upload_hf.py
git commit -m "feat(ddsp): add batch HF upload script for generated bass stems"
```

---

## Task 11: Integrate DDSP data into bass dataloader

**Files:**
- Modify: `backend/ml_models/dev/bass/training_scripts/bass_train_v4_hf.py`

- [ ] **Step 1: Add DDSP config fields**

In `Config` class, add alongside Demucs fields:

```python
    # DDSP-generated data (번외)
    USE_DDSP_STEMS: bool = False
    DDSP_MIX_RATIO: float = 0.25  # probability of using DDSP stem per sample
    DDSP_HF_PREFIX: str = "bass_dataset_v4/ddsp_generated"
    DDSP_N_TIMBRES: int = 3
```

- [ ] **Step 2: Build DDSP manifest entries**

In `build_manifest()`, after the Demucs path addition, add DDSP entries:

```python
    # Add DDSP-generated paths as an alternative audio source (NOT as extra entries).
    # Instead of inflating the manifest, we add hf_audio_ddsp paths to existing
    # Slakh entries and sample via mix ratio in __getitem__.
    if config.USE_DDSP_STEMS:
        # Build list of available DDSP timbre directories
        ddsp_timbres = list(range(config.DDSP_N_TIMBRES))
        for entry in manifest:
            audio_path = entry.get("hf_audio", entry.get("audio_path", ""))
            if "slakh_bass/" in audio_path and "slakh_bass_demucs" not in audio_path:
                # Store all timbre paths; __getitem__ picks one randomly
                entry["hf_audio_ddsp"] = [
                    f"{config.DDSP_HF_PREFIX}/timbre_{t}/{entry['split']}/{entry['track']}/bass.flac"
                    for t in ddsp_timbres
                ]
```

- [ ] **Step 3: Update sampling logic**

Modify the sampling in `__getitem__` to implement the three-way split:

```python
        # Three-way source selection via mix ratios (spec: 50% clean, 25% Demucs, 25% DDSP)
        roll = random.random()
        if self.use_ddsp and "hf_audio_ddsp" in entry and roll < self.ddsp_mix_ratio:
            # Pick random timbre variant
            ddsp_paths = entry["hf_audio_ddsp"]
            audio_key = None
            ddsp_path = random.choice(ddsp_paths)
        elif self.use_demucs and "hf_audio_demucs" in entry and roll < (self.ddsp_mix_ratio + self.demucs_mix_ratio):
            audio_key = "hf_audio_demucs"
            ddsp_path = None
        else:
            audio_key = "hf_audio"
            ddsp_path = None
```

- [ ] **Step 4: Add CLI flags**

```python
    parser.add_argument("--use_ddsp", action="store_true", help="Include DDSP-generated stems")
    parser.add_argument("--ddsp_ratio", type=float, default=0.25, help="DDSP stem probability")
    parser.add_argument("--ddsp_n_timbres", type=int, default=3)
```

- [ ] **Step 5: Commit**

```bash
git add backend/ml_models/dev/bass/training_scripts/bass_train_v4_hf.py
git commit -m "feat(bass): integrate DDSP-generated stems into dataloader"
```

---

## Task 12: Update experimentation report

**Files:**
- Modify: `docs/experimentation_report.md`

- [ ] **Step 1: Update technique status to "implemented"**

Update the status table in the experimentation report:

```markdown
| # | Technique | Type | Status |
|---|-----------|------|--------|
| 1 | Test-time pitch-shifted aggregation | Inference-only | Implemented |
| 2 | Train on Demucs-separated audio | Data pipeline | Scripts ready |
| 3 | DDSP bass data augmentation | Data generation | Scaffolds only (need DDSP synthesis impl) |
```

- [ ] **Step 2: Commit**

```bash
git add docs/experimentation_report.md
git commit -m "docs: update experimentation report with implementation status"
```

---

## Execution Order Summary

```
Tasks 1-2:  TTA for bass + vocal (inference.py only, immediate)
Tasks 3-4:  Demucs separation scripts (run locally to generate data)
Task 5:     Bass dataloader Demucs toggle
Tasks 6-10: DDSP pipeline (prepare → finetune → validate → generate → upload)
Task 11:    Bass dataloader DDSP toggle
Task 12:    Update docs

After all scripts are ready:
  1. Run ddsp_prepare_data.py → ddsp_finetune.py → ddsp_validate.py (go/no-go)
  2. If passed: ddsp_generate.py → ddsp_upload_hf.py
  3. Run demucs_separate_slakh.py (local GPU, ~1,289 tracks)
  4. Run demucs_separate_mir_st500.py (local GPU, 385 tracks)
  5. Retrain bass with --use_demucs --use_ddsp
  6. Retrain vocal with --use_demucs
  7. Evaluate with ablation matrix
```
