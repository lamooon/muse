#!/usr/bin/env python3
"""
evaluate_slakh.py -- Evaluate bass and drum transcription on Slakh2100 test set.

Uses mir_eval for standardized evaluation metrics. Streams data from HuggingFace
(schismaudio/slakh2100) one track at a time to minimize memory usage.

Usage:
    python evaluate_slakh.py --instrument both --max_tracks 10 --output eval_results.json
    python evaluate_slakh.py --instrument bass --weights path/to/bass_v2.pth
    python evaluate_slakh.py --instrument drum --drum_checkpoint path/to/ckpt_best.pt

Requirements:
    pip install mir_eval pretty_midi huggingface_hub pyyaml librosa torch scipy numpy
"""

import os
import sys
import json
import time
import logging
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ============================================================
# Dependency checks
# ============================================================

_MISSING = []

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    _MISSING.append("torch (pip install torch)")

try:
    import librosa
except ImportError:
    _MISSING.append("librosa (pip install librosa)")

try:
    import mir_eval
    import mir_eval.transcription
    import mir_eval.onset
    import mir_eval.util
except ImportError:
    _MISSING.append("mir_eval (pip install mir_eval)")

try:
    import pretty_midi
except ImportError:
    _MISSING.append("pretty_midi (pip install pretty_midi)")

try:
    import yaml
except ImportError:
    _MISSING.append("pyyaml (pip install pyyaml)")

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    _MISSING.append("huggingface_hub (pip install huggingface_hub)")

try:
    from scipy.signal import find_peaks
except ImportError:
    _MISSING.append("scipy (pip install scipy)")

if _MISSING:
    print("ERROR: Missing required dependencies:")
    for dep in _MISSING:
        print(f"  - {dep}")
    print("\nInstall all with:")
    print("  pip install torch librosa mir_eval pretty_midi pyyaml huggingface_hub scipy numpy")
    sys.exit(1)

warnings.filterwarnings("ignore")

# ============================================================
# Add prod/ to path for model imports
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROD_DIR = SCRIPT_DIR.parent / "prod"
sys.path.insert(0, str(PROD_DIR))

from inference import (
    BassTranscriberV2,
    DrumTranscriber,
    TranscriptionConfig,
    compute_hcqt,
    load_weights,
    load_drum_model,
    merge_overlapping_predictions,
)

# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("evaluate_slakh")

# ============================================================
# Constants
# ============================================================

SLAKH_REPO = "schismaudio/slakh2100"
SLAKH_PREFIX = "slakh2100_flac_redux"


# ============================================================
# Demucs Source Separation
# ============================================================

def run_demucs_separation(mix_path: str, output_dir: str, device: str = "cpu") -> Dict[str, str]:
    """
    Separate mix into stems using Demucs (htdemucs).
    Returns dict mapping stem name → path.

    This enables the full pipeline evaluation:
      mix → Demucs → per-instrument transcription → evaluate
    which is directly comparable to MT3's end-to-end approach.
    """
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        import soundfile as sf
    except ImportError:
        logger.error("Demucs not installed. Install with: pip install demucs")
        raise

    logger.info(f"  Running Demucs on {Path(mix_path).name}...")
    model = get_model("htdemucs")
    model.to(device)

    wav_np, sr = sf.read(mix_path)
    wav = torch.from_numpy(wav_np).float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    else:
        wav = wav.t()

    wav = (wav - wav.mean()) / (wav.std() + 1e-5)
    wav = wav.to(device)

    with torch.no_grad():
        stems_tensor = apply_model(
            model, wav[None], device=device,
            overlap=0.25, shifts=1, split=True, progress=False
        )[0]

    os.makedirs(output_dir, exist_ok=True)
    stem_paths = {}
    for name, audio in zip(model.sources, stems_tensor):
        path = os.path.join(output_dir, f"{name}.wav")
        wav_cpu = audio.cpu().numpy().T
        sf.write(path, wav_cpu, sr)
        stem_paths[name] = path

    logger.info(f"  Demucs done: {list(stem_paths.keys())}")
    return stem_paths

# Bass constants
BASS_MIDI_LOW = 28
BASS_MIDI_HIGH = 67
BASS_N_PITCHES = 40
BASS_SR_HCQT = 22050
BASS_SR_MERT = 24000
BASS_HOP = 256
BASS_FPS = 86  # ~22050 / 256
BASS_FMIN = 41.2
BASS_SEQ_LEN = 400
BASS_N_BINS = 72
BASS_HARMONICS = (1, 2, 3)

# Drum constants (9-class v1/v1.5)
DRUM_9_CLASSES = [
    "kick", "snare", "hi-hat-closed", "hi-hat-open",
    "tom-low", "tom-mid", "tom-high", "crash", "ride",
]
DRUM_9_GM = {
    0: 36,  # kick
    1: 38,  # snare
    2: 42,  # hi-hat closed
    3: 46,  # hi-hat open
    4: 41,  # tom low
    5: 45,  # tom mid
    6: 48,  # tom high
    7: 49,  # crash
    8: 51,  # ride
}

# Drum constants (5-class v2.2)
DRUM_5_CLASSES = ["kick", "snare", "hihat", "tom", "cymbal"]
DRUM_5_GM = {
    0: [36],                       # kick
    1: [38],                       # snare
    2: [42, 44, 46],               # hihat (closed, pedal, open)
    3: [41, 43, 45, 47, 48],      # tom
    4: [49, 51, 52, 55, 57],      # cymbal (crash1, ride1, china, splash, crash2)
}

# Reverse mapping: GM pitch -> class_index for 9-class
GM_TO_9CLASS = {}
for _cls_idx, _gm_pitch in DRUM_9_GM.items():
    GM_TO_9CLASS[_gm_pitch] = _cls_idx

# Reverse mapping: GM pitch -> class_index for 5-class
GM_TO_5CLASS = {}
for _cls_idx, _gm_pitches in DRUM_5_GM.items():
    for _gm_pitch in _gm_pitches:
        GM_TO_5CLASS[_gm_pitch] = _cls_idx


# ============================================================
# Slakh Data Access
# ============================================================

def list_test_tracks(cache_dir: str, split: str = "test") -> List[str]:
    """
    Discover available test tracks by probing metadata.yaml for each
    candidate track number in the split's expected range.
    Returns sorted list of track names like ['Track01500', ...].
    """
    tracks = []

    # Determine scan range based on split
    if split == "test":
        scan_range = range(1500, 2100)
    elif split == "validation":
        scan_range = range(1300, 1500)
    else:  # train
        scan_range = range(1, 1300)

    logger.info(
        f"Scanning for {split} tracks in {SLAKH_REPO} "
        f"(range {scan_range.start}-{scan_range.stop - 1})..."
    )

    for track_num in scan_range:
        track_name = f"Track{track_num:05d}"
        try:
            metadata_path = hf_hub_download(
                repo_id=SLAKH_REPO,
                filename=f"{SLAKH_PREFIX}/{split}/{track_name}/metadata.yaml",
                repo_type="dataset",
                cache_dir=cache_dir,
                local_dir=None,
            )
            if os.path.exists(metadata_path):
                tracks.append(track_name)
        except Exception:
            continue

    logger.info(f"Found {len(tracks)} tracks in {split} split")
    return sorted(tracks)


def download_track_file(
    track_name: str, filename: str, cache_dir: str, split: str = "test",
) -> Optional[str]:
    """
    Download a single file from a Slakh track via hf_hub_download.
    Returns local path or None if not found.
    """
    remote_path = f"{SLAKH_PREFIX}/{split}/{track_name}/{filename}"
    try:
        local_path = hf_hub_download(
            repo_id=SLAKH_REPO,
            filename=remote_path,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
        return local_path
    except Exception as e:
        logger.debug(f"Could not download {remote_path}: {e}")
        return None


def parse_metadata(metadata_path: str) -> Dict:
    """Parse Slakh metadata.yaml and return the dict."""
    with open(metadata_path, "r") as f:
        meta = yaml.safe_load(f)
    return meta


def find_bass_stems(metadata: Dict) -> List[str]:
    """Find bass stem names from metadata (inst_class=='Bass' or GM program 32-39)."""
    bass_stems = []
    if "stems" not in metadata:
        return bass_stems
    for stem_name, stem_data in metadata["stems"].items():
        inst_class = stem_data.get("inst_class", "")
        program_num = stem_data.get("program_num", -1)
        is_drum = stem_data.get("is_drum", False)
        if is_drum:
            continue
        if inst_class.lower() == "bass" or (32 <= program_num <= 39):
            if stem_data.get("audio_rendered", True):
                bass_stems.append(stem_name)
    return bass_stems


def find_drum_stems(metadata: Dict) -> List[str]:
    """Find drum stem names from metadata (is_drum==True)."""
    drum_stems = []
    if "stems" not in metadata:
        return drum_stems
    for stem_name, stem_data in metadata["stems"].items():
        if stem_data.get("is_drum", False):
            if stem_data.get("audio_rendered", True):
                drum_stems.append(stem_name)
    return drum_stems


# ============================================================
# Ground Truth Extraction
# ============================================================

def extract_bass_gt_from_midi(midi_path: str) -> List[Tuple[float, float, int]]:
    """
    Extract bass note events from a MIDI file using pretty_midi.
    Returns sorted list of (onset_time, offset_time, midi_pitch).
    """
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            if note.end - note.start < 0.01:
                continue
            notes.append((note.start, note.end, note.pitch))
    return sorted(notes, key=lambda x: x[0])


def extract_drum_gt_from_midi(midi_path: str) -> Dict[int, np.ndarray]:
    """
    Extract drum onset times per GM pitch from MIDI.
    Returns dict mapping GM_pitch -> np.array of onset times (sorted).
    """
    pm = pretty_midi.PrettyMIDI(midi_path)
    onsets_by_pitch: Dict[int, List[float]] = {}
    for inst in pm.instruments:
        if not inst.is_drum:
            continue
        for note in inst.notes:
            gm = note.pitch
            if gm not in onsets_by_pitch:
                onsets_by_pitch[gm] = []
            onsets_by_pitch[gm].append(note.start)
    for gm in onsets_by_pitch:
        onsets_by_pitch[gm] = np.array(sorted(onsets_by_pitch[gm]))
    return onsets_by_pitch


# ============================================================
# Bass Model Loading & Inference
# ============================================================

def load_bass_model(weights_path: str, device: str = "cpu") -> BassTranscriberV2:
    """
    Load BassTranscriberV2 with weights.
    Supports both prod weights (bass_v2.pth) and training checkpoints
    (key "model" in state dict) via the load_weights helper.
    """
    logger.info(f"Loading bass model from {weights_path}")
    model = BassTranscriberV2(
        mert_model_id="m-a-p/MERT-v1-95M",
        hidden_dim=768,
        n_transformer_layers=6,
        use_hcqt=True,
        n_midi_bins=BASS_N_PITCHES,
    )
    model.load_mert()
    model = load_weights(model, weights_path, device)
    model.to(device)
    model.eval()
    return model


def bass_inference(
    model: BassTranscriberV2, audio_path: str, device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run bass model inference on an audio file.
    Process in chunks of 400 frames (~4.6s at 86fps), overlap and merge.
    Returns (onset_probs, frame_probs) each of shape (T, 40).
    """
    waveform_24k, _ = librosa.load(audio_path, sr=BASS_SR_MERT, mono=True)
    waveform_22k, _ = librosa.load(audio_path, sr=BASS_SR_HCQT, mono=True)

    chunk_duration_s = BASS_SEQ_LEN / BASS_FPS  # ~4.65 seconds
    chunk_samples_24k = int(chunk_duration_s * BASS_SR_MERT)
    chunk_samples_22k = int(chunk_duration_s * BASS_SR_HCQT)
    hop_samples_24k = chunk_samples_24k // 2
    hop_samples_22k = chunk_samples_22k // 2

    n_chunks = max(1, int(np.ceil(len(waveform_24k) / hop_samples_24k)))

    all_onset_probs = []
    all_frame_probs = []

    for i in range(n_chunks):
        start_24k = i * hop_samples_24k
        end_24k = min(start_24k + chunk_samples_24k, len(waveform_24k))
        start_22k = i * hop_samples_22k
        end_22k = min(start_22k + chunk_samples_22k, len(waveform_22k))

        chunk_24k = waveform_24k[start_24k:end_24k]
        chunk_22k = waveform_22k[start_22k:end_22k]

        if len(chunk_24k) < chunk_samples_24k:
            chunk_24k = np.pad(chunk_24k, (0, chunk_samples_24k - len(chunk_24k)))
        if len(chunk_22k) < chunk_samples_22k:
            chunk_22k = np.pad(chunk_22k, (0, chunk_samples_22k - len(chunk_22k)))

        # HCQT: (H, F, T) -> permute to (H, T, F) -> (1, H, T, F)
        hcqt_np = compute_hcqt(
            chunk_22k,
            sr=BASS_SR_HCQT,
            hop_length=BASS_HOP,
            harmonics=BASS_HARMONICS,
            n_bins=BASS_N_BINS,
            fmin=BASS_FMIN,
        )
        hcqt_tensor = (
            torch.FloatTensor(hcqt_np)
            .permute(0, 2, 1)
            .unsqueeze(0)
            .to(device)
        )
        wav_tensor = torch.FloatTensor(chunk_24k).unsqueeze(0).to(device)

        with torch.no_grad():
            onset_logits, frame_logits = model(wav_tensor, hcqt_tensor)
            onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]
            frame_probs = torch.sigmoid(frame_logits).cpu().numpy()[0]

        all_onset_probs.append(onset_probs)
        all_frame_probs.append(frame_probs)

    onset_merged = merge_overlapping_predictions(all_onset_probs, overlap_frames=50)
    frame_merged = merge_overlapping_predictions(all_frame_probs, overlap_frames=50)

    return onset_merged, frame_merged


def extract_bass_notes_from_predictions(
    onset_probs: np.ndarray,
    frame_probs: np.ndarray,
    onset_threshold: float = 0.3,
    frame_threshold: float = 0.3,
    min_duration_s: float = 0.05,
) -> List[Tuple[float, float, int]]:
    """
    Extract note events from sigmoid onset/frame probabilities.

    Algorithm:
      a. Peak-pick onsets using scipy.signal.find_peaks(height=threshold, distance=3)
      b. For each onset, extend forward while frame_probs[t, p] > frame_threshold
      c. Min duration filter (50ms)
      d. Create (onset_time, offset_time, midi_pitch) where midi_pitch = pitch_idx + 28
    """
    T, n_pitches = onset_probs.shape
    frame_dur = 1.0 / BASS_FPS
    min_duration_frames = max(1, int(min_duration_s / frame_dur))
    notes = []

    for p in range(n_pitches):
        peaks, _ = find_peaks(
            onset_probs[:, p],
            height=onset_threshold,
            distance=3,
        )

        for onset_frame in peaks:
            offset_frame = onset_frame + 1
            while offset_frame < T and frame_probs[offset_frame, p] > frame_threshold:
                offset_frame += 1

            if offset_frame - onset_frame < min_duration_frames:
                offset_frame = min(onset_frame + min_duration_frames, T)

            onset_time = onset_frame * frame_dur
            offset_time = offset_frame * frame_dur
            if offset_time - onset_time < min_duration_s:
                continue

            midi_pitch = p + BASS_MIDI_LOW
            notes.append((onset_time, offset_time, midi_pitch))

    return sorted(notes, key=lambda x: x[0])


# ============================================================
# Drum Model Loading & Inference
# ============================================================

def load_drum_model_9class(
    weights_path: str, device: str = "cpu",
) -> DrumTranscriber:
    """Load 9-class WavLM-based drum model from safetensors."""
    logger.info(f"Loading 9-class drum model from {weights_path}")
    model = load_drum_model(weights_path, device)
    return model


def load_drum_model_v22(checkpoint_path: str, device: str = "cpu"):
    """
    Load v2.2 BEATs-based 5-class drum model from a training checkpoint.
    Returns the model (DrumTranscriberV22).
    """
    logger.info(f"Loading v2.2 drum model from {checkpoint_path}")

    beats_dir = SCRIPT_DIR / "drum" / "training_scripts" / "v2.1"
    v22_dir = SCRIPT_DIR / "drum" / "training_scripts" / "v2.2"
    sys.path.insert(0, str(beats_dir))
    sys.path.insert(0, str(v22_dir))

    from drum_train_v2_2 import DrumTranscriberV22
    from BEATs import BEATs, BEATsConfig

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False,
    )

    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Extract BEATs weights from the full model state
    beats_state = {
        k.replace("beats.", ""): v
        for k, v in state_dict.items()
        if k.startswith("beats.")
    }

    beats_ckpt_path = os.environ.get(
        "BEATS_CHECKPOINT",
        str(beats_dir / "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"),
    )

    if os.path.exists(beats_ckpt_path):
        beats_ckpt = torch.load(
            beats_ckpt_path, map_location=device, weights_only=False,
        )
        cfg = BEATsConfig(beats_ckpt["cfg"])
        cfg.finetuned_model = False
        beats_model = BEATs(cfg)
    else:
        logger.warning(
            "BEATs checkpoint not found at %s. "
            "Attempting to reconstruct from saved weights.",
            beats_ckpt_path,
        )
        cfg = BEATsConfig({
            "encoder_embed_dim": 768,
            "encoder_layers": 12,
            "encoder_attention_heads": 12,
            "encoder_ffn_embed_dim": 3072,
            "finetuned_model": False,
        })
        beats_model = BEATs(cfg)

    if beats_state:
        beats_model.load_state_dict(beats_state, strict=False)

    model = DrumTranscriberV22(
        beats_model=beats_model,
        num_classes=5,
        gru_hidden=384,
        gru_layers=2,
        dropout=0.15,
    )
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    return model


def drum_inference_9class(
    model: DrumTranscriber, audio_path: str, device: str = "cpu",
) -> np.ndarray:
    """
    Run 9-class drum model inference in 3s chunks.
    Returns onset_probs of shape (T, 9).
    """
    waveform, _ = librosa.load(audio_path, sr=16000, mono=True)

    chunk_duration = 3.0
    chunk_samples = int(chunk_duration * 16000)
    hop_samples = chunk_samples // 2
    n_chunks = max(1, int(np.ceil(len(waveform) / hop_samples)))

    all_onset_probs = []

    for i in range(n_chunks):
        start = i * hop_samples
        end = min(start + chunk_samples, len(waveform))
        chunk = waveform[start:end]

        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

        wav_tensor = torch.FloatTensor(chunk).unsqueeze(0).to(device)

        with torch.no_grad():
            _, onset_logits = model(wav_tensor)
            onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]

        all_onset_probs.append(onset_probs)

    return merge_overlapping_predictions(all_onset_probs, overlap_frames=20)


def drum_inference_v22(
    model, audio_path: str, device: str = "cpu",
) -> np.ndarray:
    """
    Run v2.2 BEATs-based drum model inference in 8s chunks.
    Returns onset_probs of shape (T, 5).
    """
    waveform, _ = librosa.load(audio_path, sr=16000, mono=True)

    chunk_duration = 8.0
    chunk_samples = int(chunk_duration * 16000)
    hop_samples = chunk_samples // 2
    n_chunks = max(1, int(np.ceil(len(waveform) / hop_samples)))

    all_onset_probs = []

    for i in range(n_chunks):
        start = i * hop_samples
        end = min(start + chunk_samples, len(waveform))
        chunk = waveform[start:end]

        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

        wav_tensor = torch.FloatTensor(chunk).unsqueeze(0).to(device)

        with torch.no_grad():
            _, onset_logits = model(wav_tensor)
            onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]

        all_onset_probs.append(onset_probs)

    return merge_overlapping_predictions(all_onset_probs, overlap_frames=20)


def extract_drum_onsets_from_predictions(
    onset_probs: np.ndarray,
    num_classes: int,
    threshold: float = 0.3,
    fps: float = 50.0,
) -> Dict[int, np.ndarray]:
    """
    Peak-pick drum onsets per class using scipy.signal.find_peaks.
    Returns dict mapping class_index -> np.array of onset times in seconds.
    """
    T, C = onset_probs.shape
    frame_dur = 1.0 / fps
    onsets_by_class = {}

    for c in range(min(C, num_classes)):
        peaks, _ = find_peaks(
            onset_probs[:, c],
            height=threshold,
            distance=3,
        )
        onsets_by_class[c] = peaks.astype(float) * frame_dur

    return onsets_by_class


# ============================================================
# mir_eval Evaluation
# ============================================================

def evaluate_bass_track(
    est_notes: List[Tuple[float, float, int]],
    ref_notes: List[Tuple[float, float, int]],
    onset_tolerance: float = 0.05,
    pitch_tolerance: float = 50.0,
) -> Dict[str, float]:
    """
    Evaluate bass transcription for one track using
    mir_eval.transcription.precision_recall_f1_overlap.

    Args:
        est_notes: list of (onset, offset, midi_pitch) estimated
        ref_notes: list of (onset, offset, midi_pitch) reference
        onset_tolerance: 50ms onset tolerance
        pitch_tolerance: 50 cents pitch tolerance
        offset_ratio: None for onset-only evaluation
    """
    if len(ref_notes) == 0:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "n_ref": 0, "n_est": len(est_notes),
        }

    if len(est_notes) == 0:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "n_ref": len(ref_notes), "n_est": 0,
        }

    ref_intervals = np.array([(n[0], n[1]) for n in ref_notes])
    ref_pitches = np.array([librosa.midi_to_hz(n[2]) for n in ref_notes])

    est_intervals = np.array([(n[0], n[1]) for n in est_notes])
    est_pitches = np.array([librosa.midi_to_hz(n[2]) for n in est_notes])

    precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=pitch_tolerance,
        offset_ratio=None,  # onset-only evaluation
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n_ref": len(ref_notes),
        "n_est": len(est_notes),
    }


def evaluate_drum_track(
    est_onsets_by_class: Dict[int, np.ndarray],
    ref_onsets_by_gm: Dict[int, np.ndarray],
    gm_to_class: Dict[int, int],
    class_names: List[str],
    num_classes: int,
    window: float = 0.05,
) -> Dict[str, float]:
    """
    Evaluate drum transcription for one track using
    mir_eval.onset.f_measure per class.
    Returns per-class and macro-averaged onset F1.
    """
    # Aggregate reference onsets by model class (mapping GM pitches)
    ref_by_class: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
    for gm_pitch, onsets in ref_onsets_by_gm.items():
        if gm_pitch in gm_to_class:
            cls_idx = gm_to_class[gm_pitch]
            ref_by_class[cls_idx].extend(onsets.tolist())

    for c in ref_by_class:
        ref_by_class[c] = np.array(sorted(ref_by_class[c]))

    results = {}
    per_class_f1 = []

    for c in range(num_classes):
        cls_name = class_names[c] if c < len(class_names) else f"class_{c}"
        ref = ref_by_class.get(c, np.array([]))
        est = est_onsets_by_class.get(c, np.array([]))

        if len(ref) == 0 and len(est) == 0:
            results[f"f1_{cls_name}"] = float("nan")
            results[f"precision_{cls_name}"] = float("nan")
            results[f"recall_{cls_name}"] = float("nan")
            results[f"n_ref_{cls_name}"] = 0
            results[f"n_est_{cls_name}"] = 0
            continue

        if len(ref) == 0:
            results[f"f1_{cls_name}"] = 0.0
            results[f"precision_{cls_name}"] = 0.0
            results[f"recall_{cls_name}"] = 0.0
            results[f"n_ref_{cls_name}"] = 0
            results[f"n_est_{cls_name}"] = len(est)
            per_class_f1.append(0.0)
            continue

        if len(est) == 0:
            results[f"f1_{cls_name}"] = 0.0
            results[f"precision_{cls_name}"] = 0.0
            results[f"recall_{cls_name}"] = 0.0
            results[f"n_ref_{cls_name}"] = len(ref)
            results[f"n_est_{cls_name}"] = 0
            per_class_f1.append(0.0)
            continue

        f_measure, precision, recall = mir_eval.onset.f_measure(
            ref, est, window=window,
        )
        results[f"f1_{cls_name}"] = float(f_measure)
        results[f"precision_{cls_name}"] = float(precision)
        results[f"recall_{cls_name}"] = float(recall)
        results[f"n_ref_{cls_name}"] = len(ref)
        results[f"n_est_{cls_name}"] = len(est)
        per_class_f1.append(float(f_measure))

    results["f1_macro"] = float(np.mean(per_class_f1)) if per_class_f1 else 0.0
    return results


# ============================================================
# Track Processing
# ============================================================

def process_bass_track(
    track_name: str,
    bass_model: BassTranscriberV2,
    cache_dir: str,
    device: str,
    onset_threshold: float = 0.3,
    frame_threshold: float = 0.3,
    split: str = "test",
    use_demucs: bool = False,
) -> Optional[Dict]:
    """Download data, run inference, and evaluate one track for bass.

    If use_demucs=True, runs Demucs on mix.flac first (end-to-end pipeline,
    comparable to MT3). Otherwise uses mix.flac directly (upper bound).
    """
    logger.info(f"  [{track_name}] Downloading metadata...")

    meta_path = download_track_file(track_name, "metadata.yaml", cache_dir, split)
    if not meta_path:
        logger.warning(f"  [{track_name}] No metadata found, skipping")
        return None

    metadata = parse_metadata(meta_path)
    bass_stems = find_bass_stems(metadata)
    if not bass_stems:
        logger.info(f"  [{track_name}] No bass stems found, skipping")
        return None

    logger.info(f"  [{track_name}] Found {len(bass_stems)} bass stem(s): {bass_stems}")

    mix_path = download_track_file(track_name, "mix.flac", cache_dir, split)
    if not mix_path:
        logger.warning(f"  [{track_name}] No mix.flac found, skipping")
        return None

    # Collect ground truth from all bass MIDI stems
    all_ref_notes: List[Tuple[float, float, int]] = []
    for stem_name in bass_stems:
        midi_path = download_track_file(
            track_name, f"MIDI/{stem_name}.mid", cache_dir, split,
        )
        if midi_path is None:
            logger.warning(f"  [{track_name}] MIDI for {stem_name} not found")
            continue
        all_ref_notes.extend(extract_bass_gt_from_midi(midi_path))

    all_ref_notes = sorted(all_ref_notes, key=lambda x: x[0])
    logger.info(f"  [{track_name}] Ground truth: {len(all_ref_notes)} bass notes")

    if len(all_ref_notes) == 0:
        logger.info(f"  [{track_name}] No bass notes in ground truth, skipping")
        return None

    # Determine audio input: Demucs-separated or raw mix
    if use_demucs:
        demucs_dir = os.path.join(cache_dir, "demucs", track_name)
        demucs_bass = os.path.join(demucs_dir, "bass.wav")
        if not os.path.exists(demucs_bass):
            stem_paths = run_demucs_separation(mix_path, demucs_dir, device)
            if "bass" not in stem_paths:
                logger.warning(f"  [{track_name}] Demucs produced no bass stem")
                return None
        audio_path = demucs_bass
        logger.info(f"  [{track_name}] Using Demucs-separated bass")
    else:
        audio_path = mix_path

    # Inference
    logger.info(f"  [{track_name}] Running bass inference...")
    t0 = time.time()
    onset_probs, frame_probs = bass_inference(bass_model, audio_path, device)
    inference_time = time.time() - t0
    logger.info(f"  [{track_name}] Inference took {inference_time:.1f}s")

    est_notes = extract_bass_notes_from_predictions(
        onset_probs, frame_probs,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
    )
    logger.info(f"  [{track_name}] Predicted: {len(est_notes)} bass notes")

    metrics = evaluate_bass_track(est_notes, all_ref_notes)
    metrics["track"] = track_name
    metrics["inference_time"] = inference_time

    logger.info(
        f"  [{track_name}] P={metrics['precision']:.3f} "
        f"R={metrics['recall']:.3f} F1={metrics['f1']:.3f}"
    )
    return metrics


def process_drum_track(
    track_name: str,
    drum_model,
    cache_dir: str,
    device: str,
    num_classes: int,
    class_names: List[str],
    gm_to_class: Dict[int, int],
    threshold: float = 0.3,
    split: str = "test",
    is_v22: bool = False,
    use_demucs: bool = False,
) -> Optional[Dict]:
    """Download data, run inference, and evaluate one track for drums.

    If use_demucs=True, runs Demucs on mix.flac first (end-to-end pipeline,
    comparable to MT3). Otherwise uses mix.flac directly (upper bound).
    """
    logger.info(f"  [{track_name}] Downloading metadata...")

    meta_path = download_track_file(track_name, "metadata.yaml", cache_dir, split)
    if not meta_path:
        logger.warning(f"  [{track_name}] No metadata found, skipping")
        return None

    metadata = parse_metadata(meta_path)
    drum_stems = find_drum_stems(metadata)
    if not drum_stems:
        logger.info(f"  [{track_name}] No drum stems found, skipping")
        return None

    logger.info(
        f"  [{track_name}] Found {len(drum_stems)} drum stem(s): {drum_stems}"
    )

    mix_path = download_track_file(track_name, "mix.flac", cache_dir, split)
    if not mix_path:
        logger.warning(f"  [{track_name}] No mix.flac found, skipping")
        return None

    # Collect ground truth from all drum MIDI stems
    all_ref_onsets: Dict[int, List[float]] = {}
    for stem_name in drum_stems:
        midi_path = download_track_file(
            track_name, f"MIDI/{stem_name}.mid", cache_dir, split,
        )
        if midi_path is None:
            logger.warning(f"  [{track_name}] MIDI for {stem_name} not found")
            continue
        ref_onsets = extract_drum_gt_from_midi(midi_path)
        for gm_pitch, onsets in ref_onsets.items():
            if gm_pitch not in all_ref_onsets:
                all_ref_onsets[gm_pitch] = []
            all_ref_onsets[gm_pitch].extend(onsets.tolist())

    ref_onsets_gm: Dict[int, np.ndarray] = {}
    total_ref = 0
    for gm_pitch in all_ref_onsets:
        ref_onsets_gm[gm_pitch] = np.array(sorted(all_ref_onsets[gm_pitch]))
        total_ref += len(ref_onsets_gm[gm_pitch])

    logger.info(
        f"  [{track_name}] Ground truth: {total_ref} drum onsets "
        f"across {len(ref_onsets_gm)} GM pitches"
    )

    if total_ref == 0:
        logger.info(f"  [{track_name}] No drum onsets in ground truth, skipping")
        return None

    # Determine audio input: Demucs-separated or raw mix
    if use_demucs:
        demucs_dir = os.path.join(cache_dir, "demucs", track_name)
        demucs_drums = os.path.join(demucs_dir, "drums.wav")
        if not os.path.exists(demucs_drums):
            stem_paths = run_demucs_separation(mix_path, demucs_dir, device)
            if "drums" not in stem_paths:
                logger.warning(f"  [{track_name}] Demucs produced no drums stem")
                return None
        audio_path = demucs_drums
        logger.info(f"  [{track_name}] Using Demucs-separated drums")
    else:
        audio_path = mix_path

    # Inference
    logger.info(f"  [{track_name}] Running drum inference...")
    t0 = time.time()

    if is_v22:
        onset_probs = drum_inference_v22(drum_model, audio_path, device)
    else:
        onset_probs = drum_inference_9class(drum_model, audio_path, device)

    # WavLM and BEATs both produce ~50 fps (16000 / 320)
    fps = 50.0

    inference_time = time.time() - t0
    logger.info(
        f"  [{track_name}] Inference took {inference_time:.1f}s, "
        f"onset_probs shape: {onset_probs.shape}"
    )

    est_onsets = extract_drum_onsets_from_predictions(
        onset_probs,
        num_classes=num_classes,
        threshold=threshold,
        fps=fps,
    )

    total_est = sum(len(v) for v in est_onsets.values())
    logger.info(f"  [{track_name}] Predicted: {total_est} drum onsets")

    metrics = evaluate_drum_track(
        est_onsets, ref_onsets_gm, gm_to_class, class_names, num_classes,
    )
    metrics["track"] = track_name
    metrics["inference_time"] = inference_time

    logger.info(f"  [{track_name}] Macro F1={metrics['f1_macro']:.3f}")
    return metrics


# ============================================================
# Aggregation & Reporting
# ============================================================

def aggregate_bass_results(track_results: List[Dict]) -> Dict:
    """Aggregate per-track bass results into summary statistics."""
    if not track_results:
        return {}

    precisions = [r["precision"] for r in track_results]
    recalls = [r["recall"] for r in track_results]
    f1s = [r["f1"] for r in track_results]
    n_refs = [r["n_ref"] for r in track_results]
    n_ests = [r["n_est"] for r in track_results]

    return {
        "n_tracks": len(track_results),
        "mean_precision": float(np.mean(precisions)),
        "mean_recall": float(np.mean(recalls)),
        "mean_f1": float(np.mean(f1s)),
        "std_f1": float(np.std(f1s)),
        "median_f1": float(np.median(f1s)),
        "total_ref_notes": int(sum(n_refs)),
        "total_est_notes": int(sum(n_ests)),
        "per_track": track_results,
    }


def aggregate_drum_results(
    track_results: List[Dict], class_names: List[str],
) -> Dict:
    """Aggregate per-track drum results into summary statistics."""
    if not track_results:
        return {}

    macro_f1s = [r["f1_macro"] for r in track_results]

    per_class_agg = {}
    for cls_name in class_names:
        key = f"f1_{cls_name}"
        vals = [
            r[key] for r in track_results
            if key in r and not np.isnan(r.get(key, float("nan")))
        ]
        if vals:
            per_class_agg[cls_name] = {
                "mean_f1": float(np.mean(vals)),
                "std_f1": float(np.std(vals)),
                "n_tracks_with_class": len(vals),
            }
        else:
            per_class_agg[cls_name] = {
                "mean_f1": 0.0,
                "std_f1": 0.0,
                "n_tracks_with_class": 0,
            }

    return {
        "n_tracks": len(track_results),
        "mean_macro_f1": float(np.mean(macro_f1s)),
        "std_macro_f1": float(np.std(macro_f1s)),
        "median_macro_f1": float(np.median(macro_f1s)),
        "per_class": per_class_agg,
        "per_track": track_results,
    }


def print_bass_results(agg: Dict):
    """Print bass evaluation results table to stdout."""
    if not agg:
        print("\nNo bass results to report.")
        return

    print("\n" + "=" * 70)
    print("BASS TRANSCRIPTION EVALUATION (Slakh2100 test set)")
    print("=" * 70)
    print(f"  Tracks evaluated:   {agg['n_tracks']}")
    print(f"  Total ref notes:    {agg['total_ref_notes']}")
    print(f"  Total est notes:    {agg['total_est_notes']}")
    print("-" * 70)
    print(f"  {'Metric':<25} {'Value':>10}")
    print("-" * 70)
    print(f"  {'Mean Precision':<25} {agg['mean_precision']:>10.4f}")
    print(f"  {'Mean Recall':<25} {agg['mean_recall']:>10.4f}")
    print(f"  {'Mean F1':<25} {agg['mean_f1']:>10.4f}")
    print(f"  {'Std F1':<25} {agg['std_f1']:>10.4f}")
    print(f"  {'Median F1':<25} {agg['median_f1']:>10.4f}")
    print("-" * 70)
    print(f"  [SOTA Baseline: MT3 Onset F1 = 0.76 on Slakh (end-to-end from mix)]")
    print("=" * 70)

    print(
        f"\n  {'Track':<15} {'P':>8} {'R':>8} {'F1':>8} "
        f"{'#Ref':>6} {'#Est':>6}"
    )
    print("  " + "-" * 55)
    for r in agg["per_track"]:
        print(
            f"  {r['track']:<15} {r['precision']:>8.3f} {r['recall']:>8.3f} "
            f"{r['f1']:>8.3f} {r['n_ref']:>6d} {r['n_est']:>6d}"
        )
    print()


def print_drum_results(agg: Dict, class_names: List[str]):
    """Print drum evaluation results table to stdout."""
    if not agg:
        print("\nNo drum results to report.")
        return

    print("\n" + "=" * 70)
    print("DRUM TRANSCRIPTION EVALUATION (Slakh2100 test set)")
    print("=" * 70)
    print(f"  Tracks evaluated:   {agg['n_tracks']}")
    print(f"  Classes:            {len(class_names)} ({', '.join(class_names)})")
    print("-" * 70)
    print(f"  {'Class':<20} {'Mean F1':>10} {'Std':>8} {'#Tracks':>8}")
    print("-" * 70)
    for cls_name in class_names:
        cls_agg = agg["per_class"].get(cls_name, {})
        mean_f1 = cls_agg.get("mean_f1", 0.0)
        std_f1 = cls_agg.get("std_f1", 0.0)
        n_tracks = cls_agg.get("n_tracks_with_class", 0)
        print(f"  {cls_name:<20} {mean_f1:>10.4f} {std_f1:>8.4f} {n_tracks:>8d}")
    print("-" * 70)
    print(
        f"  {'MACRO AVERAGE':<20} {agg['mean_macro_f1']:>10.4f} "
        f"{agg['std_macro_f1']:>8.4f}"
    )
    print("-" * 70)
    print(f"  [SOTA Baseline: MT3 Onset F1 = 0.76 on Slakh (end-to-end from mix)]")
    print("=" * 70)

    print(f"\n  {'Track':<15} {'Macro F1':>10}")
    print("  " + "-" * 28)
    for r in agg["per_track"]:
        print(f"  {r['track']:<15} {r['f1_macro']:>10.3f}")
    print()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate bass/drum transcription on Slakh2100 test set",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate_slakh.py --instrument both --max_tracks 10 --output eval_results.json
  python evaluate_slakh.py --instrument bass --weights path/to/bass_v2.pth
  python evaluate_slakh.py --instrument drum --drum_checkpoint path/to/ckpt_best.pt
        """,
    )
    parser.add_argument(
        "--instrument", type=str, default="both",
        choices=["bass", "drum", "both"],
        help="Which instrument(s) to evaluate (default: both)",
    )
    parser.add_argument(
        "--max_tracks", type=int, default=None,
        help="Max number of tracks to evaluate (default: all)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Save detailed results to JSON file",
    )
    parser.add_argument(
        "--cache_dir", type=str,
        default=os.path.expanduser("~/.cache/slakh_eval"),
        help="Directory to cache downloaded Slakh files "
             "(default: ~/.cache/slakh_eval)",
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["train", "validation", "test"],
        help="Slakh split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device to use (default: auto-detect cpu/cuda/mps)",
    )

    # Bass-specific args
    parser.add_argument(
        "--weights", type=str, default=None,
        help="Path to bass model weights "
             "(default: ../../prod/weights/bass_v2.pth)",
    )
    parser.add_argument(
        "--bass_onset_threshold", type=float, default=0.3,
        help="Bass onset detection threshold (default: 0.3)",
    )
    parser.add_argument(
        "--bass_frame_threshold", type=float, default=0.3,
        help="Bass frame detection threshold (default: 0.3)",
    )

    # Drum-specific args
    parser.add_argument(
        "--drum_weights", type=str, default=None,
        help="Path to 9-class drum model weights "
             "(default: ../../prod/weights/drums.safetensors)",
    )
    parser.add_argument(
        "--drum_checkpoint", type=str, default=None,
        help="Path to v2.2 BEATs-based 5-class drum checkpoint "
             "(overrides --drum_weights)",
    )
    parser.add_argument(
        "--drum_threshold", type=float, default=0.3,
        help="Drum onset detection threshold (default: 0.3)",
    )

    # Demucs pipeline mode
    parser.add_argument(
        "--use_demucs", action="store_true",
        help="Run full pipeline: Demucs on mix.flac → transcribe separated stems. "
             "This gives end-to-end numbers comparable to MT3. "
             "Without this flag, evaluates on clean Slakh stems (upper bound).",
    )

    args = parser.parse_args()

    # ---- Determine device ----
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    logger.info(f"Device: {device}")
    logger.info(f"Cache directory: {args.cache_dir}")
    os.makedirs(args.cache_dir, exist_ok=True)

    # ---- Default weight paths ----
    weights_dir = PROD_DIR / "weights"

    if args.weights is None:
        args.weights = str(weights_dir / "bass_v2.pth")
    if args.drum_weights is None:
        args.drum_weights = str(weights_dir / "drums.safetensors")

    # ========== Discover tracks ==========
    logger.info(f"Discovering {args.split} tracks...")
    all_tracks = list_test_tracks(args.cache_dir, split=args.split)

    if not all_tracks:
        logger.error(
            "No tracks found. Check your HuggingFace access "
            "to schismaudio/slakh2100."
        )
        sys.exit(1)

    if args.max_tracks is not None:
        all_tracks = all_tracks[: args.max_tracks]
        logger.info(f"Limiting to {len(all_tracks)} tracks")

    # ========== Bass evaluation ==========
    bass_results = None
    if args.instrument in ("bass", "both"):
        logger.info("=" * 70)
        logger.info("BASS EVALUATION")
        logger.info("=" * 70)

        if not os.path.exists(args.weights):
            logger.error(f"Bass weights not found: {args.weights}")
            if args.instrument == "bass":
                sys.exit(1)
        else:
            bass_model = load_bass_model(args.weights, device)
            bass_track_results = []

            for i, track_name in enumerate(all_tracks):
                logger.info(
                    f"Bass track {i + 1}/{len(all_tracks)}: {track_name}"
                )
                try:
                    result = process_bass_track(
                        track_name,
                        bass_model,
                        args.cache_dir,
                        device,
                        onset_threshold=args.bass_onset_threshold,
                        frame_threshold=args.bass_frame_threshold,
                        split=args.split,
                        use_demucs=args.use_demucs,
                    )
                    if result is not None:
                        bass_track_results.append(result)
                except Exception as e:
                    logger.error(f"  [{track_name}] Error: {e}")
                    continue

            bass_results = aggregate_bass_results(bass_track_results)
            print_bass_results(bass_results)

            del bass_model
            if device == "cuda":
                torch.cuda.empty_cache()

    # ========== Drum evaluation ==========
    drum_results = None
    drum_model_loaded = False
    is_v22 = False

    if args.instrument in ("drum", "both"):
        logger.info("=" * 70)
        logger.info("DRUM EVALUATION")
        logger.info("=" * 70)

        is_v22 = args.drum_checkpoint is not None

        if is_v22:
            if not os.path.exists(args.drum_checkpoint):
                logger.error(
                    f"Drum v2.2 checkpoint not found: {args.drum_checkpoint}"
                )
                if args.instrument == "drum":
                    sys.exit(1)
                is_v22 = False
            else:
                drum_model = load_drum_model_v22(args.drum_checkpoint, device)
                num_classes = 5
                class_names = DRUM_5_CLASSES
                gm_to_class = GM_TO_5CLASS
                drum_model_loaded = True

        if not is_v22:
            if not os.path.exists(args.drum_weights):
                logger.error(f"Drum weights not found: {args.drum_weights}")
                if args.instrument == "drum":
                    sys.exit(1)
            else:
                drum_model = load_drum_model_9class(args.drum_weights, device)
                num_classes = 9
                class_names = DRUM_9_CLASSES
                gm_to_class = GM_TO_9CLASS
                drum_model_loaded = True

        if drum_model_loaded:
            drum_track_results = []

            for i, track_name in enumerate(all_tracks):
                logger.info(
                    f"Drum track {i + 1}/{len(all_tracks)}: {track_name}"
                )
                try:
                    result = process_drum_track(
                        track_name,
                        drum_model,
                        args.cache_dir,
                        device,
                        num_classes=num_classes,
                        class_names=class_names,
                        gm_to_class=gm_to_class,
                        threshold=args.drum_threshold,
                        split=args.split,
                        is_v22=is_v22,
                        use_demucs=args.use_demucs,
                    )
                    if result is not None:
                        drum_track_results.append(result)
                except Exception as e:
                    logger.error(f"  [{track_name}] Error: {e}")
                    continue

            drum_results = aggregate_drum_results(
                drum_track_results, class_names,
            )
            print_drum_results(drum_results, class_names)

    # ========== Save results to JSON ==========
    if args.output:
        drum_variant = "v1_wavlm_9class"
        if args.instrument in ("drum", "both") and args.drum_checkpoint:
            drum_variant = "v2.2_beats_5class"

        output_data = {
            "config": {
                "split": args.split,
                "max_tracks": args.max_tracks,
                "device": device,
                "bass_weights": (
                    args.weights
                    if args.instrument in ("bass", "both")
                    else None
                ),
                "drum_weights": (
                    args.drum_checkpoint if is_v22 else args.drum_weights
                ) if args.instrument in ("drum", "both") else None,
                "bass_onset_threshold": args.bass_onset_threshold,
                "bass_frame_threshold": args.bass_frame_threshold,
                "drum_threshold": args.drum_threshold,
                "use_demucs": args.use_demucs,
                "drum_variant": drum_variant,
            },
            "baselines": {
                "MT3_onset_f1_slakh": 0.76,
                "MT3_frame_f1_slakh": 0.79,
                "MT3_onset_offset_f1_slakh": 0.57,
                "MT3_multi_instrument_f1_slakh": 0.62,
            },
        }

        if bass_results:
            output_data["bass"] = bass_results
        if drum_results:
            output_data["drum"] = drum_results

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2, default=str)
        logger.info(f"Results saved to {output_path}")

    # ========== Summary ==========
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    if bass_results:
        print(
            f"  Bass:  Mean F1 = {bass_results['mean_f1']:.4f} "
            f"(P={bass_results['mean_precision']:.4f}, "
            f"R={bass_results['mean_recall']:.4f}) "
            f"over {bass_results['n_tracks']} tracks"
        )
    if drum_results:
        print(
            f"  Drum:  Mean Macro F1 = {drum_results['mean_macro_f1']:.4f} "
            f"over {drum_results['n_tracks']} tracks"
        )
    print(f"  [Reference: MT3 onset F1 = 0.62 on Slakh]")
    print("=" * 70)


if __name__ == "__main__":
    main()
