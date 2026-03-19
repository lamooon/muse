#!/usr/bin/env python3
"""
bass_train_v4_hf.py — Bass Transcription V4 (MERT-330M + HCQT + Transformer)
==============================================================================
Data sources (all isolated bass stems — no mix audio):
  1. lamooon/u3571824-fyp-backup/bass_dataset_v4/slakh_bass/
       — 1572 isolated bass stems from Slakh2100 (138 silent stems excluded)
       — Manifest: ../slakh_bass_manifest_local.json (built by slakh_bass_extract_upload.py)
  2. lamooon/u3571824-fyp-backup/bass_dataset_v4/IDMT/
       — 17 isolated bass tracks, note-level XML annotations
  3. lamooon/u3571824-fyp-backup/bass_dataset_v4/augmented/
       — 45 FL Studio stems (Scarbee MM, cello, synth bass × 15 Slakh tracks)

Domain adaptation (synthetic → real):
  On-the-fly acoustic augmentation bridges the gap between dry synthesized
  Slakh stems and real band recordings. Four stochastic transforms:
    1. Reverb   — synthetic RIR convolution (RT60 ∈ [0.2, 1.5]s)
    2. Noise    — additive Gaussian noise   (SNR ∈ [20, 50] dB)
    3. EQ       — random parametric biquad  (1–3 bands, ±6 dB)
    4. Compress — dynamic range compression (ratio ∈ [2, 8])
  Disabled for validation. Disable with --no_acoustic_aug.

CPU / GPU split:
  Login node (CPU): run slakh_bass_extract_upload.py to upload data to HF.
  GPU job (sbatch):  this script — reads from HF cache, trains model.
  Both can run simultaneously: GPU training skips files not yet uploaded
  (hf_hub_download raises exception → returns zero batch, training continues).

Usage:
    # Standard (reads manifest from ../slakh_bass_manifest_local.json)
    python bass_train_v4_hf.py

    # Use local Slakh directory (backward compatible)
    python bass_train_v4_hf.py --slakh_root /path/to/slakh2100_flac_redux

    # Force rebuild manifest from HF listing
    python bass_train_v4_hf.py --rebuild_manifest
"""

import os
import sys
import re
import glob
import json
import math
import time
import random
import argparse
import logging
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any

import numpy as np

# ============================================================
# NumPy compatibility patch (CRITICAL)
# ============================================================
if not hasattr(np, "int"):
    np.int = int

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import librosa
import pretty_midi
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score
from huggingface_hub import hf_hub_download, list_repo_tree

warnings.filterwarnings("ignore")

# ============================================================
# HuggingFace repos
# ============================================================
BACKUP_REPO = "lamooon/u3571824-fyp-backup"   # all bass data: slakh_bass/, IDMT/, augmented/

# Manifest JSON produced by slakh_bass_extract_upload.py — lives one level up from training_scripts/
_SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
MANIFEST_JSON = os.path.join(_SCRIPT_DIR, "..", "slakh_bass_manifest_local.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class Config:
    """Training configuration — V4 (MERT-330M + HCQT + Transformer)."""

    # Audio
    SAMPLE_RATE: int = 16000          # For MERT input
    HCQT_SR: int = 22050             # For HCQT computation
    HOP_LENGTH: int = 256            # ~86 fps at 22050 Hz
    SLAKH_SR: int = 44100            # Native Slakh sample rate

    # HCQT
    FMIN: float = 41.2               # E1
    BINS_PER_OCTAVE: int = 12
    N_OCTAVES: int = 6
    N_BINS: int = 72                 # N_OCTAVES * BINS_PER_OCTAVE
    HARMONICS: Tuple[int, ...] = (1, 2, 3)

    # MIDI range
    MIDI_LOW: int = 28               # E1
    MIDI_HIGH: int = 67              # G4
    N_MIDI_BINS: int = 40            # MIDI_HIGH - MIDI_LOW + 1

    # Model
    HIDDEN_DIM: int = 768
    N_TRANSFORMER_LAYERS: int = 6
    N_HEADS: int = 8
    DROPOUT: float = 0.1
    USE_HCQT: bool = True
    MERT_MODEL_ID: str = "m-a-p/MERT-v1-330M"

    # Training
    SEQUENCE_LENGTH: int = 400       # frames (~4.6s at 86 fps)
    BATCH_SIZE: int = 4
    EPOCHS: int = 30
    LEARNING_RATE: float = 3e-4
    WEIGHT_DECAY: float = 1e-4
    WARMUP_STEPS: int = 500
    POS_WEIGHT: float = 5.0
    GRAD_CLIP: float = 1.0
    PATIENCE: int = 7
    USE_AMP: bool = True
    GRAD_ACCUM: int = 4
    NUM_WORKERS: int = 4

    # Chunk duration in seconds for loading audio
    CHUNK_DURATION: float = 5.0

    # Data — local
    SLAKH_ROOT: str = ""
    TRAIN_SPLITS: Tuple[str, ...] = ("train",)
    VAL_SPLITS: Tuple[str, ...] = ("validation",)
    TEST_SPLITS: Tuple[str, ...] = ("test",)

    # Data — HuggingFace (Slakh source)
    HF_REPO: str = "DreamyWanderer/Slakh2100-FLAC-Redux-Reduced"
    HF_CACHE_DIR: Optional[str] = None

    # Additional data sources (always enabled when HF mode)
    USE_IDMT: bool = True
    USE_AUGMENTED: bool = True

    # Acoustic augmentation — domain adaptation (synthetic → real)
    USE_ACOUSTIC_AUG: bool = True
    AUG_PROB: float = 0.8           # P(any augmentation applied to a sample)

    # Output
    OUTPUT_DIR: str = "./output_bass_v4"
    SEED: int = 42

    @property
    def MANIFEST_PATH(self) -> str:
        return os.path.join(self.OUTPUT_DIR, "slakh_bass_manifest.json")

    @property
    def DEVICE(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. MANIFEST BUILDING (HuggingFace)
# ============================================================

def build_manifest(
    repo_id: str,
    splits: Tuple[str, ...],
    output_dir: str,
    cache_dir: Optional[str] = None,
    force_rebuild: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build manifest of isolated bass stems from lamooon/u3571824-fyp-backup.

    Primary source: ../slakh_bass_manifest_local.json (built by slakh_bass_extract_upload.py).
    Each entry points to an isolated bass.flac + bass.mid in the backup repo.

    Falls back to listing the HF backup repo directory if the JSON is missing.
    """
    # ── Try reading pre-built JSON manifest first ────────────────────────────
    if os.path.exists(MANIFEST_JSON) and not force_rebuild:
        logger.info(f"Loading Slakh bass manifest: {MANIFEST_JSON}")
        with open(MANIFEST_JSON) as f:
            entries = json.load(f)

        manifest = []
        for e in entries:
            if e["split"] not in splits:
                continue
            manifest.append({
                "repo_id": BACKUP_REPO,
                "split": e["split"],
                "track": e["track"],
                "stem_id": e["stem_id"],
                "audio_path": e["hf_audio"],   # bass_dataset_v4/slakh_bass/{split}/{track}/bass.flac
                "midi_path": e["hf_midi"],     # bass_dataset_v4/slakh_bass/{split}/{track}/bass.mid
                "duration_estimate": 120.0,
            })

        logger.info(f"Manifest: {len(manifest)} isolated bass stems (splits={splits})")
        return manifest

    # ── Fallback: list backup repo to find uploaded tracks ───────────────────
    logger.info(f"Manifest JSON not found at {MANIFEST_JSON}. Scanning HF backup repo...")
    manifest = []
    for split in splits:
        prefix = f"bass_dataset_v4/slakh_bass/{split}"
        try:
            entries = list(list_repo_tree(
                BACKUP_REPO, path_in_repo=prefix, repo_type="dataset", recursive=False,
            ))
        except Exception as e:
            logger.warning(f"Cannot list {prefix}: {e}")
            continue

        for entry in entries:
            path = entry.path if hasattr(entry, "path") else str(entry)
            track = path.split("/")[-1]
            if not track.startswith("Track"):
                continue
            manifest.append({
                "repo_id": BACKUP_REPO,
                "split": split,
                "track": track,
                "stem_id": "bass",
                "audio_path": f"{prefix}/{track}/bass.flac",
                "midi_path": f"{prefix}/{track}/bass.mid",
                "duration_estimate": 120.0,
            })

        logger.info(f"  {split}: {sum(1 for m in manifest if m['split'] == split)} tracks")

    return manifest


# ============================================================
# 3. LOCAL STEM FINDER (backward compatibility)
# ============================================================

def _find_bass_stems_local(
    slakh_root: str,
    splits: Tuple[str, ...],
) -> List[Dict[str, Any]]:
    """
    Walk local Slakh directories to find bass stems.
    Returns manifest-compatible dicts with local file paths.
    """
    manifest = []

    for split in splits:
        split_dir = os.path.join(slakh_root, split)
        if not os.path.isdir(split_dir):
            logger.warning(f"Split directory not found: {split_dir}")
            continue

        for track_dir in sorted(glob.glob(os.path.join(split_dir, "Track*"))):
            track_name = os.path.basename(track_dir)
            meta_path = os.path.join(track_dir, "metadata.yaml")

            if not os.path.exists(meta_path):
                continue

            try:
                with open(meta_path, "r") as f:
                    metadata = yaml.safe_load(f)
            except Exception as e:
                logger.warning(f"Error reading metadata for {track_name}: {e}")
                continue

            if "stems" not in metadata:
                continue

            for stem_name, stem_data in metadata["stems"].items():
                inst_class = stem_data.get("inst_class", "").lower()
                program_num = stem_data.get("program_num", -1)

                is_bass = (
                    inst_class == "bass"
                    or (isinstance(program_num, int) and 32 <= program_num <= 39)
                )
                if not is_bass:
                    continue

                audio_path = os.path.join(track_dir, "stems", f"{stem_name}.flac")
                midi_path = os.path.join(track_dir, "MIDI", f"{stem_name}.mid")

                if not os.path.exists(audio_path) or not os.path.exists(midi_path):
                    continue

                # Get duration from audio file
                try:
                    info = sf.info(audio_path)
                    duration = info.duration
                except Exception:
                    duration = 120.0

                manifest.append({
                    "repo_id": "local",
                    "split": split,
                    "track": track_name,
                    "stem_id": stem_name,
                    "audio_path": audio_path,
                    "midi_path": midi_path,
                    "duration_estimate": duration,
                })

        split_count = sum(1 for m in manifest if m["split"] == split)
        logger.info(f"Local {split}: {split_count} bass stems found")

    return manifest


# ============================================================
# 3b. IDMT MANIFEST (isolated bass, note-level XML annotations)
# ============================================================

def _build_idmt_manifest(cache_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Build manifest for IDMT-SMT-BASS from HF backup.
    Each entry pairs an isolated bass WAV with its XML annotation.
    """
    manifest = []
    try:
        entries = list(list_repo_tree(
            BACKUP_REPO,
            path_in_repo="bass_dataset_v4/IDMT/annotation",
            repo_type="dataset",
            recursive=False,
        ))
    except Exception as e:
        logger.warning(f"Could not list IDMT annotations: {e}")
        return manifest

    for entry in entries:
        path = entry.path if hasattr(entry, "path") else str(entry)
        if not path.endswith(".xml"):
            continue
        basename = os.path.basename(path).replace(".xml", "")
        audio_path = f"bass_dataset_v4/IDMT/audio/{basename}.wav"
        manifest.append({
            "repo_id": BACKUP_REPO,
            "split": "train",
            "track": basename,
            "stem_id": "idmt",
            "audio_path": audio_path,
            "midi_path": path,
            "annotation_type": "idmt_xml",
            "duration_estimate": 30.0,
        })

    logger.info(f"IDMT manifest: {len(manifest)} tracks")
    return manifest


# ============================================================
# 3c. AUGMENTED MANIFEST (FL Studio stems + Slakh MIDI)
# ============================================================

def _build_augmented_manifest(cache_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Build manifest for FL Studio augmented stems from HF backup.
    Audio: bass_dataset_v4/augmented/{N} - {Instrument}.wav
    MIDI:  bass_dataset_v4/slakh_bass/train/Track{N:05d}/bass.mid
           (isolated bass MIDI, same source as Slakh training data — tracks 1-15)
    Instruments: Scarbee MM, cello (treated as bass), synthetic bass.
    """
    manifest = []
    try:
        entries = list(list_repo_tree(
            BACKUP_REPO,
            path_in_repo="bass_dataset_v4/augmented",
            repo_type="dataset",
            recursive=False,
        ))
    except Exception as e:
        logger.warning(f"Could not list augmented files: {e}")
        return manifest

    seen_tracks: set = set()

    for entry in entries:
        path = entry.path if hasattr(entry, "path") else str(entry)
        if not path.endswith(".wav"):
            continue
        fname = os.path.basename(path)
        m = re.match(r"^(\d+)\s*[-\u2013]", fname)
        if not m:
            continue
        n = int(m.group(1))
        track_name = f"Track{n:05d}"

        # MIDI comes from the uploaded isolated bass stem (same backup repo)
        midi_hf = f"bass_dataset_v4/slakh_bass/train/{track_name}/bass.mid"

        if track_name not in seen_tracks:
            seen_tracks.add(track_name)

        manifest.append({
            "repo_id": BACKUP_REPO,
            "split": "train",
            "track": track_name,
            "stem_id": "augmented",
            "audio_path": path,
            "midi_path": midi_hf,
            "midi_repo_id": BACKUP_REPO,   # same repo, isolated bass MIDI
            "duration_estimate": 120.0,
        })

    logger.info(f"Augmented manifest: {len(manifest)} stems (tracks: {sorted(seen_tracks)})")
    return manifest


# ============================================================
# 4. HCQT COMPUTATION
# ============================================================

def compute_hcqt(
    waveform: np.ndarray,
    sr: int = 22050,
    hop_length: int = 256,
    harmonics: Tuple[int, ...] = (1, 2, 3),
    fmin: float = 41.2,
    n_bins: int = 72,
    bins_per_octave: int = 12,
) -> np.ndarray:
    """
    Compute Harmonic CQT (HCQT).

    Returns: [H, T, F] log-magnitude HCQT
    """
    hcqt = []
    for h in harmonics:
        cqt = librosa.cqt(
            y=waveform,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin * h,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
        )
        hcqt.append(np.abs(cqt))

    hcqt = np.log(np.stack(hcqt) + 1e-9)  # [H, F, T]
    hcqt = np.transpose(hcqt, (0, 2, 1))  # [H, T, F]
    return hcqt


# ============================================================
# 5a. ACOUSTIC AUGMENTATION — Synthetic → Real Domain Adaptation
# ============================================================
#
# Slakh2100 bass stems are dry synthesized MIDI renders. Real band music
# has room reverb, amp coloring, mic bleed, and noise. We bridge this
# domain gap with on-the-fly stochastic acoustic augmentation.
#
# ── Formulas ──────────────────────────────────────────────────
#
# 1. REVERB via synthetic Room Impulse Response (RIR):
#    h[n] = w[n] · exp(−α · n / fs)        w ~ N(0,1)
#    α = 6.91 / RT60                        (RT60 = reverb time in seconds)
#    y_wet[n] = (x ∗ h)[n]                  (linear convolution)
#    y[n] = (1 − β) · x[n] + β · y_wet[n]  (wet/dry mix, β ∈ [0.1, 0.5])
#
# 2. ADDITIVE NOISE:
#    γ = RMS(x) / 10^(SNR_dB / 20)          (noise gain from target SNR)
#    y[n] = x[n] + γ · ε[n]                 ε ~ N(0,1)
#
# 3. PARAMETRIC EQ (peaking biquad filter):
#    H(z) = (b0 + b1·z⁻¹ + b2·z⁻²) / (1 + a1·z⁻¹ + a2·z⁻²)
#    A  = 10^(G/40),  ω0 = 2π·f0/fs,  α_bq = sin(ω0) / (2Q)
#    b0 = 1 + α_bq·A,  b1 = −2cos(ω0),  b2 = 1 − α_bq·A
#    a0 = 1 + α_bq/A,  a1 = −2cos(ω0),  a2 = 1 − α_bq/A
#    Coefficients normalized by a0. Applied 1–3 times with random f0, G, Q.
#
# 4. DYNAMIC RANGE COMPRESSION (soft-knee, sample-level):
#    x_dB = 20·log10(|x| + ε)
#    y_dB = { x_dB                              if x_dB < T
#           { T + (x_dB − T) / R                if x_dB ≥ T
#    y[n] = sign(x[n]) · 10^(y_dB / 20)
#    with T ∈ [−30, −10] dB, R ∈ [2, 8]
#
# ─────────────────────────────────────────────────────────────

class AcousticAugmentor:
    """
    On-the-fly acoustic augmentation for synthetic → real domain adaptation.
    Applied to raw waveform before feature extraction (HCQT / MERT).
    """

    def __init__(self, sr: int = 44100, p: float = 0.8):
        self.sr = sr
        self.p = p  # overall probability of applying augmentation

    def __call__(self, audio: np.ndarray, sr: int) -> np.ndarray:
        if random.random() > self.p:
            return audio

        self.sr = sr

        if random.random() < 0.5:
            audio = self.add_reverb(audio)
        if random.random() < 0.4:
            audio = self.add_noise(audio)
        if random.random() < 0.4:
            audio = self.apply_eq(audio)
        if random.random() < 0.3:
            audio = self.apply_compression(audio)

        # Prevent clipping
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio = audio / peak

        return audio

    def add_reverb(
        self, audio: np.ndarray,
        rt60_range: Tuple[float, float] = (0.2, 1.5),
        wet_range: Tuple[float, float] = (0.1, 0.5),
    ) -> np.ndarray:
        """
        Convolve with synthetic RIR.
        h[n] = w[n] · exp(−α·n/fs),  α = 6.91/RT60
        y = (1−β)·x + β·(x∗h)
        """
        from scipy.signal import fftconvolve

        rt60 = random.uniform(*rt60_range)
        wet = random.uniform(*wet_range)

        alpha = 6.91 / rt60
        ir_len = int(rt60 * self.sr)
        n = np.arange(ir_len, dtype=np.float32)
        h = np.random.randn(ir_len).astype(np.float32) * np.exp(-alpha * n / self.sr)
        h /= np.sqrt(np.sum(h ** 2) + 1e-8)

        wet_signal = fftconvolve(audio, h, mode="same")
        return (1 - wet) * audio + wet * wet_signal

    def add_noise(
        self, audio: np.ndarray,
        snr_range: Tuple[float, float] = (20.0, 50.0),
    ) -> np.ndarray:
        """
        Additive Gaussian noise at random SNR.
        γ = RMS(x) / 10^(SNR/20),  y = x + γ·ε
        """
        snr_db = random.uniform(*snr_range)
        rms = np.sqrt(np.mean(audio ** 2) + 1e-8)
        noise_gain = rms / (10 ** (snr_db / 20))
        noise = np.random.randn(len(audio)).astype(audio.dtype) * noise_gain
        return audio + noise

    def apply_eq(self, audio: np.ndarray) -> np.ndarray:
        """
        Random parametric EQ: 1–3 peaking biquad bands.
        Each band: random f0 ∈ [60, 4000] Hz, G ∈ [−6, +6] dB, Q ∈ [0.5, 4.0].
        """
        from scipy.signal import sosfilt

        n_bands = random.randint(1, 3)
        for _ in range(n_bands):
            f0 = random.uniform(60, 4000)
            gain_db = random.uniform(-6, 6)
            Q = random.uniform(0.5, 4.0)

            A = 10 ** (gain_db / 40)
            w0 = 2 * np.pi * f0 / self.sr
            alpha_bq = np.sin(w0) / (2 * Q)

            b0 = 1 + alpha_bq * A
            b1 = -2 * np.cos(w0)
            b2 = 1 - alpha_bq * A
            a0 = 1 + alpha_bq / A
            a1 = -2 * np.cos(w0)
            a2 = 1 - alpha_bq / A

            sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
            audio = sosfilt(sos, audio).astype(audio.dtype)

        return audio

    def apply_compression(
        self, audio: np.ndarray,
        threshold_range: Tuple[float, float] = (-30.0, -10.0),
        ratio_range: Tuple[float, float] = (2.0, 8.0),
    ) -> np.ndarray:
        """
        Soft dynamic range compression.
        x_dB = 20·log10(|x|+ε)
        y_dB = T + (x_dB − T) / R   for x_dB ≥ T
        """
        threshold = random.uniform(*threshold_range)
        ratio = random.uniform(*ratio_range)

        x_abs = np.abs(audio) + 1e-8
        x_db = 20 * np.log10(x_abs)

        above = x_db > threshold
        y_db = x_db.copy()
        y_db[above] = threshold + (x_db[above] - threshold) / ratio

        gain_db = y_db - x_db
        gain_linear = 10 ** (gain_db / 20)
        return audio * gain_linear


# ============================================================
# 5b. DATASET
# ============================================================

class BassChunkDataset(Dataset):
    """
    Dataset that loads bass stem audio and MIDI from either local paths
    or HuggingFace hub. Each __getitem__ returns a random chunk of
    SEQUENCE_LENGTH frames.
    """

    def __init__(
        self,
        manifest: List[Dict[str, Any]],
        config: Config,
        is_validation: bool = False,
    ):
        self.manifest = manifest
        self.config = config
        self.is_validation = is_validation

        # Acoustic augmentor (training only)
        if not is_validation and config.USE_ACOUSTIC_AUG:
            self.augmentor = AcousticAugmentor(p=config.AUG_PROB)
        else:
            self.augmentor = None

        # Filter out very short stems
        self.entries = [
            m for m in manifest
            if m["duration_estimate"] > config.CHUNK_DURATION
        ]

        if len(self.entries) < len(manifest):
            logger.info(
                f"Filtered {len(manifest) - len(self.entries)} short stems "
                f"(< {config.CHUNK_DURATION}s). Remaining: {len(self.entries)}"
            )

        logger.info(
            f"{'Validation' if is_validation else 'Training'} dataset: "
            f"{len(self.entries)} bass stems"
        )

    def __len__(self) -> int:
        return len(self.entries)

    def _load_audio_and_midi(
        self, entry: Dict[str, Any]
    ) -> Tuple[np.ndarray, pretty_midi.PrettyMIDI, int]:
        """
        Load audio waveform and MIDI from either local path or HF hub.

        Returns: (waveform_mono, pretty_midi_obj, sample_rate)
        """
        if entry["repo_id"] == "local":
            audio_path = entry["audio_path"]
            midi_path = entry["midi_path"]
        else:
            audio_path = hf_hub_download(
                repo_id=entry["repo_id"],
                filename=entry["audio_path"],
                repo_type="dataset",
                cache_dir=self.config.HF_CACHE_DIR,
            )
            # MIDI may come from a different repo (e.g. augmented stems use DreamyWanderer)
            midi_repo = entry.get("midi_repo_id", entry["repo_id"])
            midi_path = hf_hub_download(
                repo_id=midi_repo,
                filename=entry["midi_path"],
                repo_type="dataset",
                cache_dir=self.config.HF_CACHE_DIR,
            )

        # Read audio
        audio, sr = sf.read(audio_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Load annotations based on type
        annotation_type = entry.get("annotation_type", "midi")

        if annotation_type == "idmt_xml":
            # IDMT-SMT-BASS: note-level XML with <pitch>, <onsetSec>, <offsetSec>
            tree = ET.parse(midi_path)
            midi = pretty_midi.PrettyMIDI()
            inst = pretty_midi.Instrument(program=34)  # Electric Bass (finger)
            for note_elem in tree.findall(".//Note"):
                try:
                    pitch = int(note_elem.find("pitch").text)
                    onset = float(note_elem.find("onsetSec").text)
                    offset = float(note_elem.find("offsetSec").text)
                    offset = max(offset, onset + 0.05)  # guard zero-length notes
                    inst.notes.append(
                        pretty_midi.Note(velocity=80, pitch=pitch, start=onset, end=offset)
                    )
                except Exception:
                    continue
            midi.instruments.append(inst)
        else:
            # Standard MIDI — isolated bass stem, use as-is
            midi = pretty_midi.PrettyMIDI(midi_path)

        return audio, midi, sr

    def __getitem__(self, idx: int):
        entry = self.entries[idx]

        try:
            audio, midi, sr = self._load_audio_and_midi(entry)

            # ---- Acoustic augmentation (training only) ----
            if self.augmentor is not None:
                audio = self.augmentor(audio, sr)

            # ---- Resample for HCQT (22050 Hz) ----
            if sr != self.config.HCQT_SR:
                audio_22k = librosa.resample(
                    audio, orig_sr=sr, target_sr=self.config.HCQT_SR
                )
            else:
                audio_22k = audio

            # ---- Resample for MERT (16000 Hz) ----
            if sr != self.config.SAMPLE_RATE:
                audio_16k = librosa.resample(
                    audio, orig_sr=sr, target_sr=self.config.SAMPLE_RATE
                )
            else:
                audio_16k = audio

            # ---- Compute HCQT ----
            hcqt = compute_hcqt(
                audio_22k,
                sr=self.config.HCQT_SR,
                hop_length=self.config.HOP_LENGTH,
                harmonics=self.config.HARMONICS,
                fmin=self.config.FMIN,
                n_bins=self.config.N_BINS,
                bins_per_octave=self.config.BINS_PER_OCTAVE,
            )  # [H, T, F]

            T = hcqt.shape[1]  # number of frames

            # ---- Compute frame labels from MIDI ----
            fps = self.config.HCQT_SR / self.config.HOP_LENGTH  # ~86 fps
            n_midi_bins = self.config.N_MIDI_BINS
            midi_low = self.config.MIDI_LOW
            midi_high = self.config.MIDI_HIGH

            frame_labels = np.zeros((T, n_midi_bins), dtype=np.float32)
            onset_labels = np.zeros((T, n_midi_bins), dtype=np.float32)

            for instrument in midi.instruments:
                for note in instrument.notes:
                    pitch_idx = note.pitch - midi_low
                    if pitch_idx < 0 or pitch_idx >= n_midi_bins:
                        continue

                    start_frame = int(note.start * fps)
                    end_frame = int(note.end * fps)

                    if start_frame >= T:
                        continue
                    end_frame = min(end_frame, T)

                    frame_labels[start_frame:end_frame, pitch_idx] = 1.0

                    # Onset: mark the start frame
                    if start_frame < T:
                        onset_labels[start_frame, pitch_idx] = 1.0

            # ---- Random chunk (or deterministic for validation) ----
            seq_len = self.config.SEQUENCE_LENGTH

            # Compute corresponding waveform chunk length for MERT
            chunk_duration_s = seq_len / fps
            mert_chunk_samples = int(chunk_duration_s * self.config.SAMPLE_RATE)

            if T > seq_len:
                if self.is_validation:
                    start = 0
                else:
                    start = random.randint(0, T - seq_len)
                end = start + seq_len

                hcqt_chunk = hcqt[:, start:end, :]
                frame_chunk = frame_labels[start:end]
                onset_chunk = onset_labels[start:end]

                # Corresponding waveform chunk for MERT
                wav_start = int(start / fps * self.config.SAMPLE_RATE)
                wav_end = wav_start + mert_chunk_samples
                wav_end = min(wav_end, len(audio_16k))
                wav_chunk = audio_16k[wav_start:wav_end]
            else:
                # Pad if too short
                pad_frames = seq_len - T
                hcqt_chunk = np.pad(hcqt, ((0, 0), (0, pad_frames), (0, 0)))
                frame_chunk = np.pad(frame_labels, ((0, pad_frames), (0, 0)))
                onset_chunk = np.pad(onset_labels, ((0, pad_frames), (0, 0)))
                wav_chunk = audio_16k[:mert_chunk_samples]

            # Pad waveform if needed
            if len(wav_chunk) < mert_chunk_samples:
                wav_chunk = np.pad(
                    wav_chunk, (0, mert_chunk_samples - len(wav_chunk))
                )

            return {
                "waveform": torch.from_numpy(wav_chunk).float(),
                "hcqt": torch.from_numpy(hcqt_chunk).float(),
                "frame_labels": torch.from_numpy(frame_chunk).float(),
                "onset_labels": torch.from_numpy(onset_chunk).float(),
            }

        except Exception as e:
            logger.warning(
                f"Error loading {entry['track']}/{entry['stem_id']}: {e}"
            )
            # Return zeros to keep batch flowing
            seq_len = self.config.SEQUENCE_LENGTH
            fps = self.config.HCQT_SR / self.config.HOP_LENGTH
            mert_samples = int(seq_len / fps * self.config.SAMPLE_RATE)

            return {
                "waveform": torch.zeros(mert_samples),
                "hcqt": torch.zeros(
                    len(self.config.HARMONICS), seq_len, self.config.N_BINS
                ),
                "frame_labels": torch.zeros(seq_len, self.config.N_MIDI_BINS),
                "onset_labels": torch.zeros(seq_len, self.config.N_MIDI_BINS),
            }


# ============================================================
# 6. MODEL ARCHITECTURE — BassTranscriberV4 (MERT-330M)
# ============================================================

class TransformerEncoder(nn.Module):
    """Transformer encoder with learnable positional encoding."""

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pos_encoding = nn.Parameter(
            torch.randn(1, 2048, d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.encoder(x)
        return self.norm(x)


class HCQTEncoder(nn.Module):
    """CNN encoder for HCQT features."""

    def __init__(
        self,
        n_harmonics: int = 3,
        n_bins: int = 72,
        hidden_dim: int = 768,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(n_harmonics, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(256, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((None, 1)),
        )

    def forward(self, hcqt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hcqt: [B, H, T, F]
        Returns:
            [B, T, hidden_dim]
        """
        x = self.conv(hcqt)                   # [B, hidden_dim, T', 1]
        return x.squeeze(-1).transpose(1, 2)   # [B, T', hidden_dim]


class BassTranscriberV4(nn.Module):
    """
    V4 Bass transcription model:
      - MERT-v1-330M for music-aware audio features
      - HCQT branch for explicit harmonic structure
      - Feature fusion + Transformer encoder
      - Dual-head output: onset + frame (frame conditioned on onset)
    """

    def __init__(
        self,
        mert_model_id: str = "m-a-p/MERT-v1-330M",
        hidden_dim: int = 768,
        n_transformer_layers: int = 6,
        n_heads: int = 8,
        dropout: float = 0.1,
        use_hcqt: bool = True,
        n_harmonics: int = 3,
        n_bins: int = 72,
        n_midi_bins: int = 40,
    ):
        super().__init__()

        self.mert_model_id = mert_model_id
        self.hidden_dim = hidden_dim
        self.use_hcqt = use_hcqt
        self.n_midi_bins = n_midi_bins

        # MERT encoder — loaded separately via load_mert()
        self.mert = None

        # Project MERT output to hidden_dim
        # MERT-330M outputs 1024-dim; project to hidden_dim
        self.mert_proj = nn.Sequential(
            nn.Linear(1024, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

        # HCQT branch
        if use_hcqt:
            self.hcqt_encoder = HCQTEncoder(
                n_harmonics=n_harmonics,
                n_bins=n_bins,
                hidden_dim=hidden_dim,
            )

        # Fusion
        fusion_input_dim = hidden_dim * (2 if use_hcqt else 1)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Transformer encoder
        self.transformer = TransformerEncoder(
            d_model=hidden_dim,
            nhead=n_heads,
            num_layers=n_transformer_layers,
            dropout=dropout,
        )

        # Onset head
        self.onset_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_midi_bins),
        )

        # Frame head (conditioned on onset logits)
        self.frame_head = nn.Sequential(
            nn.Linear(hidden_dim + n_midi_bins, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_midi_bins),
        )

    def load_mert(self):
        """Load MERT model from HuggingFace."""
        from transformers import AutoModel
        logger.info(f"Loading MERT: {self.mert_model_id} ...")
        self.mert = AutoModel.from_pretrained(
            self.mert_model_id, trust_remote_code=True
        )
        self.mert.eval()
        for p in self.mert.parameters():
            p.requires_grad = False
        logger.info("MERT loaded and frozen")

    def forward(
        self,
        waveform: torch.Tensor,
        hcqt: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            waveform: [B, T_wav] at 16kHz for MERT
            hcqt:     [B, H, T, F] HCQT features

        Returns:
            onset_logits: [B, T, N_MIDI_BINS]
            frame_logits: [B, T, N_MIDI_BINS]
        """
        if self.mert is None:
            raise RuntimeError("MERT not loaded. Call load_mert() first.")

        # Extract MERT features (frozen, fp32 — MERT conv layers don't support fp16)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            mert_out = self.mert(waveform.float()).last_hidden_state  # [B, T_mert, 1024]
        mert_feat = self.mert_proj(mert_out)  # [B, T_mert, hidden_dim]

        if self.use_hcqt and hcqt is not None:
            T_target = hcqt.shape[2]
            hcqt_feat = self.hcqt_encoder(hcqt)  # [B, T_hcqt, hidden_dim]

            # Align temporal dimensions via interpolation
            if mert_feat.shape[1] != T_target:
                mert_feat = F.interpolate(
                    mert_feat.transpose(1, 2),
                    size=T_target,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)

            if hcqt_feat.shape[1] != T_target:
                hcqt_feat = F.interpolate(
                    hcqt_feat.transpose(1, 2),
                    size=T_target,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)

            x = torch.cat([mert_feat, hcqt_feat], dim=-1)
        else:
            x = mert_feat

        x = self.fusion(x)
        x = self.transformer(x)

        onset = self.onset_head(x)
        frame = self.frame_head(torch.cat([x, onset], dim=-1))

        return onset, frame


# ============================================================
# 7. EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model: BassTranscriberV4,
    loader: DataLoader,
    config: Config,
) -> Dict[str, float]:
    """Evaluate on validation set. Returns dict of metrics."""
    model.eval()
    device = config.DEVICE

    all_frame_f1 = []
    all_onset_f1 = []
    all_prec = []
    all_rec = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        waveform = batch["waveform"].to(device)
        hcqt = batch["hcqt"].to(device)
        frame_labels = batch["frame_labels"]
        onset_labels = batch["onset_labels"]

        if config.USE_AMP:
            with autocast():
                onset_logits, frame_logits = model(waveform, hcqt)
        else:
            onset_logits, frame_logits = model(waveform, hcqt)

        # Align temporal dimension if needed
        T_label = frame_labels.shape[1]
        if frame_logits.shape[1] != T_label:
            frame_logits = F.interpolate(
                frame_logits.transpose(1, 2),
                size=T_label,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            onset_logits = F.interpolate(
                onset_logits.transpose(1, 2),
                size=T_label,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

        frame_preds = (torch.sigmoid(frame_logits).cpu().numpy() > 0.5).astype(
            np.float32
        )
        onset_preds = (torch.sigmoid(onset_logits).cpu().numpy() > 0.5).astype(
            np.float32
        )
        frame_gt = frame_labels.numpy()
        onset_gt = onset_labels.numpy()

        for i in range(frame_preds.shape[0]):
            fp = frame_preds[i].flatten()
            fg = frame_gt[i].flatten()
            op = onset_preds[i].flatten()
            og = onset_gt[i].flatten()

            all_frame_f1.append(
                f1_score(fg, fp, zero_division=0)
            )
            all_onset_f1.append(
                f1_score(og, op, zero_division=0)
            )
            all_prec.append(
                precision_score(fg, fp, zero_division=0)
            )
            all_rec.append(
                recall_score(fg, fp, zero_division=0)
            )

    return {
        "frame_f1": float(np.mean(all_frame_f1)),
        "onset_f1": float(np.mean(all_onset_f1)),
        "precision": float(np.mean(all_prec)),
        "recall": float(np.mean(all_rec)),
    }


# ============================================================
# 8. TRAINING LOOP
# ============================================================

def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup + cosine decay scheduler."""

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(config: Config, args):
    """Main training loop."""
    set_seed(config.SEED)
    device = config.DEVICE
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    logger.info(f"Device: {device}")
    logger.info(f"Output: {config.OUTPUT_DIR}")

    # ---- Build or load data manifest ----
    use_hf = not config.SLAKH_ROOT

    if use_hf:
        logger.info("Mode: HuggingFace streaming")
        train_manifest = build_manifest(
            repo_id=config.HF_REPO,
            splits=config.TRAIN_SPLITS,
            output_dir=config.OUTPUT_DIR,
            cache_dir=config.HF_CACHE_DIR,
            force_rebuild=args.rebuild_manifest,
        )
        val_manifest = build_manifest(
            repo_id=config.HF_REPO,
            splits=config.VAL_SPLITS,
            output_dir=config.OUTPUT_DIR,
            cache_dir=config.HF_CACHE_DIR,
            force_rebuild=args.rebuild_manifest,
        )

        # Add IDMT isolated bass tracks (train only — too few for val split)
        if config.USE_IDMT:
            idmt = _build_idmt_manifest(cache_dir=config.HF_CACHE_DIR)
            train_manifest = train_manifest + idmt
            logger.info(f"IDMT added: {len(idmt)} tracks → train total {len(train_manifest)}")

        # Add FL Studio augmented stems (train only)
        if config.USE_AUGMENTED:
            aug = _build_augmented_manifest(cache_dir=config.HF_CACHE_DIR)
            train_manifest = train_manifest + aug
            logger.info(f"Augmented added: {len(aug)} stems → train total {len(train_manifest)}")

    else:
        logger.info(f"Mode: Local data from {config.SLAKH_ROOT}")
        train_manifest = _find_bass_stems_local(
            config.SLAKH_ROOT, config.TRAIN_SPLITS
        )
        val_manifest = _find_bass_stems_local(
            config.SLAKH_ROOT, config.VAL_SPLITS
        )

    if len(train_manifest) == 0:
        logger.error("No training data found! Check --slakh_root or HF repo.")
        sys.exit(1)

    logger.info(
        f"Final dataset — Train: {len(train_manifest)}, Val: {len(val_manifest)}"
    )

    # ---- Datasets & Loaders ----
    train_dataset = BassChunkDataset(train_manifest, config, is_validation=False)
    val_dataset = BassChunkDataset(val_manifest, config, is_validation=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    logger.info(
        f"Train: {len(train_dataset)} stems, "
        f"{len(train_loader)} batches/epoch"
    )
    logger.info(f"Val: {len(val_dataset)} stems")

    # ---- Model ----
    model = BassTranscriberV4(
        mert_model_id=config.MERT_MODEL_ID,
        hidden_dim=config.HIDDEN_DIM,
        n_transformer_layers=config.N_TRANSFORMER_LAYERS,
        n_heads=config.N_HEADS,
        dropout=config.DROPOUT,
        use_hcqt=config.USE_HCQT,
        n_harmonics=len(config.HARMONICS),
        n_bins=config.N_BINS,
        n_midi_bins=config.N_MIDI_BINS,
    ).to(device)

    model.load_mert()
    model.mert.to(device)  # MERT loaded on CPU by from_pretrained — move to GPU

    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Parameters: {trainable:,} trainable / {total:,} total "
        f"(MERT frozen)"
    )

    # ---- Loss ----
    pos_weight = torch.tensor(
        [config.POS_WEIGHT] * config.N_MIDI_BINS
    ).to(device)
    frame_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    onset_criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight * 2.0  # Onsets are sparser
    )

    # ---- Optimizer & Scheduler ----
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    total_steps = config.EPOCHS * len(train_loader)
    scheduler = get_lr_scheduler(
        optimizer, config.WARMUP_STEPS, total_steps
    )

    scaler = GradScaler() if config.USE_AMP else None

    # ---- Resume ----
    latest_ckpt_path = os.path.join(config.OUTPUT_DIR, "latest_v4.pt")
    resume_path = args.resume if args.resume else latest_ckpt_path
    start_epoch = 1
    best_f1 = 0.0
    global_step = 0

    if os.path.exists(resume_path):
        logger.info(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        global_step = ckpt.get("global_step", 0)
        if scaler and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        logger.info(f"Resumed at epoch {start_epoch}, best F1={best_f1:.4f}")

    # ---- Training ----
    patience_ctr = 0

    for epoch in range(start_epoch, config.EPOCHS + 1):
        model.train()
        # Keep MERT frozen
        if model.mert is not None:
            model.mert.eval()

        epoch_loss = 0.0
        epoch_frame_loss = 0.0
        epoch_onset_loss = 0.0

        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.EPOCHS}")

        for batch_idx, batch in enumerate(pbar):
            waveform = batch["waveform"].to(device)
            hcqt = batch["hcqt"].to(device)
            frame_labels = batch["frame_labels"].to(device)
            onset_labels = batch["onset_labels"].to(device)

            with autocast() if config.USE_AMP else torch.enable_grad():
                onset_logits, frame_logits = model(waveform, hcqt)

                # Align temporal dimensions
                T_label = frame_labels.shape[1]
                if frame_logits.shape[1] != T_label:
                    frame_logits = F.interpolate(
                        frame_logits.transpose(1, 2),
                        size=T_label,
                        mode="linear",
                        align_corners=False,
                    ).transpose(1, 2)
                    onset_logits = F.interpolate(
                        onset_logits.transpose(1, 2),
                        size=T_label,
                        mode="linear",
                        align_corners=False,
                    ).transpose(1, 2)

                f_loss = frame_criterion(frame_logits, frame_labels)
                o_loss = onset_criterion(onset_logits, onset_labels)
                loss = (f_loss + 2.0 * o_loss) / config.GRAD_ACCUM

            if config.USE_AMP:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % config.GRAD_ACCUM == 0:
                if config.USE_AMP:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.GRAD_CLIP
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.GRAD_CLIP
                    )
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            global_step += 1

            epoch_loss += loss.item()
            epoch_frame_loss += f_loss.item()
            epoch_onset_loss += o_loss.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })

        # ---- Epoch stats ----
        n_batches = len(train_loader)
        avg_loss = epoch_loss / n_batches
        avg_frame = epoch_frame_loss / n_batches
        avg_onset = epoch_onset_loss / n_batches

        # ---- Validation ----
        metrics = evaluate(model, val_loader, config)
        f1 = metrics["frame_f1"]

        logger.info(
            f"Epoch {epoch} | "
            f"Loss {avg_loss:.4f} (frame={avg_frame:.4f}, onset={avg_onset:.4f}) | "
            f"Val Frame-F1 {f1:.4f} Onset-F1 {metrics['onset_f1']:.4f} "
            f"P {metrics['precision']:.4f} R {metrics['recall']:.4f} | "
            f"LR {scheduler.get_last_lr()[0]:.2e}"
        )

        # ---- Save best model ----
        if f1 > best_f1:
            best_f1 = f1
            patience_ctr = 0
            best_path = os.path.join(config.OUTPUT_DIR, "best_v4.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {
                        "mert_model_id": config.MERT_MODEL_ID,
                        "hidden_dim": config.HIDDEN_DIM,
                        "n_transformer_layers": config.N_TRANSFORMER_LAYERS,
                        "n_heads": config.N_HEADS,
                        "use_hcqt": config.USE_HCQT,
                        "n_midi_bins": config.N_MIDI_BINS,
                    },
                    "metrics": metrics,
                    "epoch": epoch,
                },
                best_path,
            )
            logger.info(f"New best model saved: F1={best_f1:.4f}")
        else:
            patience_ctr += 1

        # ---- Save latest checkpoint ----
        ckpt_data = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_f1": best_f1,
            "global_step": global_step,
        }
        if scaler:
            ckpt_data["scaler"] = scaler.state_dict()
        torch.save(ckpt_data, latest_ckpt_path)

        # ---- Early stopping ----
        if patience_ctr >= config.PATIENCE:
            logger.info(
                f"Early stopping triggered after {config.PATIENCE} epochs "
                f"without improvement"
            )
            break

    logger.info(f"Training complete. Best Val Frame-F1: {best_f1:.4f}")
    logger.info(f"Best model: {os.path.join(config.OUTPUT_DIR, 'best_model.pth')}")


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bass Transcription V4 — MERT-330M + HCQT + Transformer"
    )

    # Data source
    parser.add_argument(
        "--slakh_root",
        type=str,
        default="",
        help="Path to local slakh2100_flac_redux. If empty, streams from HF.",
    )
    parser.add_argument(
        "--hf_repo",
        type=str,
        default="DreamyWanderer/Slakh2100-FLAC-Redux-Reduced",
        help="HuggingFace Slakh repo (default: DreamyWanderer/Slakh2100-FLAC-Redux-Reduced)",
    )
    parser.add_argument("--no_idmt", action="store_true", help="Disable IDMT data source")
    parser.add_argument("--no_aug", action="store_true", help="Disable augmented data source")
    parser.add_argument("--no_acoustic_aug", action="store_true",
                        help="Disable on-the-fly acoustic augmentation (reverb/noise/EQ/compression)")
    parser.add_argument(
        "--hf_cache_dir",
        type=str,
        default=None,
        help="HuggingFace cache directory (default: ~/.cache/huggingface/)",
    )
    parser.add_argument(
        "--rebuild_manifest",
        action="store_true",
        help="Force rebuild the bass stem manifest from HF",
    )

    # Training
    parser.add_argument("--output_dir", type=str, default="./output_bass_v4")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader num_workers")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    # Model
    parser.add_argument(
        "--mert_model",
        type=str,
        default="m-a-p/MERT-v1-330M",
        help="MERT model ID on HuggingFace",
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=768,
        help="Hidden dimension for transformer and heads",
    )
    parser.add_argument(
        "--n_layers", type=int, default=6,
        help="Number of transformer encoder layers",
    )
    parser.add_argument(
        "--no_hcqt", action="store_true",
        help="Disable HCQT branch (MERT-only mode)",
    )

    args = parser.parse_args()

    # Build config from args
    config = Config()
    config.SLAKH_ROOT = args.slakh_root
    config.HF_REPO = args.hf_repo
    config.HF_CACHE_DIR = args.hf_cache_dir
    config.OUTPUT_DIR = args.output_dir
    config.BATCH_SIZE = args.batch_size
    config.EPOCHS = args.epochs
    config.LEARNING_RATE = args.lr
    config.SEED = args.seed
    config.USE_AMP = not args.no_amp
    config.GRAD_ACCUM = args.grad_accum
    config.PATIENCE = args.patience
    config.NUM_WORKERS = args.num_workers
    config.MERT_MODEL_ID = args.mert_model
    config.HIDDEN_DIM = args.hidden_dim
    config.N_TRANSFORMER_LAYERS = args.n_layers
    config.USE_HCQT = not args.no_hcqt
    config.USE_IDMT = not args.no_idmt
    config.USE_AUGMENTED = not args.no_aug
    config.USE_ACOUSTIC_AUG = not args.no_acoustic_aug

    # Log config
    logger.info("=" * 70)
    logger.info("Bass Transcription V4 — HuggingFace Edition")
    logger.info("=" * 70)
    for k, v in sorted(vars(config).items()):
        if not k.startswith("_"):
            logger.info(f"  {k}: {v}")
    logger.info("=" * 70)

    train(config, args)
