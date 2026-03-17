#!/usr/bin/env python3
"""
drum_train_v2.2.py — Drum Transcription Training (BEATs + BiGRU + Dual-Head)

Changes from v2.1.1:
  - FIX: Removed torch.no_grad() from forward() — encoder can now actually be fine-tuned
  - NEW: 5-class mapping (kick, snare, hihat, tom, cymbal) merged at load time
  - NEW: Onset label spreading (±2 frames Gaussian) for softer targets
  - NEW: Conv1d-based onset head with temporal context
  - NEW: Peak-picking + 50ms tolerance for onset F1 evaluation
  - NEW: Onset-specific pos_weight computation
  - NEW: Analysis-by-synthesis auxiliary loss (--use_abs flag)
"""

import os
import sys
import argparse
import json
import math
import time
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

warnings.filterwarnings("ignore")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# BEATs MODEL LOADING
# ============================================================

BEATS_DIR = os.environ.get("BEATS_DIR", os.path.dirname(os.path.abspath(__file__)))
if BEATS_DIR not in sys.path:
    sys.path.insert(0, BEATS_DIR)


def load_beats_encoder(checkpoint_path: str, device: str = "cpu"):
    """Load pretrained BEATs model from checkpoint."""
    from BEATs import BEATs, BEATsConfig

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = BEATsConfig(ckpt['cfg'])
    cfg.finetuned_model = False

    model = BEATs(cfg)
    model.load_state_dict(ckpt['model'], strict=False)
    model.to(device)
    # NOTE: We do NOT call model.eval() here — we want BN/dropout to be trainable
    # for the unfrozen layers

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_layers = len(model.encoder.layers) if hasattr(model, 'encoder') else '?'
    print(f"  BEATs loaded: {n_params:.1f}M params, embed_dim={cfg.encoder_embed_dim}, "
          f"encoder_layers={n_layers}")

    return model, cfg


# ============================================================
# CONFIG — 5-CLASS MAPPING
# ============================================================

SAMPLE_RATE = 16000
CLIP_DURATION = 8.0
CLIP_SAMPLES = int(CLIP_DURATION * SAMPLE_RATE)  # 128,000
TARGET_FRAME_RATE = 100
FRAMES_PER_CLIP = int(CLIP_DURATION * TARGET_FRAME_RATE)  # 800

# V2.2: Reduced from 9 to 5 classes
NUM_CLASSES_OLD = 9
NUM_CLASSES = 5
CLASS_NAMES = ["kick", "snare", "hihat", "tom", "cymbal"]

# Map old 9-class indices to new 5-class indices
CLASS_MERGE_MAP = {
    0: 0,  # kick → kick
    1: 1,  # snare → snare
    2: 2,  # hh-closed → hihat
    3: 2,  # hh-open → hihat
    4: 3,  # tom-low → tom
    5: 3,  # tom-mid → tom
    6: 3,  # tom-high → tom
    7: 4,  # crash → cymbal
    8: 4,  # ride → cymbal
}


def merge_classes(labels_9: np.ndarray) -> np.ndarray:
    """
    Merge 9-class labels to 5-class labels.

    Args:
        labels_9: (..., 9) array of per-class activations

    Returns:
        labels_5: (..., 5) array with merged classes (max across merged)
    """
    shape = labels_9.shape[:-1]
    labels_5 = np.zeros((*shape, NUM_CLASSES), dtype=np.float32)
    for old_idx, new_idx in CLASS_MERGE_MAP.items():
        labels_5[..., new_idx] = np.maximum(labels_5[..., new_idx],
                                             labels_9[..., old_idx])
    return labels_5


# ============================================================
# ONSET LABEL SPREADING
# ============================================================

def spread_onsets(onsets: np.ndarray, sigma: float = 1.0,
                  width: int = 2) -> np.ndarray:
    """
    Spread single-frame onset spikes with a Gaussian window.

    Converts hard binary spikes into soft targets, making the onset
    detection task more learnable (standard in SOTA onset detection).

    Args:
        onsets: (T, C) onset labels
        sigma: Gaussian standard deviation in frames
        width: Half-width of kernel in frames (±width)

    Returns:
        (T, C) soft onset labels with values in [0, 1]
    """
    kernel = np.exp(-0.5 * np.arange(-width, width + 1) ** 2 / sigma ** 2)
    kernel = kernel / kernel.max()  # Peak = 1.0

    spread = np.zeros_like(onsets)
    for c in range(onsets.shape[1]):
        spread[:, c] = np.convolve(onsets[:, c], kernel, mode='same')
        spread[:, c] = np.clip(spread[:, c], 0.0, 1.0)
    return spread


# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance in onset detection."""

    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce)
        focal_weight = (1 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
            focal_weight = focal_weight * alpha_t

        loss = focal_weight * bce

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# ============================================================
# DATA AUGMENTATION
# ============================================================

class DrumAugmentor:
    def __init__(self, sample_rate=16000, p=0.5, oneshots_dir=None):
        self.sr = sample_rate
        self.p = p
        self.oneshots = self._load_oneshots(oneshots_dir)

    def __call__(self, audio: np.ndarray, onsets: np.ndarray, frames: np.ndarray):
        if random.random() < self.p:
            audio = self._random_gain(audio)

        if random.random() < self.p * 0.5:
            audio = self._add_noise(audio)

        if random.random() < self.p * 0.3:
            audio, onsets, frames = self._time_stretch(audio, onsets, frames)

        if random.random() < self.p * 0.3:
            audio = self._pitch_shift(audio)

        if random.random() < self.p * 0.8:
            audio, onsets, frames = self._mix_oneshots(audio, onsets, frames)

        return audio, onsets, frames

    def _random_gain(self, audio):
        gain = random.uniform(0.7, 1.3)
        return audio * gain

    def _add_noise(self, audio):
        snr_db = random.uniform(20, 40)
        signal_power = np.mean(audio ** 2) + 1e-10
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.randn(len(audio)).astype(np.float32) * np.sqrt(noise_power)

        if random.random() < 0.5:
            try:
                import scipy.signal as sig
                low = 3000 / (self.sr / 2)
                high = min(5000 / (self.sr / 2), 0.99)
                if low < high:
                    b, a = sig.butter(2, [low, high], btype='band')
                    emphasis = sig.lfilter(b, a, noise)
                    noise = noise * 0.5 + emphasis.astype(np.float32) * 0.5
            except Exception:
                pass

        return audio + noise

    def _time_stretch(self, audio, onsets, frames):
        """Time stretch audio and adjust labels correctly."""
        try:
            import librosa
            rate = random.uniform(0.9, 1.1)
            stretched = librosa.effects.time_stretch(audio, rate=rate)

            target_len = len(audio)
            if len(stretched) > target_len:
                stretched = stretched[:target_len]
            elif len(stretched) < target_len:
                stretched = np.pad(stretched, (0, target_len - len(stretched)))

            target_frames = onsets.shape[0]
            if rate != 1.0:
                n_classes = onsets.shape[1]
                new_onsets = np.zeros_like(onsets)
                new_frames = np.zeros_like(frames)

                for c in range(n_classes):
                    onset_indices = np.where(onsets[:, c] > 0.5)[0]
                    for idx in onset_indices:
                        new_idx = int(round(idx / rate))
                        if 0 <= new_idx < target_frames:
                            new_onsets[new_idx, c] = 1.0

                    old_x = np.linspace(0, 1, target_frames)
                    new_x = np.clip(old_x * rate, 0, 1)
                    new_frames[:, c] = np.interp(new_x, old_x, frames[:, c])

                new_frames = (new_frames > 0.5).astype(np.float32)
                return stretched, new_onsets, new_frames

            return stretched, onsets, frames
        except Exception:
            return audio, onsets, frames

    def _pitch_shift(self, audio):
        try:
            import librosa
            steps = random.uniform(-2, 2)
            shifted = librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=steps)
            return shifted
        except Exception:
            return audio

    def _load_oneshots(self, oneshots_dir):
        if not oneshots_dir or not os.path.exists(oneshots_dir):
            return {}

        try:
            import librosa
        except ImportError:
            return {}

        print(f"  Loading drum one-shots from {oneshots_dir}...")
        # V2.2: Updated mapping to 5-class system
        oneshot_map = {
            "Kick":       ["kick"],
            "Snare":      ["snare"],
            "Clap":       ["snare"],
            "ClosedHat":  ["hihat"],
            "OpenHat":    ["hihat"],
            "HiHat":      ["hihat"],
            "Tom":        ["tom"],
            "Crash":      ["cymbal"],
            "Cymbal":     ["cymbal"],
            "Ride":       ["cymbal"],
            "Rim":        ["snare"],
            "Shaker":     ["hihat"],
            "Percussion": ["snare"],
        }

        oneshots = {name: [] for name in CLASS_NAMES}

        for root, _, files in os.walk(oneshots_dir):
            path_parts = Path(root).parts
            target_classes = None

            for part in path_parts:
                if part in oneshot_map:
                    target_classes = oneshot_map[part]
                    break

            if target_classes:
                for f in files:
                    if f.endswith('.wav') and not f.startswith('._'):
                        path = os.path.join(root, f)
                        try:
                            y, _ = librosa.load(path, sr=self.sr, mono=True)
                            peak = np.abs(y).max()
                            if peak > 1e-6:
                                y = y / peak
                            for tc in target_classes:
                                oneshots[tc].append(y)
                        except Exception:
                            pass

        total = sum(len(v) for v in oneshots.values())
        print(f"  Loaded {total} total one-shots into memory.")
        return oneshots

    def _mix_oneshots(self, audio, onsets, frames):
        if not self.oneshots:
            return audio, onsets, frames

        audio  = audio.copy()
        onsets = onsets.copy()
        frames = frames.copy()

        num_inject = random.randint(1, 3)

        for _ in range(num_inject):
            valid_classes = [c for c in CLASS_NAMES if len(self.oneshots.get(c, [])) > 0]
            if not valid_classes:
                break

            target_class = random.choice(valid_classes)
            class_idx = CLASS_NAMES.index(target_class)

            sample = random.choice(self.oneshots[target_class])

            gain = random.uniform(0.4, 1.2)
            shot = sample * gain

            if random.random() < 0.5:
                try:
                    import librosa
                    steps = random.uniform(-1.5, 1.5)
                    shot = librosa.effects.pitch_shift(shot, sr=self.sr, n_steps=steps)
                except Exception:
                    pass

            max_start = max(0, len(audio) - len(shot))
            if max_start == 0:
                continue
            start_idx = random.randint(0, max_start)
            end_idx = start_idx + len(shot)

            audio[start_idx:end_idx] += shot

            target_frames = onsets.shape[0]
            start_frame = int((start_idx / len(audio)) * target_frames)

            if start_frame < target_frames:
                onsets[start_frame, class_idx] = 1.0
                dur_frames = max(1, int((len(shot) / len(audio)) * target_frames))
                end_frame = min(start_frame + dur_frames, target_frames)
                frames[start_frame:end_frame, class_idx] = 1.0

        peak = np.abs(audio).max()
        if peak > 1.0:
            audio = audio / peak

        return audio, onsets, frames


# ============================================================
# WEBDATASET LOADER (with 9→5 class merging)
# ============================================================

def process_sample_fn(sample):
    """Process a single WebDataset sample with class merging."""
    import io
    npz = np.load(io.BytesIO(sample["npz"]))
    audio = npz["audio"].astype(np.float32)
    onsets_9 = npz["onsets"].astype(np.float32)
    frames_9 = npz["frames"].astype(np.float32)

    # Pad/trim audio
    if audio.shape[0] != CLIP_SAMPLES:
        if audio.shape[0] > CLIP_SAMPLES:
            audio = audio[:CLIP_SAMPLES]
        else:
            audio = np.pad(audio, (0, CLIP_SAMPLES - audio.shape[0]))

    # Pad/trim labels (still 9-class at this point)
    if onsets_9.shape[0] != FRAMES_PER_CLIP:
        onsets_new = np.zeros((FRAMES_PER_CLIP, NUM_CLASSES_OLD), dtype=np.float32)
        onsets_new[:min(onsets_9.shape[0], FRAMES_PER_CLIP)] = onsets_9[:FRAMES_PER_CLIP]
        onsets_9 = onsets_new
    if frames_9.shape[0] != FRAMES_PER_CLIP:
        frames_new = np.zeros((FRAMES_PER_CLIP, NUM_CLASSES_OLD), dtype=np.float32)
        frames_new[:min(frames_9.shape[0], FRAMES_PER_CLIP)] = frames_9[:FRAMES_PER_CLIP]
        frames_9 = frames_new

    # Merge 9 → 5 classes
    onsets = merge_classes(onsets_9)
    frames = merge_classes(frames_9)

    return audio, onsets, frames


class AugmentMap:
    def __init__(self, augmentor, use_onset_spreading=True):
        self.augmentor = augmentor
        self.use_onset_spreading = use_onset_spreading

    def __call__(self, tup):
        audio, onsets, frames = tup
        if self.augmentor is not None:
            audio, onsets, frames = self.augmentor(audio, onsets, frames)

        # Apply onset label spreading
        if self.use_onset_spreading:
            onsets = spread_onsets(onsets, sigma=1.0, width=2)

        return {
            "audio": torch.from_numpy(audio),
            "onsets": torch.from_numpy(onsets),
            "frames": torch.from_numpy(frames),
        }


def generate_hf_shard_urls(repo_id: str, shard_start: int, shard_end: int) -> list:
    """
    Generate direct HTTPS URLs for HuggingFace dataset shards.

    Args:
        repo_id: HuggingFace dataset repo (e.g. 'lamooon/drums_v2.2')
        shard_start: first shard index (inclusive)
        shard_end: last shard index (inclusive)

    Returns:
        List of pipe:curl URLs for WebDataset
    """
    base = f"https://huggingface.co/datasets/{repo_id}/resolve/main"

    # Auth header for private repos (set HF_TOKEN env var)
    hf_token = os.environ.get("HF_TOKEN", "")
    auth = f' -H "Authorization: Bearer {hf_token}"' if hf_token else ""
    retry = " --retry 5 --retry-delay 3 --retry-all-errors"

    urls = []
    for i in range(shard_start, shard_end + 1):
        urls.append(f"pipe:curl -s -L{auth}{retry} {base}/shard_{i:05d}.tar")
    print(f"  Generated {len(urls)} HF shard URLs "
          f"(shard_{shard_start:05d}..shard_{shard_end:05d})"
          f"{' (authenticated)' if hf_token else ' (public)'}")
    return urls


def create_webdataset_loader(tar_path, batch_size, num_workers=4,
                             shuffle=True, augmentor=None,
                             use_onset_spreading=True):
    import webdataset as wds
    import glob as glob_module

    if isinstance(tar_path, str):
        if tar_path.startswith("hf://"):
            pass  # Handled by WebDataset + fsspec
        elif '*' in tar_path:
            tar_path = sorted(glob_module.glob(tar_path))
            if not tar_path:
                raise FileNotFoundError(f"No files matched glob pattern")
            print(f"  Expanded glob to {len(tar_path)} shards")

    dataset = (
        wds.WebDataset(tar_path, empty_check=False,
                       handler=wds.warn_and_continue)
        .shuffle(1000 if shuffle else 0)
        .map(process_sample_fn, handler=wds.warn_and_continue)
        .map(AugmentMap(augmentor, use_onset_spreading=use_onset_spreading),
             handler=wds.warn_and_continue)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,  # Avoid /dev/shm exhaustion on SLURM
        drop_last=True,
    )
    return loader


class DrumDatasetDirectory(torch.utils.data.Dataset):
    def __init__(self, data_dir, augmentor=None, use_onset_spreading=True):
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("*.npz"))
        self.augmentor = augmentor
        self.use_onset_spreading = use_onset_spreading
        print(f"  Found {len(self.files)} samples in {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        audio = data['audio'].astype(np.float32)
        onsets_9 = data['onsets'].astype(np.float32)
        frames_9 = data['frames'].astype(np.float32)

        if audio.shape[0] != CLIP_SAMPLES:
            if audio.shape[0] > CLIP_SAMPLES:
                audio = audio[:CLIP_SAMPLES]
            else:
                audio = np.pad(audio, (0, CLIP_SAMPLES - audio.shape[0]))

        if onsets_9.shape[0] != FRAMES_PER_CLIP:
            onsets_new = np.zeros((FRAMES_PER_CLIP, NUM_CLASSES_OLD), dtype=np.float32)
            onsets_new[:min(onsets_9.shape[0], FRAMES_PER_CLIP)] = onsets_9[:FRAMES_PER_CLIP]
            onsets_9 = onsets_new
        if frames_9.shape[0] != FRAMES_PER_CLIP:
            frames_new = np.zeros((FRAMES_PER_CLIP, NUM_CLASSES_OLD), dtype=np.float32)
            frames_new[:min(frames_9.shape[0], FRAMES_PER_CLIP)] = frames_9[:FRAMES_PER_CLIP]
            frames_9 = frames_new

        # Merge 9 → 5
        onsets = merge_classes(onsets_9)
        frames = merge_classes(frames_9)

        if self.augmentor is not None:
            audio, onsets, frames = self.augmentor(audio, onsets, frames)

        if self.use_onset_spreading:
            onsets = spread_onsets(onsets, sigma=1.0, width=2)

        return {
            "audio": torch.from_numpy(audio),
            "onsets": torch.from_numpy(onsets),
            "frames": torch.from_numpy(frames),
        }


# ============================================================
# MODEL — V2.2 with Conv onset head and trainable encoder
# ============================================================

class DrumTranscriberV22(nn.Module):
    """
    BEATs + BiGRU + Dual-Head drum transcription model.

    Changes from V2.1:
      - forward() no longer wraps encoder in torch.no_grad()
      - Onset head uses Conv1d for temporal context
      - 5 output classes
    """

    def __init__(self, beats_model, num_classes=NUM_CLASSES, gru_hidden=384,
                 gru_layers=2, dropout=0.15):
        super().__init__()
        self.beats = beats_model
        self.encoder_dim = 768
        self.num_classes = num_classes

        self.gru = nn.GRU(
            input_size=self.encoder_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0,
        )

        gru_out_dim = gru_hidden * 2

        # Frame head — MLP (same as v2.1)
        self.frame_head = nn.Sequential(
            nn.Linear(gru_out_dim, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden, num_classes),
        )

        # Onset head — Conv1d for temporal context (NEW in V2.2)
        # Equal capacity to frame head, with local temporal modeling
        self.onset_conv1 = nn.Conv1d(gru_out_dim, gru_hidden, kernel_size=5, padding=2)
        self.onset_bn = nn.BatchNorm1d(gru_hidden)
        self.onset_drop = nn.Dropout(dropout)
        self.onset_conv2 = nn.Conv1d(gru_hidden, num_classes, kernel_size=3, padding=1)

    def freeze_encoder(self, freeze_layers: int = -1):
        """
        Freeze BEATs encoder layers.

        Args:
            freeze_layers: -1 = freeze all, 0 = none frozen, N = freeze first N layers
        """
        if freeze_layers == -1:
            for p in self.beats.parameters():
                p.requires_grad = False
            print("  Froze ALL BEATs encoder layers")
        elif freeze_layers == 0:
            for p in self.beats.parameters():
                p.requires_grad = True
            print("  All BEATs encoder layers trainable")
        else:
            # Freeze patch embedding and early normalization
            for p in self.beats.patch_embedding.parameters():
                p.requires_grad = False
            if hasattr(self.beats, 'layer_norm'):
                for p in self.beats.layer_norm.parameters():
                    p.requires_grad = False
            if hasattr(self.beats, 'post_extract_proj') and self.beats.post_extract_proj is not None:
                for p in self.beats.post_extract_proj.parameters():
                    p.requires_grad = False

            encoder_layers = self.beats.encoder.layers
            for i, layer in enumerate(encoder_layers):
                if i < freeze_layers:
                    for p in layer.parameters():
                        p.requires_grad = False
                else:
                    for p in layer.parameters():
                        p.requires_grad = True

            total = len(encoder_layers)
            print(f"  Froze first {freeze_layers}/{total} BEATs layers, "
                  f"{total - freeze_layers} layers trainable")

    def forward(self, waveform: torch.Tensor):
        """
        Forward pass.

        CRITICAL FIX from v2.1: No torch.no_grad() wrapper.
        Gradients CAN flow through unfrozen encoder layers.
        BEATs runs in float32 to prevent NaN (autocast disabled for encoder only).
        """
        # Run BEATs encoder in float32 — it overflows in fp16
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform = waveform.float()
            padding_mask = torch.zeros(
                waveform.shape[0], waveform.shape[1],
                dtype=torch.bool, device=waveform.device
            )
            beats_out, _ = self.beats.extract_features(waveform, padding_mask=padding_mask)

        # BEATs output: (B, T, D)
        x = beats_out

        # GRU in float32 to prevent NaN
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            gru_out, _ = self.gru(x)  # (B, T, gru_hidden*2)

            # Frame head: MLP on each frame
            frame_logits = self.frame_head(gru_out)  # (B, T, C)

            # Onset head: Conv1d for temporal context
            # Transpose for Conv1d: (B, T, D) → (B, D, T)
            h = gru_out.transpose(1, 2)
            h = self.onset_conv1(h)
            h = self.onset_bn(h)
            h = F.gelu(h)
            h = self.onset_drop(h)
            h = self.onset_conv2(h)  # (B, C, T)
            onset_logits = h.transpose(1, 2)  # (B, T, C)

        return frame_logits, onset_logits


# ============================================================
# METRICS — with peak picking + tolerance (Weyers et al.)
# ============================================================

def peak_pick(activation: np.ndarray, threshold: float = 0.5,
              min_distance: int = 3) -> np.ndarray:
    """
    Pick peaks from an activation curve (vectorized and fast).
    """
    import scipy.signal
    peaks, _ = scipy.signal.find_peaks(activation, height=threshold, distance=min_distance)
    return peaks.astype(np.int64)


def onset_f1_tolerant(pred_probs: np.ndarray, targets: np.ndarray,
                      threshold: float = 0.5,
                      tolerance_frames: int = 5) -> dict:
    """
    Compute onset F1 with peak picking and tolerance window.
    Fast implementation using `find_peaks` and binary search matching.
    """
    metrics = {}
    per_class_f1 = []

    for c in range(pred_probs.shape[1]):
        # Peak-pick predicted onsets (vectorized)
        pred_peaks = peak_pick(pred_probs[:, c], threshold=threshold)

        # Peak-pick ground truth (or use binary threshold for hard labels)
        gt_peaks = peak_pick(targets[:, c], threshold=0.3)  # Lower for soft labels
        # catch any hard-spike onsets
        hard_gt = np.where(targets[:, c] > 0.8)[0]
        if len(hard_gt) > 0:
            gt_peaks = np.unique(np.concatenate([gt_peaks, hard_gt]))
            gt_peaks.sort() # Ensure sorted for binary search

        # Fast greedy matching with tolerance O(M log N)
        tp = 0
        matched_gt = set()

        for p in pred_peaks:
            # Binary search for closest gt_peak
            idx = np.searchsorted(gt_peaks, p)
            best_dist = tolerance_frames + 1
            best_gt = -1
            
            # Check neighbors around the insertion point
            for j in [idx - 1, idx, idx + 1]:
                if 0 <= j < len(gt_peaks) and j not in matched_gt:
                    dist = abs(int(p) - int(gt_peaks[j]))
                    if dist <= tolerance_frames and dist < best_dist:
                        best_dist = dist
                        best_gt = j
            if best_gt >= 0:
                tp += 1
                matched_gt.add(best_gt)

        fp = len(pred_peaks) - tp
        fn = len(gt_peaks) - tp

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8) if (tp > 0) else 0.0

        metrics[f"onset_f1_{CLASS_NAMES[c]}"] = f1
        per_class_f1.append(f1)

    metrics["onset_f1_macro"] = np.mean(per_class_f1) if per_class_f1 else 0.0
    return metrics


def compute_metrics(onset_preds, onset_targets, frame_preds, frame_targets,
                    threshold=0.5, tolerance_frames=5):
    """
    Compute all metrics including tolerant onset F1.
    """
    frame_pred_bin = (frame_preds > threshold).astype(np.float32)

    metrics = {}

    # Frame F1 (framewise, as before)
    per_class_frame_f1 = []
    for i, name in enumerate(CLASS_NAMES):
        f_f1 = f1_score(frame_targets[:, i], frame_pred_bin[:, i],
                        zero_division=0)
        per_class_frame_f1.append(f_f1)
        metrics[f"frame_f1_{name}"] = f_f1

    metrics["frame_f1_macro"] = np.mean(per_class_frame_f1)

    # Onset F1 with tolerance (NEW in V2.2)
    onset_metrics = onset_f1_tolerant(onset_preds, onset_targets,
                                       threshold=threshold,
                                       tolerance_frames=tolerance_frames)
    metrics.update(onset_metrics)

    # Also compute raw framewise onset F1 for comparison
    onset_pred_bin = (onset_preds > threshold).astype(np.float32)
    raw_onset_f1 = []
    for i, name in enumerate(CLASS_NAMES):
        o_f1 = f1_score(
            (onset_targets[:, i] > 0.5).astype(np.float32),
            onset_pred_bin[:, i],
            zero_division=0
        )
        raw_onset_f1.append(o_f1)
    metrics["onset_f1_raw_macro"] = np.mean(raw_onset_f1)

    return metrics


# ============================================================
# TRAINING LOOP
# ============================================================

def get_autocast_context(device):
    """Return appropriate autocast context. Only enables on CUDA."""
    if device == 'cuda' or (isinstance(device, str) and device.startswith('cuda:')):
        return torch.amp.autocast(device_type='cuda', enabled=True)
    else:
        return torch.amp.autocast(device_type='cpu', enabled=False)


def train_one_epoch(model, loader, optimizer, scheduler, scaler,
                    frame_criterion, onset_criterion,
                    device, grad_clip=1.0, epoch=0,
                    onset_weight=100.0, abs_loss_fn=None, abs_weight=0.0):
    model.train()
    total_loss = 0
    total_frame_loss = 0
    total_onset_loss = 0
    total_abs_loss = 0
    n_batches = 0

    pbar = tqdm(loader, desc=f"Train Epoch {epoch}")
    for batch in pbar:
        audio = batch["audio"].to(device)
        onsets = batch["onsets"].to(device)
        frames = batch["frames"].to(device)

        optimizer.zero_grad()

        with get_autocast_context(device):
            frame_logits, onset_logits = model(audio)

            T = min(frame_logits.shape[1], frames.shape[1])
            frame_logits = frame_logits[:, :T, :]
            onset_logits = onset_logits[:, :T, :]
            frames_t = frames[:, :T, :]
            onsets_t = onsets[:, :T, :]

            f_loss = frame_criterion(frame_logits.float(), frames_t.float())
            o_loss = onset_criterion(onset_logits.float(), onsets_t.float())
            loss = f_loss + onset_weight * o_loss

            # Analysis-by-synthesis loss
            a_loss_val = 0.0
            if abs_loss_fn is not None and abs_weight > 0:
                onset_probs = torch.sigmoid(onset_logits.float())
                a_loss = abs_loss_fn(onset_probs, audio)
                loss = loss + abs_weight * a_loss
                a_loss_val = a_loss.item()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        total_frame_loss += f_loss.item()
        total_onset_loss += o_loss.item()
        total_abs_loss += a_loss_val
        n_batches += 1

        postfix = {
            "loss": f"{loss.item():.4f}",
            "f_loss": f"{f_loss.item():.4f}",
            "o_loss": f"{o_loss.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
        }
        if abs_weight > 0:
            postfix["abs"] = f"{a_loss_val:.4f}"
        pbar.set_postfix(postfix)

    return {
        "train_loss": total_loss / max(n_batches, 1),
        "train_frame_loss": total_frame_loss / max(n_batches, 1),
        "train_onset_loss": total_onset_loss / max(n_batches, 1),
        "train_abs_loss": total_abs_loss / max(n_batches, 1),
    }


@torch.no_grad()
def validate(model, loader, frame_criterion, onset_criterion, device,
             onset_weight=100.0, abs_loss_fn=None, abs_weight=0.0):
    model.eval()
    total_loss = 0
    n_batches = 0

    all_onset_preds = []
    all_onset_targets = []
    all_frame_preds = []
    all_frame_targets = []

    for batch in tqdm(loader, desc="Validation"):
        audio = batch["audio"].to(device)
        onsets = batch["onsets"].to(device)
        frames = batch["frames"].to(device)

        with get_autocast_context(device):
            frame_logits, onset_logits = model(audio)

            T = min(frame_logits.shape[1], frames.shape[1])
            frame_logits = frame_logits[:, :T, :]
            onset_logits = onset_logits[:, :T, :]
            frames_t = frames[:, :T, :]
            onsets_t = onsets[:, :T, :]

            f_loss = frame_criterion(frame_logits.float(), frames_t.float())
            o_loss = onset_criterion(onset_logits.float(), onsets_t.float())
            loss = f_loss + onset_weight * o_loss

            if abs_loss_fn is not None and abs_weight > 0:
                onset_probs = torch.sigmoid(onset_logits.float())
                a_loss = abs_loss_fn(onset_probs, audio)
                loss = loss + abs_weight * a_loss

        total_loss += loss.item()
        n_batches += 1

        all_onset_preds.append(torch.sigmoid(onset_logits).cpu().numpy().reshape(-1, NUM_CLASSES))
        all_onset_targets.append(onsets_t.cpu().numpy().reshape(-1, NUM_CLASSES))
        all_frame_preds.append(torch.sigmoid(frame_logits).cpu().numpy().reshape(-1, NUM_CLASSES))
        all_frame_targets.append(frames_t.cpu().numpy().reshape(-1, NUM_CLASSES))

    all_onset_preds = np.concatenate(all_onset_preds, axis=0)
    all_onset_targets = np.concatenate(all_onset_targets, axis=0)
    all_frame_preds = np.concatenate(all_frame_preds, axis=0)
    all_frame_targets = np.concatenate(all_frame_targets, axis=0)

    metrics = compute_metrics(
        all_onset_preds, all_onset_targets,
        all_frame_preds, all_frame_targets
    )
    metrics["val_loss"] = total_loss / max(n_batches, 1)

    return metrics


# ============================================================
# CHECKPOINTING
# ============================================================

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, metrics,
                    save_dir, is_best=False):
    os.makedirs(save_dir, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "metrics": metrics,
        "version": "v2.2",
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    latest_path = os.path.join(save_dir, "ckpt_latest.pt")
    torch.save(state, latest_path)

    if is_best:
        best_path = os.path.join(save_dir, "ckpt_best.pt")
        torch.save(state, best_path)
        print(f"  ★ New best model saved (onset_f1_macro={metrics.get('onset_f1_macro', 0):.4f})")

    if (epoch + 1) % 10 == 0:
        periodic_path = os.path.join(save_dir, f"ckpt_epoch_{epoch+1}.pt")
        torch.save(state, periodic_path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None):
    print(f"  Resuming from: {path}")
    ckpt = torch.load(path, map_location='cpu', weights_only=False)

    # Filter out keys with shape mismatches (e.g., 9-class → 5-class)
    ckpt_state = ckpt["model_state_dict"]
    model_state = model.state_dict()
    filtered_state = {}
    skipped = []
    for k, v in ckpt_state.items():
        if k in model_state and v.shape != model_state[k].shape:
            skipped.append(f"{k}: ckpt {v.shape} vs model {model_state[k].shape}")
        else:
            filtered_state[k] = v
    if skipped:
        print(f"  ⚠️  Skipped {len(skipped)} mismatched keys:")
        for s in skipped:
            print(f"    {s}")

    model.load_state_dict(filtered_state, strict=False)

    # Only restore optimizer/scheduler if checkpoint has same num_classes
    ckpt_classes = ckpt.get("num_classes", None)
    if ckpt_classes == NUM_CLASSES:
        if optimizer and "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                print("  ⚠️  Could not restore optimizer state, starting fresh")
        if scheduler and "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                print("  ⚠️  Could not restore scheduler state, starting fresh")
        if scaler and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
    else:
        print(f"  ⚠️  Checkpoint has {ckpt_classes} classes vs {NUM_CLASSES} — "
              f"skipping optimizer/scheduler restore")

    epoch = ckpt.get("epoch", 0)
    metrics = ckpt.get("metrics", {})
    print(f"  Resumed at epoch {epoch}, "
          f"best onset_f1={metrics.get('onset_f1_macro', 'N/A')}")
    return epoch, metrics


# ============================================================
# POS WEIGHT COMPUTATION
# ============================================================

def compute_pos_weight(loader, device, max_batches=50, mode="frame"):
    """
    Compute per-class positive weights from dataset.

    Args:
        mode: "frame" for frame labels, "onset" for onset labels
    """
    key = "frames" if mode == "frame" else "onsets"
    print(f"  Computing {mode} class weights...")
    pos_counts = np.zeros(NUM_CLASSES)
    total_counts = 0

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        labels = batch[key].numpy()
        if mode == "onset":
            # For soft onset labels, threshold to binary
            labels = (labels > 0.5).astype(np.float32)
        pos_counts += labels.reshape(-1, NUM_CLASSES).sum(axis=0)
        total_counts += labels.reshape(-1, NUM_CLASSES).shape[0]

    neg_counts = total_counts - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-6)
    pos_weight = np.clip(pos_weight, 1.0, 20.0)  # Slightly higher cap for 5 classes

    print(f"  {mode.capitalize()} class weights:")
    for name, w in zip(CLASS_NAMES, pos_weight):
        print(f"    {name}: {w:.1f}")

    return torch.FloatTensor(pos_weight).to(device)


def onset_alpha_from_pos_weight(pos_weight_tensor):
    """Convert pos_weight (neg/pos ratio) to focal loss alpha (0-1 range)."""
    alpha = pos_weight_tensor / (1.0 + pos_weight_tensor)
    return alpha


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Drum Transcription V2.2 Training")

    # Data
    parser.add_argument("--train_tar", type=str, default=None,
                        help="Path to training WebDataset tar or directory of .npz")
    parser.add_argument("--total_segments", type=int, default=198000,
                        help="Total segments in WebDataset (for scheduler fallback)")
    parser.add_argument("--val_tar", type=str, default=None,
                        help="Path to validation tar/dir")
    parser.add_argument("--val_split", type=float, default=0.2,
                        help="Validation split ratio (if no separate val set)")

    # HuggingFace streaming (alternative to --train_tar/--val_tar)
    parser.add_argument("--hf_repo", type=str, default="lamooon/drums_v2.2",
                        help="HuggingFace dataset repo ID")
    parser.add_argument("--hf_train_shards", type=str, default="45-435",
                        help="Shard range for training, e.g. '45-435'")
    parser.add_argument("--hf_val_shards", type=str, default="0-44",
                        help="Shard range for validation, e.g. '0-44'")
    parser.add_argument("--use_hf", action="store_true",
                        help="Stream data from HuggingFace instead of local files")

    # BEATs
    parser.add_argument("--beats_ckpt", type=str, required=True,
                        help="Path to BEATs pretrained checkpoint (.pt)")
    parser.add_argument("--freeze_layers", type=int, default=8,
                        help="BEATs layers to freeze: -1=all, 0=none, N=first N (default: 8)")

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4,
                        help="Learning rate for heads")
    parser.add_argument("--encoder_lr_mult", type=float, default=0.1,
                        help="LR multiplier for BEATs encoder (differential LR)")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience")
    parser.add_argument("--onset_weight", type=float, default=100.0,
                        help="Onset loss coefficient (default: 100)")

    parser.add_argument("--warmup_steps", type=int, default=500,
                        help="Linear LR warmup steps")
    parser.add_argument("--seed", type=int, default=42)

    # Augmentation
    parser.add_argument("--aug_prob", type=float, default=0.5)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--oneshots_dir", type=str,
                        default="/Volumes/T7/dataset/drum/drumoneshots",
                        help="Path to drum one-shots")

    # Analysis-by-synthesis
    parser.add_argument("--use_abs", action="store_true",
                        help="Enable analysis-by-synthesis auxiliary loss")
    parser.add_argument("--abs_weight", type=float, default=0.5,
                        help="Weight for AbS reconstruction loss")
    parser.add_argument("--abs_warmup_epochs", type=int, default=5,
                        help="Start AbS loss after this many epochs")

    # Checkpointing
    parser.add_argument("--save_dir", type=str, default="./checkpoints_v2.2")
    parser.add_argument("--resume", type=str, default=None)

    # Hardware
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    set_seed(args.seed)

    # Device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    # Load BEATs encoder
    print("Loading BEATs encoder...")
    beats_model, beats_cfg = load_beats_encoder(args.beats_ckpt, device)

    # Build model
    model = DrumTranscriberV22(beats_model, num_classes=NUM_CLASSES)
    model.freeze_encoder(args.freeze_layers)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Total params: {total_params:.1f}M, Trainable: {trainable_params:.1f}M")

    # Data loaders
    if not args.no_augment and args.oneshots_dir and not os.path.exists(args.oneshots_dir):
        print(f"⚠️  WARNING: One-shots dir '{args.oneshots_dir}' not found!")

    augmentor = DrumAugmentor(SAMPLE_RATE, args.aug_prob, args.oneshots_dir) if not args.no_augment else None

    # Resolve data source: HuggingFace streaming or local files
    if args.use_hf:
        # Parse shard ranges
        def parse_shard_range(s):
            parts = s.split('-')
            return int(parts[0]), int(parts[1])

        train_start, train_end = parse_shard_range(args.hf_train_shards)
        val_start, val_end = parse_shard_range(args.hf_val_shards)

        print(f"\n  HuggingFace streaming from: {args.hf_repo}")
        print(f"  Train shards: {train_start}-{train_end} ({train_end - train_start + 1} shards)")
        print(f"  Val shards:   {val_start}-{val_end} ({val_end - val_start + 1} shards)")

        train_urls = generate_hf_shard_urls(args.hf_repo, train_start, train_end)
        val_urls = generate_hf_shard_urls(args.hf_repo, val_start, val_end)

        # Weight computation from a subset of training shards
        print("  Creating weight-computation loader...")
        weight_loader = create_webdataset_loader(
            train_urls[:50], args.batch_size, args.num_workers,
            shuffle=True, augmentor=None, use_onset_spreading=True
        )
        frame_pos_weight = compute_pos_weight(weight_loader, device, max_batches=200, mode="frame")
        onset_pos_weight = compute_pos_weight(weight_loader, device, max_batches=200, mode="onset")
        del weight_loader

        train_loader = create_webdataset_loader(
            train_urls, args.batch_size, args.num_workers,
            shuffle=True, augmentor=augmentor
        )
        val_loader = create_webdataset_loader(
            val_urls, args.batch_size, args.num_workers,
            shuffle=False, augmentor=None, use_onset_spreading=True
        )

    elif args.train_tar:
        train_path = args.train_tar

        is_webdataset = (
            isinstance(train_path, list) or
            train_path.endswith('.tar') or
            '*.tar' in train_path or
            '{' in train_path or
            train_path.startswith('http') or
            train_path.startswith('hf://')
        )

        if is_webdataset:
            print("  Creating weight-computation loader (separate from training)...")
            weight_loader = create_webdataset_loader(
                train_path, args.batch_size, args.num_workers,
                shuffle=True, augmentor=None, use_onset_spreading=True
            )
            frame_pos_weight = compute_pos_weight(weight_loader, device, max_batches=500, mode="frame")
            onset_pos_weight = compute_pos_weight(weight_loader, device, max_batches=500, mode="onset")
            del weight_loader

            train_loader = create_webdataset_loader(
                train_path, args.batch_size, args.num_workers,
                shuffle=True, augmentor=augmentor
            )
            if args.val_tar:
                val_loader = create_webdataset_loader(
                    args.val_tar, args.batch_size, args.num_workers,
                    shuffle=False, augmentor=None, use_onset_spreading=True
                )
            else:
                raise ValueError("WebDataset mode requires separate --val_tar")
        else:
            from torch.utils.data import random_split
            full_dataset = DrumDatasetDirectory(train_path, augmentor=augmentor)

            if args.val_tar and os.path.isdir(args.val_tar):
                val_dataset = DrumDatasetDirectory(args.val_tar, augmentor=None)
                train_loader = DataLoader(
                    full_dataset, batch_size=args.batch_size,
                    shuffle=True, num_workers=args.num_workers, pin_memory=True
                )
                val_loader = DataLoader(
                    val_dataset, batch_size=args.batch_size,
                    shuffle=False, num_workers=args.num_workers, pin_memory=True
                )
            else:
                n_val = int(len(full_dataset) * args.val_split)
                n_train = len(full_dataset) - n_val
                train_ds, val_ds = random_split(full_dataset, [n_train, n_val])
                val_ds_no_aug = DrumDatasetDirectory(train_path, augmentor=None)
                val_indices = val_ds.indices
                val_subset = torch.utils.data.Subset(val_ds_no_aug, val_indices)

                train_loader = DataLoader(
                    train_ds, batch_size=args.batch_size,
                    shuffle=True, num_workers=args.num_workers, pin_memory=True
                )
                val_loader = DataLoader(
                    val_subset, batch_size=args.batch_size,
                    shuffle=False, num_workers=args.num_workers, pin_memory=True
                )

            # Compute pos_weight for directory mode
            frame_pos_weight = compute_pos_weight(train_loader, device, mode="frame")
            onset_pos_weight = compute_pos_weight(train_loader, device, mode="onset")
    else:
        raise ValueError("Must specify either --use_hf or --train_tar")

    # Loss functions
    frame_criterion = nn.BCEWithLogitsLoss(pos_weight=frame_pos_weight)
    # V2.2: Use onset-specific alpha (not frame-level)
    onset_alpha = onset_alpha_from_pos_weight(onset_pos_weight)
    onset_criterion = FocalLoss(gamma=2.0, alpha=onset_alpha)

    # Analysis-by-synthesis loss
    abs_loss_fn = None
    if args.use_abs:
        from abs_loss import AnalysisBySynthesisLoss, load_oneshot_bank
        print("\n  Setting up Analysis-by-Synthesis loss...")
        oneshot_bank = load_oneshot_bank(
            args.oneshots_dir, CLASS_NAMES,
            sample_rate=SAMPLE_RATE, device=device
        )
        abs_loss_fn = AnalysisBySynthesisLoss(
            oneshot_bank, num_classes=NUM_CLASSES,
            sample_rate=SAMPLE_RATE, frame_rate=TARGET_FRAME_RATE
        ).to(device)

    # Optimizer with differential learning rate
    encoder_params = [p for p in model.beats.parameters() if p.requires_grad]
    head_params = list(model.gru.parameters()) + \
                  list(model.frame_head.parameters()) + \
                  list(model.onset_conv1.parameters()) + \
                  list(model.onset_bn.parameters()) + \
                  list(model.onset_drop.parameters()) + \
                  list(model.onset_conv2.parameters())

    param_groups = [
        {"params": head_params, "lr": args.lr},
    ]
    if encoder_params:
        param_groups.append({
            "params": encoder_params,
            "lr": args.lr * args.encoder_lr_mult,
        })

    optimizer = optim.AdamW(param_groups, weight_decay=args.weight_decay)

    # Scheduler with warmup
    try:
        steps_per_epoch = len(train_loader)
    except TypeError:
        steps_per_epoch = args.total_segments // args.batch_size
        print(f"  WebDataset mode: estimated {steps_per_epoch} steps/epoch")

    cosine_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=steps_per_epoch * 10, T_mult=2, eta_min=1e-6
    )
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0,
        total_iters=args.warmup_steps
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_steps]
    )

    scaler = torch.amp.GradScaler(enabled=(device == 'cuda'))

    # Resume
    start_epoch = 0
    best_onset_f1 = 0
    if args.resume and os.path.exists(args.resume):
        start_epoch, prev_metrics = load_checkpoint(
            args.resume, model, optimizer, scheduler, scaler
        )
        best_onset_f1 = prev_metrics.get("onset_f1_macro", 0)
        start_epoch += 1

    # Training loop
    patience_counter = 0
    print(f"\n{'='*60}")
    print(f"Drum Transcription V2.2")
    print(f"  Classes: {NUM_CLASSES} ({', '.join(CLASS_NAMES)})")
    print(f"  Onset weight: {args.onset_weight}")
    print(f"  AbS loss: {'enabled' if args.use_abs else 'disabled'}")
    if args.use_abs:
        print(f"  AbS weight: {args.abs_weight} (warmup: {args.abs_warmup_epochs} epochs)")
    print(f"  Starting from epoch {start_epoch}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        # Compute effective AbS weight (ramp up after warmup)
        effective_abs_weight = 0.0
        if args.use_abs and epoch >= args.abs_warmup_epochs:
            effective_abs_weight = args.abs_weight

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            frame_criterion, onset_criterion,
            device, args.grad_clip, epoch,
            onset_weight=args.onset_weight,
            abs_loss_fn=abs_loss_fn,
            abs_weight=effective_abs_weight,
        )

        val_metrics = validate(
            model, val_loader, frame_criterion, onset_criterion, device,
            onset_weight=args.onset_weight,
            abs_loss_fn=abs_loss_fn,
            abs_weight=effective_abs_weight,
        )

        all_metrics = {**train_metrics, **val_metrics}

        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{args.epochs-1}")
        abs_str = f", abs: {all_metrics['train_abs_loss']:.4f}" if args.use_abs else ""
        print(f"  Train loss: {all_metrics['train_loss']:.4f} "
              f"(frame: {all_metrics['train_frame_loss']:.4f}, "
              f"onset: {all_metrics['train_onset_loss']:.4f}{abs_str})")
        print(f"  Val loss:   {all_metrics['val_loss']:.4f}")
        print(f"  Onset F1 (macro, tolerant): {all_metrics['onset_f1_macro']:.4f}")
        print(f"  Onset F1 (macro, raw):      {all_metrics.get('onset_f1_raw_macro', 0):.4f}")
        print(f"  Frame F1 (macro):           {all_metrics['frame_f1_macro']:.4f}")
        print(f"  Per-class onset F1 (tolerant):")
        for name in CLASS_NAMES:
            f1 = all_metrics.get(f"onset_f1_{name}", 0)
            print(f"    {name:10s}: {f1:.4f}")

        is_best = all_metrics["onset_f1_macro"] > best_onset_f1
        if is_best:
            best_onset_f1 = all_metrics["onset_f1_macro"]
            patience_counter = 0
        else:
            patience_counter += 1

        save_checkpoint(
            model, optimizer, scheduler, scaler, epoch,
            all_metrics, args.save_dir, is_best
        )

        if patience_counter >= args.patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {args.patience} epochs)")
            break

    print(f"\nTraining complete. Best onset F1 (macro, tolerant): {best_onset_f1:.4f}")
    print(f"Checkpoints saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
