#!/usr/bin/env python3
"""
drum_train_v2.1.py — Drum Transcription Training (BEATs + BiGRU + Dual-Head)

Architecture:
  Raw audio (16kHz, 8s = 128,000 samples)
    → BEATs encoder (frozen/partial unfreeze) → (B, ~400, 768)
    → 2-layer BiGRU (768 → 384×2 = 768)
    → Interpolate to 100Hz frame rate → (B, 800, 768)
    → Frame head (768 → 384 → 9)
    → Onset head (768 → 192 → 9)

Key improvements over v2:
  - BEATs (AudioSet-trained SED model) replaces MERT/WavLM
  - 8s context (4 bars @ 120 BPM) replaces 3s
  - Dual-head (frame + onset) with focal loss for onsets
  - Layer-wise encoder freeze (not all-or-nothing)
  - CosineAnnealingWarmRestarts scheduler
  - Gradient clipping, early stopping, differential LR
  - WebDataset tar loading (no H5)
  - Data augmentation: gain, pitch shift, time shift, one-shot mixing, noise
  - Per-class macro F1 + per-class breakdown logging
  - Full checkpoint resume (model + optimizer + scheduler + scaler)

Usage:
  # First time — download BEATs checkpoint:
  #   wget https://valle.blob.core.windows.net/share/BEATs/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt
  #
  # Train:
  python drum_train_v2.1.py \\
    --train_tar /path/to/train.tar \\
    --val_tar /path/to/val.tar \\
    --beats_ckpt /path/to/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \\
    --epochs 100 --batch_size 4 --lr 5e-4

  # Resume:
  python drum_train_v2.1.py \\
    --train_tar /path/to/train.tar \\
    --val_tar /path/to/val.tar \\
    --beats_ckpt /path/to/BEATs_iter3_plus.pt \\
    --resume checkpoints_v2.1/ckpt_latest.pt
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

# ============================================================
# BEATs MODEL LOADING
# ============================================================
# BEATs requires its source files (BEATs.py, backbone.py) from:
#   https://github.com/microsoft/unilm/tree/master/beats
#
# Place them in the same directory as this script, or set BEATS_DIR:
#   export BEATS_DIR=/path/to/beats/

BEATS_DIR = os.environ.get("BEATS_DIR", os.path.dirname(os.path.abspath(__file__)))
if BEATS_DIR not in sys.path:
    sys.path.insert(0, BEATS_DIR)


def load_beats_encoder(checkpoint_path: str, device: str = "cpu"):
    """Load pretrained BEATs model from checkpoint."""
    from BEATs import BEATs, BEATsConfig

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = BEATsConfig(ckpt['cfg'])
    model = BEATs(cfg)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()

    # Print model info
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  BEATs loaded: {n_params:.1f}M params, embed_dim={cfg.encoder_embed_dim}")

    return model, cfg


# ============================================================
# CONFIG
# ============================================================

SAMPLE_RATE = 16000
CLIP_DURATION = 8.0  # 4 bars at 120 BPM
CLIP_SAMPLES = int(CLIP_DURATION * SAMPLE_RATE)  # 128,000
TARGET_FRAME_RATE = 100  # 100 Hz → 10ms frames
FRAMES_PER_CLIP = int(CLIP_DURATION * TARGET_FRAME_RATE)  # 800

NUM_CLASSES = 9
CLASS_NAMES = [
    "kick", "snare", "hi-hat-closed", "hi-hat-open",
    "tom-low", "tom-mid", "tom-high", "crash", "ride"
]

# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance in onset detection."""

    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # per-class weights, shape (C,)
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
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
    """Online data augmentation for drum audio.

    Augmentations:
      1. Random gain (0.7–1.3×)
      2. Pitch shift (±2 semitones)
      3. Time stretch (0.9–1.1×)
      4. Additive noise (20–40 dB SNR, emphasis on 3–5 kHz)
      5. Random EQ (bandpass filter sweep)
    """

    def __init__(self, sample_rate=16000, p=0.5):
        self.sr = sample_rate
        self.p = p  # probability of applying each augmentation

    def __call__(self, audio: np.ndarray, onsets: np.ndarray, frames: np.ndarray):
        """
        Args:
            audio: (samples,) float32
            onsets: (T, 9) float32
            frames: (T, 9) float32

        Returns:
            augmented audio, onsets, frames (onsets/frames may shift with time stretch)
        """
        if random.random() < self.p:
            audio = self._random_gain(audio)

        if random.random() < self.p * 0.5:  # less frequent
            audio = self._add_noise(audio)

        if random.random() < self.p * 0.3:
            audio, onsets, frames = self._time_stretch(audio, onsets, frames)

        if random.random() < self.p * 0.3:
            audio = self._pitch_shift(audio)

        return audio, onsets, frames

    def _random_gain(self, audio):
        gain = random.uniform(0.7, 1.3)
        return audio * gain

    def _add_noise(self, audio):
        """Add noise with emphasis on 3-5kHz range (prominent for human ear)."""
        snr_db = random.uniform(20, 40)
        signal_power = np.mean(audio ** 2) + 1e-10
        noise_power = signal_power / (10 ** (snr_db / 10))

        noise = np.random.randn(len(audio)).astype(np.float32) * np.sqrt(noise_power)

        # Optionally emphasize 3-5kHz
        if random.random() < 0.5:
            try:
                import scipy.signal as sig
                # Bandpass 3-5kHz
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
        """Time stretch audio and adjust labels."""
        try:
            import librosa
            rate = random.uniform(0.9, 1.1)
            stretched = librosa.effects.time_stretch(audio, rate=rate)

            # Adjust to target length
            target_len = len(audio)
            if len(stretched) > target_len:
                stretched = stretched[:target_len]
            elif len(stretched) < target_len:
                stretched = np.pad(stretched, (0, target_len - len(stretched)))

            # Adjust labels
            target_frames = onsets.shape[0]
            if rate != 1.0:
                new_t = int(target_frames / rate)
                # Resize labels
                onsets_resized = np.zeros_like(onsets)
                frames_resized = np.zeros_like(frames)
                for c in range(onsets.shape[1]):
                    onsets_resized[:, c] = np.interp(
                        np.linspace(0, 1, target_frames),
                        np.linspace(0, 1, new_t),
                        onsets[:min(new_t, onsets.shape[0]), c]
                    ) if new_t <= onsets.shape[0] else onsets[:, c]
                    frames_resized[:, c] = np.interp(
                        np.linspace(0, 1, target_frames),
                        np.linspace(0, 1, new_t),
                        frames[:min(new_t, frames.shape[0]), c]
                    ) if new_t <= frames.shape[0] else frames[:, c]
                # Re-binarize onsets (they should be sharp)
                onsets_resized = (onsets_resized > 0.5).astype(np.float32)
                return stretched, onsets_resized, frames_resized

            return stretched, onsets, frames
        except Exception:
            return audio, onsets, frames

    def _pitch_shift(self, audio):
        """Pitch shift ±2 semitones."""
        try:
            import librosa
            steps = random.uniform(-2, 2)
            shifted = librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=steps)
            return shifted
        except Exception:
            return audio


# ============================================================
# WEBDATASET LOADER
# ============================================================

def create_webdataset_loader(tar_path, batch_size, num_workers=4,
                             shuffle=True, augmentor=None):
    """Create DataLoader from WebDataset tar file.

    Each sample in the tar contains:
      {key}.audio.npy   — (128000,) float32
      {key}.onsets.npy   — (800, 9) float32
      {key}.frames.npy   — (800, 9) float32
    """
    import webdataset as wds

    def process_sample(sample):
        audio = np.frombuffer(sample["audio.npy"], dtype=np.float32).copy()
        # Handle npy files properly
        audio = np.load(
            __import__('io').BytesIO(sample["audio.npy"])
        ).astype(np.float32)
        onsets = np.load(
            __import__('io').BytesIO(sample["onsets.npy"])
        ).astype(np.float32)
        frames = np.load(
            __import__('io').BytesIO(sample["frames.npy"])
        ).astype(np.float32)

        # Ensure correct shapes
        if audio.shape[0] != CLIP_SAMPLES:
            if audio.shape[0] > CLIP_SAMPLES:
                audio = audio[:CLIP_SAMPLES]
            else:
                audio = np.pad(audio, (0, CLIP_SAMPLES - audio.shape[0]))

        if onsets.shape[0] != FRAMES_PER_CLIP:
            onsets_new = np.zeros((FRAMES_PER_CLIP, NUM_CLASSES), dtype=np.float32)
            onsets_new[:min(onsets.shape[0], FRAMES_PER_CLIP)] = onsets[:FRAMES_PER_CLIP]
            onsets = onsets_new
        if frames.shape[0] != FRAMES_PER_CLIP:
            frames_new = np.zeros((FRAMES_PER_CLIP, NUM_CLASSES), dtype=np.float32)
            frames_new[:min(frames.shape[0], FRAMES_PER_CLIP)] = frames[:FRAMES_PER_CLIP]
            frames = frames_new

        # Apply augmentation
        if augmentor is not None:
            audio, onsets, frames = augmentor(audio, onsets, frames)

        return {
            "audio": torch.from_numpy(audio),
            "onsets": torch.from_numpy(onsets),
            "frames": torch.from_numpy(frames),
        }

    dataset = (
        wds.WebDataset(tar_path)
        .shuffle(1000 if shuffle else 0)
        .map(process_sample)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return loader


# Fallback: directory-based dataset for development/testing
class DrumDatasetDirectory(torch.utils.data.Dataset):
    """Load pre-segmented .npz files from a directory.

    Each .npz file contains:
      'audio': (128000,) float32
      'onsets': (800, 9) float32
      'frames': (800, 9) float32
    """

    def __init__(self, data_dir, augmentor=None):
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("*.npz"))
        self.augmentor = augmentor
        print(f"  Found {len(self.files)} samples in {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        audio = data['audio'].astype(np.float32)
        onsets = data['onsets'].astype(np.float32)
        frames = data['frames'].astype(np.float32)

        # Pad/trim
        if audio.shape[0] != CLIP_SAMPLES:
            if audio.shape[0] > CLIP_SAMPLES:
                audio = audio[:CLIP_SAMPLES]
            else:
                audio = np.pad(audio, (0, CLIP_SAMPLES - audio.shape[0]))

        if self.augmentor is not None:
            audio, onsets, frames = self.augmentor(audio, onsets, frames)

        return {
            "audio": torch.from_numpy(audio),
            "onsets": torch.from_numpy(onsets),
            "frames": torch.from_numpy(frames),
        }


# ============================================================
# MODEL
# ============================================================

class DrumTranscriberV21(nn.Module):
    """
    BEATs + BiGRU + Dual-Head drum transcription model.

    BEATs encoder produces features at ~100Hz (10ms frame shift).
    For 8s input: 128,000 samples → ~800 frames → 768-dim features.
    BiGRU refines temporal context.
    Two heads: frame-level activation + onset detection.
    """

    def __init__(self, beats_model, num_classes=9, gru_hidden=384,
                 gru_layers=2, dropout=0.15):
        super().__init__()
        self.beats = beats_model
        self.encoder_dim = 768  # BEATs output dim
        self.num_classes = num_classes

        # BiGRU for temporal modeling (384×2 = 768 output)
        self.gru = nn.GRU(
            input_size=self.encoder_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0,
        )

        gru_out_dim = gru_hidden * 2  # bidirectional

        # Frame head — sustained drum activity
        self.frame_head = nn.Sequential(
            nn.Linear(gru_out_dim, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden, num_classes),
        )

        # Onset head — sharp transient detection
        self.onset_head = nn.Sequential(
            nn.Linear(gru_out_dim, gru_hidden // 2),
            nn.LayerNorm(gru_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden // 2, num_classes),
        )

    def freeze_encoder(self, freeze_layers: int = -1):
        """
        Freeze BEATs encoder layers.
        -1 = freeze all, 0 = freeze none, N = freeze first N layers.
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
            # Freeze patch embedding + first N transformer layers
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
        Args:
            waveform: (B, T) raw audio at 16kHz

        Returns:
            frame_logits: (B, target_frames, num_classes)
            onset_logits: (B, target_frames, num_classes)
        """
        # BEATs extract_features: internally computes fbank, patches, transformer
        features, _ = self.beats.extract_features(waveform)
        # features: (B, T_enc, 768)

        # BiGRU
        gru_out, _ = self.gru(features)
        # gru_out: (B, T_enc, 768)

        # Interpolate to target frame rate (100Hz)
        target_frames = int(waveform.shape[1] / SAMPLE_RATE * TARGET_FRAME_RATE)
        if gru_out.shape[1] != target_frames:
            gru_out = F.interpolate(
                gru_out.transpose(1, 2),
                size=target_frames,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)

        # Heads
        frame_logits = self.frame_head(gru_out)
        onset_logits = self.onset_head(gru_out)

        return frame_logits, onset_logits


# ============================================================
# METRICS
# ============================================================

def compute_metrics(onset_preds, onset_targets, frame_preds, frame_targets,
                    threshold=0.5):
    """Compute per-class and macro F1 scores."""
    # Binarize predictions
    onset_pred_bin = (onset_preds > threshold).astype(np.float32)
    frame_pred_bin = (frame_preds > threshold).astype(np.float32)

    metrics = {}

    # Per-class onset F1
    per_class_onset_f1 = []
    per_class_frame_f1 = []
    for i, name in enumerate(CLASS_NAMES):
        o_f1 = f1_score(onset_targets[:, i], onset_pred_bin[:, i],
                        zero_division=0)
        f_f1 = f1_score(frame_targets[:, i], frame_pred_bin[:, i],
                        zero_division=0)
        per_class_onset_f1.append(o_f1)
        per_class_frame_f1.append(f_f1)
        metrics[f"onset_f1_{name}"] = o_f1
        metrics[f"frame_f1_{name}"] = f_f1

    metrics["onset_f1_macro"] = np.mean(per_class_onset_f1)
    metrics["frame_f1_macro"] = np.mean(per_class_frame_f1)

    # Overall (flatten all classes)
    metrics["onset_f1_micro"] = f1_score(
        onset_targets.flatten(), onset_pred_bin.flatten(), zero_division=0
    )
    metrics["frame_f1_micro"] = f1_score(
        frame_targets.flatten(), frame_pred_bin.flatten(), zero_division=0
    )

    return metrics


# ============================================================
# TRAINING LOOP
# ============================================================

def train_one_epoch(model, loader, optimizer, scheduler, scaler,
                    frame_criterion, onset_criterion,
                    device, grad_clip=1.0, epoch=0):
    model.train()
    total_loss = 0
    total_frame_loss = 0
    total_onset_loss = 0
    n_batches = 0

    pbar = tqdm(loader, desc=f"Train Epoch {epoch}")
    for batch in pbar:
        audio = batch["audio"].to(device)       # (B, 128000)
        onsets = batch["onsets"].to(device)      # (B, 800, 9)
        frames = batch["frames"].to(device)      # (B, 800, 9)

        optimizer.zero_grad()

        with autocast(device_type='cuda', enabled=(device != 'cpu')):
            frame_logits, onset_logits = model(audio)

            # Ensure matching temporal dimension
            T = min(frame_logits.shape[1], frames.shape[1])
            frame_logits = frame_logits[:, :T, :]
            onset_logits = onset_logits[:, :T, :]
            frames_t = frames[:, :T, :]
            onsets_t = onsets[:, :T, :]

            f_loss = frame_criterion(frame_logits, frames_t)
            o_loss = onset_criterion(frame_logits, onsets_t)
            loss = f_loss + 0.5 * o_loss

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
        n_batches += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "f_loss": f"{f_loss.item():.4f}",
            "o_loss": f"{o_loss.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
        })

    return {
        "train_loss": total_loss / max(n_batches, 1),
        "train_frame_loss": total_frame_loss / max(n_batches, 1),
        "train_onset_loss": total_onset_loss / max(n_batches, 1),
    }


@torch.no_grad()
def validate(model, loader, frame_criterion, onset_criterion, device):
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

        with autocast(device_type='cuda', enabled=(device != 'cpu')):
            frame_logits, onset_logits = model(audio)

            T = min(frame_logits.shape[1], frames.shape[1])
            frame_logits = frame_logits[:, :T, :]
            onset_logits = onset_logits[:, :T, :]
            frames_t = frames[:, :T, :]
            onsets_t = onsets[:, :T, :]

            f_loss = frame_criterion(frame_logits, frames_t)
            o_loss = onset_criterion(onset_logits, onsets_t)
            loss = f_loss + 0.5 * o_loss

        total_loss += loss.item()
        n_batches += 1

        # Collect predictions for metrics
        all_onset_preds.append(torch.sigmoid(onset_logits).cpu().numpy().reshape(-1, NUM_CLASSES))
        all_onset_targets.append(onsets_t.cpu().numpy().reshape(-1, NUM_CLASSES))
        all_frame_preds.append(torch.sigmoid(frame_logits).cpu().numpy().reshape(-1, NUM_CLASSES))
        all_frame_targets.append(frames_t.cpu().numpy().reshape(-1, NUM_CLASSES))

    # Compute metrics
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
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    # Always save latest
    latest_path = os.path.join(save_dir, "ckpt_latest.pt")
    torch.save(state, latest_path)

    # Save best
    if is_best:
        best_path = os.path.join(save_dir, "ckpt_best.pt")
        torch.save(state, best_path)
        print(f"  ★ New best model saved (onset_f1_macro={metrics.get('onset_f1_macro', 0):.4f})")

    # Save periodic
    if (epoch + 1) % 10 == 0:
        periodic_path = os.path.join(save_dir, f"ckpt_epoch_{epoch+1}.pt")
        torch.save(state, periodic_path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None):
    print(f"  Resuming from: {path}")
    ckpt = torch.load(path, map_location='cpu', weights_only=False)

    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    epoch = ckpt.get("epoch", 0)
    metrics = ckpt.get("metrics", {})
    print(f"  Resumed at epoch {epoch}, "
          f"best onset_f1={metrics.get('onset_f1_macro', 'N/A')}")
    return epoch, metrics


# ============================================================
# MAIN
# ============================================================

def compute_pos_weight(loader, device, max_batches=50):
    """Auto-compute positive class weights from dataset."""
    print("  Computing class weights...")
    pos_counts = np.zeros(NUM_CLASSES)
    total_counts = 0

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        frames = batch["frames"].numpy()
        pos_counts += frames.reshape(-1, NUM_CLASSES).sum(axis=0)
        total_counts += frames.reshape(-1, NUM_CLASSES).shape[0]

    neg_counts = total_counts - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-6)
    pos_weight = np.clip(pos_weight, 1.0, 50.0)

    print(f"  Class weights (pos/neg ratio):")
    for name, w in zip(CLASS_NAMES, pos_weight):
        print(f"    {name}: {w:.1f}")

    return torch.FloatTensor(pos_weight).to(device)


def main():
    parser = argparse.ArgumentParser(description="Drum Transcription V2.1 Training")

    # Data
    parser.add_argument("--train_tar", type=str, required=True,
                        help="Path to training WebDataset tar or directory of .npz")
    parser.add_argument("--val_tar", type=str, default=None,
                        help="Path to validation tar/dir. If None, splits from train.")
    parser.add_argument("--val_split", type=float, default=0.2,
                        help="Validation split ratio (if no separate val set)")

    # BEATs
    parser.add_argument("--beats_ckpt", type=str, required=True,
                        help="Path to BEATs pretrained checkpoint (.pt)")
    parser.add_argument("--freeze_layers", type=int, default=-1,
                        help="BEATs layers to freeze: -1=all, 0=none, N=first N")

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

    # Augmentation
    parser.add_argument("--aug_prob", type=float, default=0.5,
                        help="Per-augmentation probability")
    parser.add_argument("--no_augment", action="store_true",
                        help="Disable augmentation")

    # Checkpointing
    parser.add_argument("--save_dir", type=str, default="./checkpoints_v2.1")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")

    # Hardware
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None,
                        help="Device (auto-detect if not set)")

    args = parser.parse_args()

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
    model = DrumTranscriberV21(beats_model, num_classes=NUM_CLASSES)
    model.freeze_encoder(args.freeze_layers)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Total params: {total_params:.1f}M, Trainable: {trainable_params:.1f}M")

    # Data loaders
    augmentor = DrumAugmentor(SAMPLE_RATE, args.aug_prob) if not args.no_augment else None

    train_path = args.train_tar
    if train_path.endswith('.tar'):
        train_loader = create_webdataset_loader(
            train_path, args.batch_size, args.num_workers,
            shuffle=True, augmentor=augmentor
        )
        if args.val_tar:
            val_loader = create_webdataset_loader(
                args.val_tar, args.batch_size, args.num_workers,
                shuffle=False, augmentor=None
            )
        else:
            raise ValueError("WebDataset mode requires separate --val_tar")
    else:
        # Directory mode (development)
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
            # Remove augmentation from val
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

    # Compute pos_weight for BCE loss
    pos_weight = compute_pos_weight(train_loader, device)

    # Loss functions
    frame_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    onset_criterion = FocalLoss(gamma=2.0)

    # Optimizer with differential learning rate
    encoder_params = [p for p in model.beats.parameters() if p.requires_grad]
    head_params = list(model.gru.parameters()) + \
                  list(model.frame_head.parameters()) + \
                  list(model.onset_head.parameters())

    param_groups = [
        {"params": head_params, "lr": args.lr},
    ]
    if encoder_params:
        param_groups.append({
            "params": encoder_params,
            "lr": args.lr * args.encoder_lr_mult,
        })

    optimizer = optim.AdamW(param_groups, weight_decay=args.weight_decay)

    # Scheduler
    # Estimate steps per epoch (for directory mode; for WebDataset, we approximate)
    try:
        steps_per_epoch = len(train_loader)
    except TypeError:
        steps_per_epoch = 500  # estimate for WebDataset (unknown length)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=steps_per_epoch * 10, T_mult=2, eta_min=1e-6
    )

    scaler = GradScaler(enabled=(device == 'cuda'))

    # Resume
    start_epoch = 0
    best_onset_f1 = 0
    if args.resume and os.path.exists(args.resume):
        start_epoch, prev_metrics = load_checkpoint(
            args.resume, model, optimizer, scheduler, scaler
        )
        best_onset_f1 = prev_metrics.get("onset_f1_macro", 0)
        start_epoch += 1  # Start from next epoch

    # Training loop
    patience_counter = 0
    print(f"\n{'='*60}")
    print(f"Starting training from epoch {start_epoch}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            frame_criterion, onset_criterion,
            device, args.grad_clip, epoch
        )

        # Validate
        val_metrics = validate(
            model, val_loader, frame_criterion, onset_criterion, device
        )

        # Combine metrics
        all_metrics = {**train_metrics, **val_metrics}

        # Print summary
        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{args.epochs-1}")
        print(f"  Train loss: {all_metrics['train_loss']:.4f} "
              f"(frame: {all_metrics['train_frame_loss']:.4f}, "
              f"onset: {all_metrics['train_onset_loss']:.4f})")
        print(f"  Val loss:   {all_metrics['val_loss']:.4f}")
        print(f"  Onset F1 (macro): {all_metrics['onset_f1_macro']:.4f}")
        print(f"  Frame F1 (macro): {all_metrics['frame_f1_macro']:.4f}")
        print(f"  Per-class onset F1:")
        for name in CLASS_NAMES:
            f1 = all_metrics.get(f"onset_f1_{name}", 0)
            print(f"    {name:15s}: {f1:.4f}")

        # Checkpointing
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

        # Early stopping
        if patience_counter >= args.patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {args.patience} epochs)")
            break

    print(f"\nTraining complete. Best onset F1 (macro): {best_onset_f1:.4f}")
    print(f"Checkpoints saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
