#!/usr/bin/env python3
"""
drum_train_v2.1.1.py — Drum Transcription Training (BEATs + BiGRU + Dual-Head)

Changes from v2.1.0:
  - FIX: pos_weight cap lowered 50 → 10 (prevents float16 overflow → NaN)
  - FIX: loss computed in float32 inside autocast blocks
  - FIX: removed duplicate compute_pos_weight call that consumed training samples
  - FIX: validate() now uses get_autocast_context() (was hardcoded cuda)
  - FIX: validate() loss weighting matches training (was inconsistent)
  - FIX: _time_stretch had undefined variable `new_t` — rewritten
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
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  BEATs loaded: {n_params:.1f}M params, embed_dim={cfg.encoder_embed_dim}")

    return model, cfg


# ============================================================
# CONFIG
# ============================================================

SAMPLE_RATE = 16000
CLIP_DURATION = 8.0
CLIP_SAMPLES = int(CLIP_DURATION * SAMPLE_RATE)  # 128,000
TARGET_FRAME_RATE = 100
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
        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None
        self.reduction = reduction

    def forward(self, logits, targets):
        # We must cast to float32 to prevent FP16 NaN explosion in Focal Loss
        logits = logits.float()
        targets = targets.float()
        
        # Numerically stable Focal Loss using log-sigmoid
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce)  # Equivalent to pt = p_t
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

    # FIX: completely rewritten — old version referenced undefined `new_t`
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
                    # Relocate onset spikes
                    onset_indices = np.where(onsets[:, c] > 0.5)[0]
                    for idx in onset_indices:
                        new_idx = int(round(idx / rate))
                        if 0 <= new_idx < target_frames:
                            new_onsets[new_idx, c] = 1.0

                    # Interpolate frame activations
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
        oneshot_map = {
            "Kick":       ["kick"],
            "Snare":      ["snare"],
            "Clap":       ["snare"],
            "ClosedHat":  ["hi-hat-closed"],
            "OpenHat":    ["hi-hat-open"],
            "HiHat":      ["hi-hat-closed"],
            "Tom":        ["tom-low", "tom-mid", "tom-high"],
            "Crash":      ["crash"],
            "Cymbal":     ["crash"],
            "Ride":       ["ride"],
            "Rim":        ["snare"],
            "Shaker":     ["hi-hat-closed"],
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
# WEBDATASET LOADER
# ============================================================

def process_sample_fn(sample):
    import io
    npz = np.load(io.BytesIO(sample["npz"]))
    audio = npz["audio"].astype(np.float32)
    onsets = npz["onsets"].astype(np.float32)
    frames = npz["frames"].astype(np.float32)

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

    return audio, onsets, frames

class AugmentMap:
    def __init__(self, augmentor):
        self.augmentor = augmentor
        
    def __call__(self, tup):
        audio, onsets, frames = tup
        if self.augmentor is not None:
            audio, onsets, frames = self.augmentor(audio, onsets, frames)
            
        return {
            "audio": torch.from_numpy(audio),
            "onsets": torch.from_numpy(onsets),
            "frames": torch.from_numpy(frames),
        }

def create_webdataset_loader(tar_path, batch_size, num_workers=4,
                             shuffle=True, augmentor=None):
    import webdataset as wds
    import glob as glob_module

    # Expand shell globs that WebDataset can't handle natively
    if isinstance(tar_path, str):
        if tar_path.startswith("hf://"):
            # WebDataset natively supports http/https but we need to resolve the hf:// shorthands
            # Format expected: hf://datasets/username/repo/path/to/shard_{0000..0100}.tar
            # Actually, WebDataset can pipe curl directly from HuggingFace if the repo is public.
            # If private, we need to pass headers. The easiest supported way is using fsspec.
            pass # Fsspec will be handled automatically by WebDataset if fsspec is installed

        elif '*' in tar_path:
            tar_path = sorted(glob_module.glob(tar_path))
            if not tar_path:
                raise FileNotFoundError(f"No files matched glob pattern")
            print(f"  Expanded glob to {len(tar_path)} shards")

    dataset = (
        wds.WebDataset(tar_path, empty_check=False)
        .shuffle(1000 if shuffle else 0)
        .map(process_sample_fn)
        .map(AugmentMap(augmentor))
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return loader


class DrumDatasetDirectory(torch.utils.data.Dataset):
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
    def __init__(self, beats_model, num_classes=9, gru_hidden=384,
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

        self.frame_head = nn.Sequential(
            nn.Linear(gru_out_dim, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden, num_classes),
        )

        self.onset_head = nn.Sequential(
            nn.Linear(gru_out_dim, gru_hidden // 2),
            nn.LayerNorm(gru_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden // 2, num_classes),
        )

    def freeze_encoder(self, freeze_layers: int = -1):
        if freeze_layers == -1:
            for p in self.beats.parameters():
                p.requires_grad = False
            print("  Froze ALL BEATs encoder layers")
        elif freeze_layers == 0:
            for p in self.beats.parameters():
                p.requires_grad = True
            print("  All BEATs encoder layers trainable")
        else:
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
        with torch.no_grad():
            with torch.autocast(device_type=waveform.device.type, enabled=False):
                waveform = waveform.float()
                padding_mask = torch.zeros(
                    waveform.shape[0], waveform.shape[1], 
                    dtype=torch.bool, device=waveform.device
                )
                # Use extract_features explicitly, as the BEATs implementation lacks forward()
                beats_out, _ = self.beats.extract_features(waveform, padding_mask=padding_mask)

        # BEATs output shape: (B, T, D)
        x = beats_out
        
        # Explicitly force GRU into float32 to prevent NaN overflow on long sequences
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            gru_out, _ = self.gru(x)
            frame_logits = self.frame_head(gru_out)
            onset_logits = self.onset_head(gru_out)

        return frame_logits, onset_logits


# ============================================================
# METRICS
# ============================================================

def compute_metrics(onset_preds, onset_targets, frame_preds, frame_targets,
                    threshold=0.5):
    onset_pred_bin = (onset_preds > threshold).astype(np.float32)
    frame_pred_bin = (frame_preds > threshold).astype(np.float32)

    metrics = {}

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

def get_autocast_context(device):
    """Return appropriate autocast context. Only enables on CUDA."""
    if device == 'cuda' or (isinstance(device, str) and device.startswith('cuda:')):
        return torch.amp.autocast(device_type='cuda', enabled=True)
    else:
        return torch.amp.autocast(device_type='cpu', enabled=False)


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

            # FIX: compute losses in float32 to prevent fp16 overflow with large pos_weight
            f_loss = frame_criterion(frame_logits.float(), frames_t.float())
            o_loss = onset_criterion(onset_logits.float(), onsets_t.float())
            loss = f_loss + 50.0 * o_loss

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

        # FIX: was hardcoded torch.cuda.amp.autocast — breaks on MPS/CPU
        with get_autocast_context(device):
            frame_logits, onset_logits = model(audio)

            T = min(frame_logits.shape[1], frames.shape[1])
            frame_logits = frame_logits[:, :T, :]
            onset_logits = onset_logits[:, :T, :]
            frames_t = frames[:, :T, :]
            onsets_t = onsets[:, :T, :]

            # FIX: compute losses in float32
            f_loss = frame_criterion(frame_logits.float(), frames_t.float())
            o_loss = onset_criterion(onset_logits.float(), onsets_t.float())
            # FIX: match training weighting (was f_loss + o_loss)
            loss = f_loss + 50.0 * o_loss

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
    # FIX: cap at 10 instead of 50 — prevents fp16 overflow → NaN
    pos_weight = np.clip(pos_weight, 1.0, 10.0)

    print(f"  Class weights (pos/neg ratio):")
    for name, w in zip(CLASS_NAMES, pos_weight):
        print(f"    {name}: {w:.1f}")

    return torch.FloatTensor(pos_weight).to(device)


def onset_alpha_from_pos_weight(pos_weight_tensor):
    """Convert pos_weight (neg/pos ratio) to focal loss alpha (0-1 range)."""
    alpha = pos_weight_tensor / (1.0 + pos_weight_tensor)
    return alpha


def main():
    parser = argparse.ArgumentParser(description="Drum Transcription V2.1 Training")

    # Data
    parser.add_argument("--train_tar", type=str, required=True,
                        help="Path to training WebDataset tar or directory of .npz")
    parser.add_argument("--total_segments", type=int, default=198000,
                        help="Total number of segments in WebDataset (for lr scheduler fallback)")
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

    parser.add_argument("--warmup_steps", type=int, default=500,
                        help="Linear LR warmup steps")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    # Augmentation
    parser.add_argument("--aug_prob", type=float, default=0.5,
                        help="Per-augmentation probability")
    parser.add_argument("--no_augment", action="store_true",
                        help="Disable augmentation")
    parser.add_argument("--oneshots_dir", type=str, default="/Volumes/T7/dataset/drum/drumoneshots",
                        help="Path to drum one-shots for online mixing")

    # Checkpointing
    parser.add_argument("--save_dir", type=str, default="./checkpoints_v2.1")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")

    # Hardware
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None,
                        help="Device (auto-detect if not set)")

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
    model = DrumTranscriberV21(beats_model, num_classes=NUM_CLASSES)
    model.freeze_encoder(args.freeze_layers)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Total params: {total_params:.1f}M, Trainable: {trainable_params:.1f}M")

    # Data loaders
    if not args.no_augment and args.oneshots_dir and not os.path.exists(args.oneshots_dir):
        print(f"⚠️  WARNING: One-shots dir '{args.oneshots_dir}' not found! Augmentations will run without them.")
        
    augmentor = DrumAugmentor(SAMPLE_RATE, args.aug_prob, args.oneshots_dir) if not args.no_augment else None

    train_path = args.train_tar

    is_webdataset = (
        isinstance(train_path, list) or
        train_path.endswith('.tar') or 
        '*.tar' in train_path or 
        '{' in train_path or
        train_path.startswith('http') or
        train_path.startswith('hf://')
    )

    # FIX: pos_weight is now computed exactly once, inside each branch,
    # instead of a second time outside the if/else (which consumed training samples).
    if is_webdataset:
        print("  Creating weight-computation loader (separate from training)...")
        weight_loader = create_webdataset_loader(
            train_path, args.batch_size, args.num_workers,
            shuffle=True, augmentor=None
        )
        pos_weight = compute_pos_weight(weight_loader, device, max_batches=500)
        del weight_loader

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
        pos_weight = compute_pos_weight(train_loader, device)

    # Loss functions
    frame_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    onset_alpha = onset_alpha_from_pos_weight(pos_weight)
    onset_criterion = FocalLoss(gamma=2.0, alpha=onset_alpha)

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
    print(f"Starting training from epoch {start_epoch}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            frame_criterion, onset_criterion,
            device, args.grad_clip, epoch
        )

        val_metrics = validate(
            model, val_loader, frame_criterion, onset_criterion, device
        )

        all_metrics = {**train_metrics, **val_metrics}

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

    print(f"\nTraining complete. Best onset F1 (macro): {best_onset_f1:.4f}")
    print(f"Checkpoints saved to: {args.save_dir}")


if __name__ == "__main__":
    main()