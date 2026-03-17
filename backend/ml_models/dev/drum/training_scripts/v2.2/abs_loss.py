#!/usr/bin/env python3
"""
abs_loss.py — Analysis-by-Synthesis (AbS) auxiliary loss for drum transcription.

Resynthesizes audio by convolving onset activations with one-shot drum samples,
then compares against the original via multi-resolution STFT loss.
"""

import os
import math
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# MULTI-RESOLUTION STFT LOSS
# ============================================================

class MultiResolutionSTFTLoss(nn.Module):
    """
    Multi-resolution STFT loss comparing spectrograms at multiple FFT sizes.
    Combines spectral convergence (relative L2) with log-magnitude L1 loss.
    """

    def __init__(self, fft_sizes=(256, 512, 1024, 2048),
                 hop_sizes=None, win_sizes=None):
        super().__init__()
        self.fft_sizes = fft_sizes
        # Default hop = fft/4, win = fft
        self.hop_sizes = hop_sizes or [n // 4 for n in fft_sizes]
        self.win_sizes = win_sizes or list(fft_sizes)

    def _stft(self, x, fft_size, hop_size, win_size):
        """Compute STFT magnitude spectrogram."""
        window = torch.hann_window(win_size, device=x.device, dtype=x.dtype)
        # x: (B, T_audio)
        stft_out = torch.stft(
            x, n_fft=fft_size, hop_length=hop_size, win_length=win_size,
            window=window, return_complex=True, normalized=False,
        )
        return stft_out.abs()  # (B, F, T_stft)

    def forward(self, predicted, target):
        """
        Args:
            predicted: (B, T_audio) resynthesized waveform
            target:    (B, T_audio) original waveform
        Returns:
            Scalar loss
        """
        loss = 0.0
        n_losses = 0

        for fft_size, hop_size, win_size in zip(
            self.fft_sizes, self.hop_sizes, self.win_sizes
        ):
            pred_mag = self._stft(predicted, fft_size, hop_size, win_size)
            tgt_mag = self._stft(target, fft_size, hop_size, win_size)

            # Spectral convergence: Frobenius norm ratio
            sc_loss = torch.norm(tgt_mag - pred_mag, p='fro', dim=(-2, -1)) / \
                      (torch.norm(tgt_mag, p='fro', dim=(-2, -1)) + 1e-8)
            sc_loss = sc_loss.mean()

            # Log-magnitude L1 loss
            log_pred = torch.log(pred_mag + 1e-8)
            log_tgt = torch.log(tgt_mag + 1e-8)
            mag_loss = F.l1_loss(log_pred, log_tgt)

            loss += sc_loss + mag_loss
            n_losses += 1

        return loss / max(n_losses, 1)


# ============================================================
# ONE-SHOT SAMPLE BANK
# ============================================================

def load_oneshot_bank(
    oneshots_dir: str,
    class_names: List[str],
    sample_rate: int = 16000,
    max_duration: float = 1.0,
    device: str = "cpu",
) -> Dict[int, torch.Tensor]:
    """
    Load one representative one-shot sample per drum class.

    Returns:
        Dict mapping class_index → (L,) float32 tensor on `device`
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("librosa required for loading one-shot samples")

    # Map folder names to our 5-class indices
    folder_to_class = {
        "Kick":       0,   # kick
        "Snare":      1,   # snare
        "Clap":       1,   # snare
        "ClosedHat":  2,   # hihat
        "OpenHat":    2,   # hihat
        "HiHat":      2,   # hihat
        "Tom":        3,   # tom
        "Crash":      4,   # cymbal
        "Cymbal":     4,   # cymbal
        "Ride":       4,   # cymbal
        "Rim":        1,   # snare
        "Shaker":     2,   # hihat
        "Percussion": 1,   # snare
    }

    max_samples = int(max_duration * sample_rate)
    bank: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(class_names))}

    if not oneshots_dir or not os.path.exists(oneshots_dir):
        print(f"  [AbS] WARNING: oneshots_dir '{oneshots_dir}' not found, using impulses")
        # Fallback: impulse (click) per class
        impulse = np.zeros(int(0.01 * sample_rate), dtype=np.float32)
        impulse[0] = 1.0
        return {i: torch.from_numpy(impulse).to(device) for i in range(len(class_names))}

    for root, _, files in os.walk(oneshots_dir):
        path_parts = Path(root).parts
        target_class = None
        for part in path_parts:
            if part in folder_to_class:
                target_class = folder_to_class[part]
                break
        if target_class is None:
            continue

        for f in sorted(files):
            if not f.endswith('.wav') or f.startswith('._'):
                continue
            try:
                y, _ = librosa.load(os.path.join(root, f), sr=sample_rate, mono=True)
                peak = np.abs(y).max()
                if peak > 1e-6:
                    y = y / peak
                if len(y) > max_samples:
                    y = y[:max_samples]
                bank[target_class].append(y)
            except Exception:
                continue

    # Pick one representative sample per class (the first valid one)
    result = {}
    for cls_idx in range(len(class_names)):
        samples = bank[cls_idx]
        if samples:
            # Pick the median-length sample for a representative one
            samples.sort(key=len)
            chosen = samples[len(samples) // 2]
            result[cls_idx] = torch.from_numpy(chosen).float().to(device)
            print(f"  [AbS] {class_names[cls_idx]}: loaded one-shot "
                  f"({len(chosen)} samples, {len(chosen)/sample_rate:.2f}s)")
        else:
            # Fallback: short impulse
            impulse = np.zeros(int(0.01 * sample_rate), dtype=np.float32)
            impulse[0] = 1.0
            result[cls_idx] = torch.from_numpy(impulse).float().to(device)
            print(f"  [AbS] {class_names[cls_idx]}: no one-shot found, using impulse")

    return result


# ============================================================
# ANALYSIS-BY-SYNTHESIS LOSS MODULE
# ============================================================

class AnalysisBySynthesisLoss(nn.Module):
    """
    Differentiable analysis-by-synthesis loss for drum transcription.

    Given onset sigmoid activations (), resynthesizes audio by
    convolving with one-shot samples and compares to original audio.
    """

    def __init__(self, oneshot_bank: Dict[int, torch.Tensor],
                 num_classes: int = 5,
                 sample_rate: int = 16000,
                 frame_rate: int = 100):
        super().__init__()
        self.num_classes = num_classes
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.stft_loss = MultiResolutionSTFTLoss()

        # Register one-shots as buffers (move with model, not trainable)
        for cls_idx, shot in oneshot_bank.items():
            self.register_buffer(f"oneshot_{cls_idx}", shot)

    def _get_oneshot(self, cls_idx: int) -> torch.Tensor:
        return getattr(self, f"oneshot_{cls_idx}")

    def resynthesize(self, onset_probs: torch.Tensor,
                     audio_len: int) -> torch.Tensor:
        """
        Resynthesize audio from onset probability curves.

        Args:
            onset_probs: (B, T_frames, C) sigmoid onset probabilities
            audio_len: target audio length in samples

        Returns:
            (B, audio_len) resynthesized waveform
        """
        B = onset_probs.shape[0]
        device = onset_probs.device
        resynth = torch.zeros(B, audio_len, device=device)

        for c in range(self.num_classes):
            # Get onset activation for this class: (B, T_frames)
            act = onset_probs[:, :, c]

            # Upsample from frame rate to audio sample rate
            # (B, 1, T_frames) → (B, 1, audio_len)
            act_up = F.interpolate(
                act.unsqueeze(1),
                size=audio_len,
                mode='linear',
                align_corners=False,
            ).squeeze(1)  # (B, audio_len)

            # Convolve with one-shot sample (place sample at each onset)
            shot = self._get_oneshot(c)  # (L,)
            L = shot.shape[0]

            # Use F.conv1d: input (B, 1, T), kernel (1, 1, L)
            kernel = shot.flip(0).unsqueeze(0).unsqueeze(0)  # (1, 1, L)
            pad = L // 2

            convolved = F.conv1d(
                act_up.unsqueeze(1), kernel, padding=pad
            ).squeeze(1)  # (B, T')

            # Trim to match audio_len
            if convolved.shape[1] > audio_len:
                convolved = convolved[:, :audio_len]
            elif convolved.shape[1] < audio_len:
                convolved = F.pad(convolved, (0, audio_len - convolved.shape[1]))

            resynth += convolved

        # Normalize to prevent amplitude explosion
        peak = resynth.abs().max(dim=1, keepdim=True).values + 1e-8
        resynth = resynth / peak

        return resynth

    def forward(self, onset_probs: torch.Tensor,
                audio: torch.Tensor) -> torch.Tensor:
        """
        Compute analysis-by-synthesis reconstruction loss.

        Args:
            onset_probs: (B, T_frames, C) sigmoid onset probabilities
            audio: (B, T_audio) original waveform

        Returns:
            Scalar reconstruction loss
        """
        audio_len = audio.shape[1]

        # Resynthesize
        resynth = self.resynthesize(onset_probs, audio_len)

        # Multi-resolution STFT loss
        loss = self.stft_loss(resynth, audio)

        return loss
