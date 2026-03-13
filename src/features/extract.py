"""
Audio feature extraction.

Primary feature: log-mel spectrogram.
Also provides chroma for the classical baseline.

Design notes:
  - All features are returned as (n_frames, n_features) arrays — time-major,
    matching PyTorch's (batch, seq, features) convention.
  - Normalization: per-file z-score (mean 0, std 1) applied to the whole
    spectrogram. Simple and works well in practice; can switch to global
    statistics once you have enough data.
  - TODO: add SpecAugment / pitch-shift augmentation for training.
  - TODO: cache pre-computed features to disk for faster epoch iteration.
"""

from __future__ import annotations

import numpy as np
import librosa


def fps_from_config(cfg: dict) -> float:
    """Return frames-per-second from an audio config dict."""
    return cfg['sample_rate'] / cfg['hop_length']


def load_audio(path: str, sample_rate: int = 22050) -> tuple[np.ndarray, int]:
    """Load audio as mono float32, resampled to sample_rate."""
    y, sr = librosa.load(path, sr=sample_rate, mono=True)
    return y, sr


def extract_logmel(
    y: np.ndarray,
    sample_rate: int = 22050,
    hop_length: int = 512,
    n_fft: int = 2048,
    n_mels: int = 128,
    fmin: float = 27.5,
    fmax: float = 8000.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute log-mel spectrogram.

    Returns:
        Array of shape (n_frames, n_mels), float32, z-score normalized.
    """
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
    )
    # Convert power → dB, clamp floor at -80 dB
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    log_mel = log_mel.T.astype(np.float32)  # (time, n_mels)

    if normalize:
        mean = log_mel.mean()
        std = log_mel.std() + 1e-8
        log_mel = (log_mel - mean) / std

    return log_mel


def extract_chroma(
    y: np.ndarray,
    sample_rate: int = 22050,
    hop_length: int = 512,
    n_fft: int = 2048,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute CQT-based chromagram (used by the classical baseline).

    Returns:
        Array of shape (n_frames, 12), float32.
    """
    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sample_rate,
        hop_length=hop_length,
    )
    chroma = chroma.T.astype(np.float32)  # (time, 12)

    if normalize:
        # L2-normalize each frame
        norms = np.linalg.norm(chroma, axis=1, keepdims=True)
        chroma = chroma / (norms + 1e-8)

    return chroma


def extract_from_file(
    path: str,
    cfg: dict,
    feature: str = 'logmel',
) -> tuple[np.ndarray, float]:
    """
    Load an audio file and extract features.

    Args:
        path:    Path to audio file.
        cfg:     Audio config dict (keys: sample_rate, hop_length, n_fft,
                 n_mels, fmin, fmax).
        feature: 'logmel' or 'chroma'.

    Returns:
        (features array, duration_seconds)
    """
    y, sr = load_audio(path, sample_rate=cfg['sample_rate'])
    duration = len(y) / sr

    if feature == 'logmel':
        feats = extract_logmel(
            y,
            sample_rate=cfg['sample_rate'],
            hop_length=cfg['hop_length'],
            n_fft=cfg['n_fft'],
            n_mels=cfg['n_mels'],
            fmin=cfg['fmin'],
            fmax=cfg['fmax'],
        )
    elif feature == 'chroma':
        feats = extract_chroma(
            y,
            sample_rate=cfg['sample_rate'],
            hop_length=cfg['hop_length'],
            n_fft=cfg['n_fft'],
        )
    else:
        raise ValueError(f"Unknown feature type '{feature}'. Choose 'logmel' or 'chroma'.")

    return feats, duration
