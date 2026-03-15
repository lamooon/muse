"""
Audio feature extraction using PyTorch / torchaudio.

Primary feature: log-mel spectrogram.
Also provides chroma for the classical baseline.

Design notes:
  - All features are returned as (n_frames, n_features) arrays — time-major,
    matching PyTorch's (batch, seq, features) convention.
  - Normalization: per-file z-score (mean 0, std 1) applied to the whole
    spectrogram.
"""

from __future__ import annotations

import numpy as np
import torch
import torchaudio


def fps_from_config(cfg: dict) -> float:
    """Return frames-per-second from an audio config dict."""
    return cfg['sample_rate'] / cfg['hop_length']


def load_audio(path: str, sample_rate: int = 22050) -> tuple[np.ndarray, int]:
    """Load audio as mono float32, resampled to sample_rate."""
    y, sr = torchaudio.load(path)
    # Convert to mono
    if y.shape[0] > 1:
        y = y.mean(dim=0, keepdim=True)
    y = y.squeeze(0)
    # Resample if needed
    if sr != sample_rate:
        y = torchaudio.functional.resample(y, sr, sample_rate)
    return y.numpy(), sample_rate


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
    waveform = torch.from_numpy(y).float().unsqueeze(0)  # (1, n_samples)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=fmin,
        f_max=fmax,
    )
    mel = mel_transform(waveform)  # (1, n_mels, n_frames)

    # Convert power → dB
    db_transform = torchaudio.transforms.AmplitudeToDB(top_db=80.0)
    log_mel = db_transform(mel)

    log_mel = log_mel.squeeze(0).permute(1, 0).numpy()  # (n_frames, n_mels)

    if normalize:
        mean = log_mel.mean()
        std = log_mel.std() + 1e-8
        log_mel = (log_mel - mean) / std

    return log_mel.astype(np.float32)


def extract_chroma(
    y: np.ndarray,
    sample_rate: int = 22050,
    hop_length: int = 512,
    n_fft: int = 2048,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute chromagram via STFT + pitch class binning.

    Returns:
        Array of shape (n_frames, 12), float32.
    """
    waveform = torch.from_numpy(y).float().unsqueeze(0)

    # Compute spectrogram
    spec_transform = torchaudio.transforms.Spectrogram(
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0,
    )
    spec = spec_transform(waveform).squeeze(0)  # (n_freq, n_frames)

    # Map frequency bins to chroma (pitch classes)
    n_freq = spec.shape[0]
    freqs = torch.linspace(0, sample_rate / 2, n_freq)
    # Avoid log(0)
    freqs[0] = freqs[1] / 2

    # Map to pitch class (0-11) via: pitch_class = round(12 * log2(f/C0)) % 12
    c0 = 16.35  # C0 frequency
    pitch_classes = (12 * torch.log2(freqs / c0)).round().long() % 12

    chroma = torch.zeros(12, spec.shape[1])
    for pc in range(12):
        mask = pitch_classes == pc
        if mask.any():
            chroma[pc] = spec[mask].sum(dim=0)

    chroma = chroma.permute(1, 0).numpy()  # (n_frames, 12)

    if normalize:
        norms = np.linalg.norm(chroma, axis=1, keepdims=True)
        chroma = chroma / (norms + 1e-8)

    return chroma.astype(np.float32)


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
