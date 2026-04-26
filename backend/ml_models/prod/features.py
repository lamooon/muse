"""Standalone feature extraction functions for all instrument models."""
import numpy as np
import librosa


def dereverb_wpe(waveform, sr, n_fft=2048, hop_length=512, taps=10, delay=3, iterations=3):
    """Remove late reverberation using Weighted Prediction Error.
    Falls back to passthrough if nara_wpe is not installed.
    """
    try:
        from nara_wpe.wpe import wpe
        from nara_wpe.utils import stft, istft
    except ImportError:
        return waveform

    # Ensure mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=0) if waveform.shape[0] <= 2 else waveform

    Y = stft(waveform[np.newaxis, :], size=n_fft, shift=hop_length)
    Z = wpe(Y.transpose(2, 0, 1), taps=taps, delay=delay, iterations=iterations)
    Z = Z.transpose(1, 2, 0)
    result = istft(Z, size=n_fft, shift=hop_length)[0]

    # Match original length
    if len(result) > len(waveform):
        result = result[:len(waveform)]
    elif len(result) < len(waveform):
        result = np.pad(result, (0, len(waveform) - len(result)))

    return result.astype(np.float32)


def load_audio(path: str, sr: int) -> np.ndarray:
    """Load audio file, resample to target SR, mono."""
    waveform, _ = librosa.load(path, sr=sr, mono=True)
    return waveform


def compute_hcqt(
    waveform: np.ndarray,
    sr: int = 22050,
    hop_length: int = 256,
    fmin: float = 41.2,
    n_bins: int = 72,
    harmonics: tuple = (1, 2, 3),
) -> np.ndarray:
    """Harmonic VQT for bass model. Returns (n_harmonics, T, n_bins) log-magnitude."""
    layers = []
    for h in harmonics:
        cqt = librosa.vqt(
            waveform, sr=sr, hop_length=hop_length,
            fmin=fmin * h, n_bins=n_bins, bins_per_octave=12,
            gamma=None,  # auto variable-Q — matches training
        )
        layers.append(np.abs(cqt))
    # Truncate to min common T (different harmonics can produce different T lengths)
    min_T = min(layer.shape[1] for layer in layers)
    layers = [layer[:, :min_T] for layer in layers]
    hcqt = np.log(np.stack(layers, axis=0) + 1e-9)  # (H, F, T)
    hcqt = np.transpose(hcqt, (0, 2, 1))             # (H, T, F) — matches training
    return hcqt


def compute_cqt(
    waveform: np.ndarray,
    sr: int = 22050,
    hop_length: int = 512,
    n_bins: int = 252,
    bins_per_octave: int = 36,
) -> np.ndarray:
    """CQT for chord recognition. Returns (n_bins, T) log-magnitude."""
    cqt = librosa.cqt(
        waveform, sr=sr, hop_length=hop_length,
        n_bins=n_bins, bins_per_octave=bins_per_octave,
    )
    return np.log(np.abs(cqt) + 1e-9)


def compute_mel(
    waveform: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 320,
    n_mels: int = 128,
    fmin: float = 50.0,
    fmax: float = 2000.0,
) -> np.ndarray:
    """Mel spectrogram, log-scaled and normalized. Returns (n_mels, T)."""
    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax,
    )
    log_mel = np.log(mel + 1e-9)
    return (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)


def compute_mel_vocal_onset(
    waveform: np.ndarray,
    sr: int = 24000,
    n_fft: int = 2048,
    hop_length: int = 128,
    n_mels: int = 128,
    fmin: float = 50.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Mel spectrogram for vocal onset detector.

    Returns (n_mels, T) normalized to [0, 1] via power_to_db + min-max.
    Must match training normalization exactly.
    """
    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_range = mel_db.max() - mel_db.min()
    if mel_range < 1e-8:
        return np.zeros_like(mel_db)
    mel_db = (mel_db - mel_db.min()) / mel_range
    return mel_db


def compute_mel_bass_onset(
    waveform: np.ndarray,
    sr: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 128,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 4000.0,
) -> np.ndarray:
    """Mel spectrogram for bass onset detector .

    Returns (n_mels, T) normalized to [0, 1] via power_to_db + min-max.
    Must match training normalization exactly.
    """
    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_db
