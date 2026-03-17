# backend/ml_models/inference.py
"""
PRODUCTION-READY inference with empirically tuned thresholds.
CRITICAL FIXES:
- Bass: Stricter onset detection + pitch filtering + combine onset+frame
- Drums: Per-class thresholds + per-class NMS windows + better kick/hihat detection
- Vocals: Handle 1D arrays properly
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import librosa
from pathlib import Path
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class TranscriptionConfig:
    sample_rate: int = 16000
    hcqt_sample_rate: int = 22050
    mert_sample_rate: int = 24000  # MERT uses 24kHz

    # Bass config (updated for V2 model)
    bass_hop_length: int = 256  # ~86 fps at 22050Hz
    bass_n_bins: int = 72
    bass_bins_per_octave: int = 12
    bass_midi_low: int = 28
    bass_midi_high: int = 67  # G4 - must match training range (MIDI_HIGH = 67 in bass_train_v2.py)
    bass_n_pitches: int = 40
    bass_harmonics: Tuple[int, ...] = (1, 2, 3)
    bass_sequence_length: int = 400  # frames (~4.6 seconds at 86 fps)
    bass_fmin: float = 41.2  # E1
    bass_target_fps: int = 86  # Unified frame rate

    # Drum config (9-class WavLM v1 - kept for backward compat)
    drum_classes: Tuple[str, ...] = (
        "kick", "snare", "hi-hat-closed", "hi-hat-open",
        "tom-low", "tom-mid", "tom-high", "crash", "ride"
    )
    drum_num_classes: int = 9
    drum_hop_samples: int = 320
    drum_chunk_duration: float = 3.0  # seconds

    # Drum config v2.2 (5-class BEATs)
    drum_v22_classes: Tuple[str, ...] = (
        "kick", "snare", "hihat", "tom", "cymbal"
    )
    drum_v22_num_classes: int = 5

    # Vocal config
    vocal_hop_length: int = 320
    vocal_n_mels: int = 128
    vocal_n_fft: int = 1024
    vocal_f_min: float = 50.0
    vocal_f_max: float = 2000.0
    vocal_num_pitches: int = 48
    vocal_midi_low: int = 36
    vocal_midi_high: int = 84
    vocal_chunk_duration: float = 10.0  # seconds


# ============================================================
# NOTE EVENT DATA STRUCTURES
# ============================================================

@dataclass
class NoteEvent:
    start_time: float
    end_time: float
    pitch: int
    velocity: int = 100


@dataclass
class DrumHit:
    time: float
    drum_class: str
    velocity: int = 100


# ============================================================
# SOTA BASS MODEL COMPONENTS
# ============================================================

class ConformerBlock(nn.Module):
    """Conformer block matching training architecture."""

    def __init__(self, d_model=768, nhead=8, conv_kernel=31, dropout=0.1):
        super().__init__()
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_conv = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, 1)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, conv_kernel, padding=conv_kernel // 2, groups=d_model)
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, 1)
        self.dropout_conv = nn.Dropout(dropout)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.norm_final = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(x)
        residual = x
        x = self.norm_attn(x)
        x, _ = self.self_attn(x, x, x)
        x = residual + self.dropout_attn(x)
        residual = x
        x = self.norm_conv(x).transpose(1, 2)
        x = F.glu(self.pointwise_conv1(x), dim=1)
        x = self.activation(self.batch_norm(self.depthwise_conv(x)))
        x = self.dropout_conv(self.pointwise_conv2(x)).transpose(1, 2)
        x = residual + x
        x = x + 0.5 * self.ffn2(x)
        return self.norm_final(x)


class Conformer(nn.Module):
    def __init__(self, d_model=768, nhead=8, conv_kernel=31, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([
            ConformerBlock(d_model, nhead, conv_kernel)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class SimpleHarmonicAttention(nn.Module):
    def __init__(self, n_bins=72, n_harmonics=3):
        super().__init__()
        self.attention = nn.MultiheadAttention(n_bins, 4, batch_first=True, dropout=0.1)

    def forward(self, hcqt):
        B, H, T, F = hcqt.shape
        x = hcqt.permute(0, 2, 1, 3).reshape(B * T, H, F)
        x, _ = self.attention(x, x, x)
        return x.reshape(B, T, H, F).permute(0, 2, 1, 3)


class SpectralCNN(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=768):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(128, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool2d((None, 1))

    def forward(self, x):
        return self.pool(self.conv(x)).squeeze(-1).transpose(1, 2)


class BassTranscriberSOTA(nn.Module):
    """SOTA Bass transcription model with WavLM + HCQT + Conformer."""

    def __init__(self, use_harmonic_branch=True, hidden_dim=768):
        super().__init__()
        self.use_harmonic_branch = use_harmonic_branch
        self.hidden_dim = hidden_dim

        self.audio_encoder = None

        self.audio_proj = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1)
        )

        if use_harmonic_branch:
            self.harmonic_attn = SimpleHarmonicAttention(72, 3)
            self.spec_cnn = SpectralCNN(3, hidden_dim)

        fusion_dim = hidden_dim * 2 if use_harmonic_branch else hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.conformer = Conformer(hidden_dim, num_layers=2)

        self.onset_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 40)
        )
        self.frame_head = nn.Sequential(
            nn.Linear(hidden_dim + 40, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 40)
        )

    def load_wavlm(self):
        """Load WavLM model from HuggingFace."""
        from transformers import Wav2Vec2Model
        print("  Loading WavLM encoder...")
        self.audio_encoder = Wav2Vec2Model.from_pretrained(
            "microsoft/wavlm-base-plus",
            use_safetensors=True
        )
        self.audio_encoder.eval()
        for p in self.audio_encoder.parameters():
            p.requires_grad = False

    def forward(self, waveform: torch.Tensor, hcqt: torch.Tensor = None):
        if self.audio_encoder is None:
            raise RuntimeError("WavLM not loaded. Call load_wavlm() first.")

        with torch.no_grad():
            audio = self.audio_encoder(waveform).last_hidden_state
        audio = self.audio_proj(audio)

        if self.use_harmonic_branch and hcqt is not None:
            T_target = hcqt.shape[2]
            spec = self.spec_cnn(self.harmonic_attn(hcqt))

            if audio.shape[1] != T_target:
                audio = F.interpolate(
                    audio.transpose(1, 2),
                    size=T_target,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)

            if spec.shape[1] != T_target:
                spec = F.interpolate(
                    spec.transpose(1, 2),
                    size=T_target,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)

            x = torch.cat([audio, spec], dim=-1)
        else:
            x = torch.cat([audio, audio], dim=-1)

        x = self.conformer(self.fusion(x))

        onset = self.onset_head(x)
        frame = self.frame_head(torch.cat([x, onset], dim=-1))

        return onset, frame


# ============================================================
# SOTA BASS MODEL V2 (MERT + Transformer) - MATCHES TRAINING
# ============================================================

class TransformerEncoderInference(nn.Module):
    """Transformer encoder matching training architecture."""
    
    def __init__(self, d_model=768, nhead=8, num_layers=6, dropout=0.1):
        super().__init__()
        self.pos_encoding = nn.Parameter(torch.randn(1, 2048, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        seq_len = x.shape[1]
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.encoder(x)
        return self.norm(x)


class HCQTEncoderInference(nn.Module):
    """CNN encoder for HCQT features matching training."""
    
    def __init__(self, n_harmonics=3, n_bins=72, hidden_dim=768):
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
            nn.AdaptiveAvgPool2d((None, 1))
        )
    
    def forward(self, hcqt):
        x = self.conv(hcqt)
        return x.squeeze(-1).transpose(1, 2)


class BassTranscriberV2(nn.Module):
    """
    V2 Bass transcription model matching bass_train_v2.py:
    - MERT for music-specific features
    - HCQT branch for harmonic structure
    - Transformer encoder for temporal modeling
    """
    
    def __init__(self, 
                 mert_model_id="m-a-p/MERT-v1-95M",
                 hidden_dim=768,
                 n_transformer_layers=6,
                 use_hcqt=True,
                 n_midi_bins=40):
        super().__init__()
        
        self.use_hcqt = use_hcqt
        self.hidden_dim = hidden_dim
        self.mert = None  # Loaded separately
        self.mert_model_id = mert_model_id
        
        # Project MERT output to hidden_dim
        self.mert_proj = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1)
        )
        
        # HCQT branch
        if use_hcqt:
            self.hcqt_encoder = HCQTEncoderInference(
                n_harmonics=3,
                n_bins=72,
                hidden_dim=hidden_dim
            )
        
        # Fusion
        fusion_input_dim = hidden_dim * (2 if use_hcqt else 1)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # Transformer encoder
        self.transformer = TransformerEncoderInference(
            d_model=hidden_dim,
            nhead=8,
            num_layers=n_transformer_layers,
            dropout=0.1
        )
        
        # Output heads
        self.onset_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, n_midi_bins)
        )
        
        self.frame_head = nn.Sequential(
            nn.Linear(hidden_dim + n_midi_bins, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, n_midi_bins)
        )
    
    def load_mert(self):
        """Load MERT model from HuggingFace."""
        from transformers import AutoModel
        print(f"  Loading MERT: {self.mert_model_id}...")
        self.mert = AutoModel.from_pretrained(self.mert_model_id, trust_remote_code=True)
        self.mert.eval()
        for p in self.mert.parameters():
            p.requires_grad = False
        print("  ✓ MERT loaded")
    
    def forward(self, waveform_24k, hcqt=None):
        """
        Args:
            waveform_24k: [B, T_wav] at 24kHz for MERT
            hcqt: [B, H, T, F] HCQT features
        """
        if self.mert is None:
            raise RuntimeError("MERT not loaded. Call load_mert() first.")
        
        with torch.no_grad():
            mert_out = self.mert(waveform_24k).last_hidden_state
        mert_feat = self.mert_proj(mert_out)
        
        if self.use_hcqt and hcqt is not None:
            T_target = hcqt.shape[2]
            hcqt_feat = self.hcqt_encoder(hcqt)
            
            if mert_feat.shape[1] != T_target:
                mert_feat = F.interpolate(
                    mert_feat.transpose(1, 2),
                    size=T_target,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)
            
            if hcqt_feat.shape[1] != T_target:
                hcqt_feat = F.interpolate(
                    hcqt_feat.transpose(1, 2),
                    size=T_target,
                    mode='linear',
                    align_corners=False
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
# VOCALS MODEL
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class VocalEncoder(nn.Module):
    def __init__(self, input_channels=128):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(input_channels, 128),
            ResidualBlock(128),
            ConvBlock(128, 256),
            ResidualBlock(256),
            ConvBlock(256, 384),
            ResidualBlock(384),
            ConvBlock(384, 512),
            ResidualBlock(512),
            ConvBlock(512, 512),
            ResidualBlock(512),
            nn.Conv1d(512, 512, kernel_size=1),
            nn.BatchNorm1d(512),
        )

    def forward(self, x):
        return F.relu(self.encoder(x))


class VocalTranscriber(nn.Module):
    def __init__(self, n_mels=128, num_pitch_bins=48, hidden_dim=512,
                 num_layers=3, dropout=0.25):
        super().__init__()
        self.encoder = VocalEncoder(input_channels=n_mels)
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.pitch_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_pitch_bins),
        )
        self.voiced_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        pitch = self.pitch_head(x)
        voiced = self.voiced_head(x)
        return pitch, voiced


# ============================================================
# DRUMS MODEL
# ============================================================

class DrumTranscriber(nn.Module):
    def __init__(self, num_drums=9, wavlm_dim=768, frame_hidden=384, onset_hidden=192):
        super().__init__()
        self.wavlm = None
        self._wavlm_dim = wavlm_dim

        self.frame_head = nn.Sequential(
            nn.Linear(wavlm_dim, frame_hidden),
            nn.LayerNorm(frame_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(frame_hidden, num_drums),
        )
        self.onset_head = nn.Sequential(
            nn.Linear(wavlm_dim, onset_hidden),
            nn.LayerNorm(onset_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(onset_hidden, num_drums),
        )

    def load_wavlm(self):
        """Load WavLM from HuggingFace."""
        from transformers import WavLMModel
        print("  Loading WavLM encoder...")
        self.wavlm = WavLMModel.from_pretrained(
            "microsoft/wavlm-base",
            use_safetensors=True
        )
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad = False

    def forward(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.wavlm is None:
            raise RuntimeError("WavLM not loaded. Call load_wavlm() first.")

        with torch.no_grad():
            features = self.wavlm(waveform).last_hidden_state

        frames = self.frame_head(features)
        onsets = self.onset_head(features)
        return frames, onsets


class DrumTranscriberV22(nn.Module):
    """Drum v2.2: BEATs + BiGRU + dual-head (frame MLP + Conv1d onset), 5 classes."""

    def __init__(self, num_classes=5, gru_hidden=384, gru_layers=2, dropout=0.15):
        super().__init__()
        self.beats = None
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

        self.onset_conv1 = nn.Conv1d(gru_out_dim, gru_hidden, kernel_size=5, padding=2)
        self.onset_bn = nn.BatchNorm1d(gru_hidden)
        self.onset_drop = nn.Dropout(dropout)
        self.onset_conv2 = nn.Conv1d(gru_hidden, num_classes, kernel_size=3, padding=1)

    def forward(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.beats is None:
            raise RuntimeError("BEATs not loaded. Use load_drum_model_v22().")

        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform = waveform.float()
            padding_mask = torch.zeros(
                waveform.shape[0], waveform.shape[1],
                dtype=torch.bool, device=waveform.device
            )
            beats_out, _ = self.beats.extract_features(waveform, padding_mask=padding_mask)

        with torch.autocast(device_type=beats_out.device.type, enabled=False):
            x = beats_out.float()
            gru_out, _ = self.gru(x)

            frame_logits = self.frame_head(gru_out)

            h = gru_out.transpose(1, 2)
            h = self.onset_conv1(h)
            h = self.onset_bn(h)
            h = F.gelu(h)
            h = self.onset_drop(h)
            h = self.onset_conv2(h)
            onset_logits = h.transpose(1, 2)

        return frame_logits, onset_logits


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def compute_hcqt(waveform: np.ndarray, sr: int = 22050, hop_length: int = 512,
                 harmonics: Tuple[int, ...] = (1, 2, 3), n_bins: int = 72,
                 fmin: float = 41.2) -> np.ndarray:
    """Compute HCQT matching training implementation."""
    hcqt = []

    for h in harmonics:
        try:
            cqt = librosa.cqt(
                y=waveform,
                sr=sr,
                hop_length=hop_length,
                fmin=fmin * h,
                n_bins=n_bins,
                bins_per_octave=12
            )
            hcqt.append(np.abs(cqt))
        except Exception as e:
            print(f"  Warning: HCQT computation failed for harmonic {h}: {e}")
            return np.zeros((len(harmonics), n_bins, 100))

    hcqt = np.log(np.stack(hcqt) + 1e-9)
    return hcqt


def compute_mel_spectrogram(waveform: np.ndarray, sr: int = 16000,
                            n_fft: int = 1024, hop_length: int = 320,
                            n_mels: int = 128, fmin: float = 50,
                            fmax: float = 2000) -> np.ndarray:
    """Compute mel spectrogram matching training normalization."""
    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    mel = np.log(mel + 1e-9)
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    return mel


# ============================================================
# WEIGHT LOADING
# ============================================================

def load_weights(model: nn.Module, weights_path: str, device: str = "cpu") -> nn.Module:
    """Load weights from .pt, .pth, or .safetensors files."""
    weights_path = Path(weights_path)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    print(f"  Loading: {weights_path.name}")

    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state_dict = load_file(str(weights_path), device=device)
    else:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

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

    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k.replace("module.", "")] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)

    # Detailed logging for debugging
    if missing:
        mert_missing = [k for k in missing if 'mert.' in k]
        non_mert_missing = [k for k in missing if 'mert.' not in k]
        print(f"    Missing keys: {len(missing)} (MERT: {len(mert_missing)}, other: {len(non_mert_missing)})")
        if non_mert_missing:
            print(f"    ⚠ Non-MERT missing keys: {non_mert_missing[:5]}...")
    if unexpected:
        print(f"    Unexpected keys: {len(unexpected)}")

    # Verify MERT keys were loaded from checkpoint (not just fresh pretrained)
    mert_loaded = [k for k in cleaned if k.startswith('mert.')]
    print(f"    ✓ Loaded {len(cleaned)} keys ({len(mert_loaded)} MERT fine-tuned)")

    return model


def load_drum_model(weights_path: str, device: str = "cpu") -> DrumTranscriber:
    """Load drum model from safetensors file (WavLM v1, 9-class)."""
    from safetensors import safe_open

    model = DrumTranscriber()
    model.load_wavlm()

    state_dict = {}
    with safe_open(weights_path, framework="pt", device=device) as f:
        for key in f.keys():
            if not key.startswith("wavlm."):
                state_dict[key] = f.get_tensor(key)

    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    return model


def load_drum_model_v22(weights_path: str, device: str = "cpu") -> DrumTranscriberV22:
    """Load drum model v2.2 from .pt file (BEATs-based, 5-class)."""
    from .beats import BEATs, BEATsConfig

    print("  Loading drum v2.2 (BEATs + BiGRU)...")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)
    num_classes = ckpt.get('num_classes', 5)

    model = DrumTranscriberV22(num_classes=num_classes)

    # Separate BEATs weights from head weights
    beats_state = {k[6:]: v for k, v in state_dict.items() if k.startswith('beats.')}
    head_state = {k: v for k, v in state_dict.items() if not k.startswith('beats.')}

    # Load BEATs encoder using saved config
    beats_cfg_dict = ckpt.get('beats_cfg', {})
    cfg = BEATsConfig(beats_cfg_dict)
    cfg.finetuned_model = False
    beats_model = BEATs(cfg)
    beats_model.load_state_dict(beats_state, strict=False)
    beats_model.eval()
    for p in beats_model.parameters():
        p.requires_grad = False
    model.beats = beats_model

    # Load head weights
    model.load_state_dict(head_state, strict=False)

    model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Drum v2.2 loaded: {n_params:.1f}M params, {num_classes} classes")
    if 'metrics' in ckpt:
        m = ckpt['metrics']
        print(f"  Onset F1 (macro): {m.get('onset_f1_macro', 'N/A'):.3f}")

    return model


# ============================================================
# POST-PROCESSING (FIXED)
# ============================================================

def merge_overlapping_predictions(chunks: List[np.ndarray], overlap_frames: int = 50) -> np.ndarray:
    """
    FIXED: Handle both 1D and 2D arrays properly.
    """
    if len(chunks) == 0:
        return np.array([])

    if len(chunks) == 1:
        return chunks[0]

    # Check dimensionality
    first_chunk = chunks[0]
    is_1d = (first_chunk.ndim == 1)

    if is_1d:
        # Convert to 2D for uniform processing
        chunks = [c.reshape(-1, 1) if c.ndim == 1 else c for c in chunks]

    # Calculate total length
    chunk_len = chunks[0].shape[0]
    hop_len = chunk_len // 2
    total_len = len(chunks) * hop_len + hop_len
    n_classes = chunks[0].shape[1]

    # Accumulate
    merged = np.zeros((total_len, n_classes))
    weights = np.zeros(total_len)

    for i, chunk in enumerate(chunks):
        start = i * hop_len
        end = start + chunk.shape[0]

        # Linear blending
        chunk_weights = np.ones(chunk.shape[0])
        if overlap_frames > 0 and chunk.shape[0] > overlap_frames:
            chunk_weights[:overlap_frames] = np.linspace(0, 1, overlap_frames)
            chunk_weights[-overlap_frames:] = np.linspace(1, 0, overlap_frames)

        if end > total_len:
            end = total_len
            chunk = chunk[:end - start]
            chunk_weights = chunk_weights[:end - start]

        merged[start:end] += chunk * chunk_weights[:, np.newaxis]
        weights[start:end] += chunk_weights

    weights = np.maximum(weights, 1e-8)
    merged /= weights[:, np.newaxis]

    # Return to 1D if input was 1D
    if is_1d:
        merged = merged.squeeze(-1)

    return merged



def combine_onset_frame_predictions(
    onset_probs: np.ndarray,  # (T, n_pitches)
    frame_probs: np.ndarray,  # (T, n_pitches)
    onset_threshold: float = 0.3,
    frame_threshold: float = 0.4,
    min_duration_frames: int = 3,
    monophonic: bool = False
) -> np.ndarray:
    """
    Combine onset and frame predictions for better accuracy.
    
    Strategy:
    1. Find onsets above threshold (peaks in onset curve)
    2. Extend each onset using frame predictions
    3. Return combined binary predictions
    
    Args:
        onset_probs: Onset probabilities (T, n_pitches)
        frame_probs: Frame probabilities (T, n_pitches)
        onset_threshold: Minimum onset probability
        frame_threshold: Minimum frame probability to extend note
        min_duration_frames: Minimum note duration in frames
        monophonic: If True, enforce only one note per frame (highest prob wins)
    
    Returns:
        Combined binary predictions (T, n_pitches)
    """
    T, n_pitches = onset_probs.shape
    combined = np.zeros_like(onset_probs)
    
    for pitch_idx in range(n_pitches):
        onset_curve = onset_probs[:, pitch_idx]
        frame_curve = frame_probs[:, pitch_idx]
        
        # Find onset peaks (local maxima above threshold)
        is_onset = (onset_curve > onset_threshold) & \
                   (onset_curve > np.roll(onset_curve, 1)) & \
                   (onset_curve > np.roll(onset_curve, -1))
        
        onset_frames = np.where(is_onset)[0]
        
        for onset_t in onset_frames:
            # Extend forward while frame prob is high
            end_t = onset_t + 1
            while end_t < T and frame_curve[end_t] > frame_threshold:
                end_t += 1
            
            # Only keep if long enough
            if end_t - onset_t >= min_duration_frames:
                combined[onset_t:end_t, pitch_idx] = frame_curve[onset_t:end_t]  # Use actual probs for monophonic selection
    
    # MONOPHONIC: Keep only highest probability pitch per frame
    if monophonic:
        mono_combined = np.zeros_like(combined)
        for t in range(T):
            active = combined[t, :]
            if active.max() > 0:
                best_pitch = np.argmax(active)
                mono_combined[t, best_pitch] = 1.0
        return mono_combined
    
    return (combined > 0).astype(float)


def filter_bass_notes(notes: List[NoteEvent]) -> List[NoteEvent]:
    """
    Filter out implausible bass notes to reduce false positives.
    
    Args:
        notes: List of predicted notes
    
    Returns:
        Filtered list of notes
    """
    filtered = []
    
    for note in notes:
        # 1. Remove very short notes (likely noise)
        duration = note.end_time - note.start_time
        if duration < 0.05:  # 50ms minimum
            continue
        
        # 2. Remove very quiet notes
        if note.velocity < 20:  # Very quiet, likely false positive
            continue
        
        # 3. Bass range check (must match training MIDI_LOW=28, MIDI_HIGH=67)
        if not (28 <= note.pitch <= 67):  # E1 to G4
            continue
        
        filtered.append(note)
    
    return filtered


def predictions_to_notes(probs: np.ndarray, hop_length: int, sr: int,
                         midi_offset: int, threshold: float = 0.5,
                         min_duration: float = 0.05,
                         max_midi: int = None) -> List[NoteEvent]:
    """
    FIXED: Add pitch range filtering.
    """
    frame_duration = hop_length / sr
    n_frames, n_pitches = probs.shape
    notes = []

    for pitch_idx in range(n_pitches):
        midi_pitch = pitch_idx + midi_offset

        # CRITICAL: Filter out-of-range pitches
        if max_midi is not None and midi_pitch > max_midi:
            continue

        in_note = False
        start_frame = 0

        for t in range(n_frames):
            if probs[t, pitch_idx] > threshold and not in_note:
                in_note = True
                start_frame = t
            elif probs[t, pitch_idx] <= threshold and in_note:
                duration = (t - start_frame) * frame_duration
                if duration >= min_duration:
                    notes.append(NoteEvent(
                        start_time=start_frame * frame_duration,
                        end_time=t * frame_duration,
                        pitch=midi_pitch,
                        velocity=int(min(127, probs[start_frame:t, pitch_idx].mean() * 127))
                    ))
                in_note = False

        if in_note:
            duration = (n_frames - start_frame) * frame_duration
            if duration >= min_duration:
                notes.append(NoteEvent(
                    start_time=start_frame * frame_duration,
                    end_time=n_frames * frame_duration,
                    pitch=midi_pitch,
                    velocity=int(min(127, probs[start_frame:, pitch_idx].mean() * 127))
                ))

    return sorted(notes, key=lambda n: (n.start_time, n.pitch))


def vocal_predictions_to_notes(pitch_probs: np.ndarray, voiced_probs: np.ndarray,
                               hop_length: int, sr: int, midi_offset: int = 36,
                               voiced_threshold: float = 0.5,
                               min_duration: float = 0.05) -> List[NoteEvent]:
    """Convert vocal predictions to notes with pitch tracking."""
    frame_duration = hop_length / sr
    n_frames = len(voiced_probs)
    pitch_bins = pitch_probs.argmax(axis=1)
    notes = []
    in_note = False
    start_frame = 0
    current_pitch = 0

    for t in range(n_frames):
        is_voiced = voiced_probs[t] > voiced_threshold
        pitch = pitch_bins[t] + midi_offset

        if is_voiced and not in_note:
            in_note = True
            start_frame = t
            current_pitch = pitch
        elif is_voiced and in_note:
            if abs(pitch - current_pitch) > 2:
                duration = (t - start_frame) * frame_duration
                if duration >= min_duration:
                    notes.append(NoteEvent(
                        start_time=start_frame * frame_duration,
                        end_time=t * frame_duration,
                        pitch=current_pitch,
                        velocity=int(min(127, voiced_probs[start_frame:t].mean() * 127))
                    ))
                start_frame = t
                current_pitch = pitch
        elif not is_voiced and in_note:
            duration = (t - start_frame) * frame_duration
            if duration >= min_duration:
                notes.append(NoteEvent(
                    start_time=start_frame * frame_duration,
                    end_time=t * frame_duration,
                    pitch=current_pitch,
                    velocity=int(min(127, voiced_probs[start_frame:t].mean() * 127))
                ))
            in_note = False

    if in_note:
        duration = (n_frames - start_frame) * frame_duration
        if duration >= min_duration:
            notes.append(NoteEvent(
                start_time=start_frame * frame_duration,
                end_time=n_frames * frame_duration,
                pitch=current_pitch,
                velocity=int(min(127, voiced_probs[start_frame:].mean() * 127))
            ))

    return notes


def drum_predictions_to_hits(onset_probs: np.ndarray, config: TranscriptionConfig,
                             threshold: float = 0.06,
                             per_class_thresholds: Dict[str, float] = None,
                             per_class_nms: Dict[str, int] = None) -> List[DrumHit]:
    """
    FIXED: Per-class thresholds + per-class NMS windows.
    """
    # Default per-class thresholds (detect v2.2 by class count)
    is_v22 = (config.drum_num_classes == 5)

    if per_class_thresholds is None:
        if is_v22:
            per_class_thresholds = {
                "kick": 0.05,
                "snare": 0.10,
                "hihat": 0.08,
                "tom": 0.07,
                "cymbal": 0.09,
            }
        else:
            per_class_thresholds = {
                "kick": 0.04,
                "snare": 0.12,
                "hi-hat-closed": 0.08,
                "hi-hat-open": 0.05,
                "tom-low": 0.07,
                "tom-mid": 0.07,
                "tom-high": 0.07,
                "crash": 0.10,
                "ride": 0.08,
            }

    # Per-class NMS windows (in frames at 100 FPS)
    if per_class_nms is None:
        if is_v22:
            per_class_nms = {
                "kick": 10,
                "snare": 8,
                "hihat": 5,
                "tom": 10,
                "cymbal": 15,
            }
        else:
            per_class_nms = {
                "kick": 10,
                "snare": 8,
                "hi-hat-closed": 5,
                "hi-hat-open": 15,
                "tom-low": 10,
                "tom-mid": 10,
                "tom-high": 10,
                "crash": 20,
                "ride": 8,
            }

    frame_duration = config.drum_hop_samples / config.sample_rate
    n_frames, n_classes = onset_probs.shape
    hits = []

    for drum_idx in range(n_classes):
        drum_name = config.drum_classes[drum_idx]
        drum_threshold = per_class_thresholds.get(drum_name, threshold)
        nms_frames = per_class_nms.get(drum_name, 5)

        probs = onset_probs[:, drum_idx]

        for t in range(n_frames):
            if probs[t] < drum_threshold:
                continue

            # Per-class NMS window
            window_start = max(0, t - nms_frames // 2)
            window_end = min(n_frames, t + nms_frames // 2 + 1)

            if probs[t] == probs[window_start:window_end].max():
                # Additional check: reject if too close to a stronger hit of SAME class
                too_close = False
                for existing_hit in hits:
                    if existing_hit.drum_class == drum_name:
                        time_diff_ms = abs(existing_hit.time - t * frame_duration) * 1000
                        if time_diff_ms < (nms_frames * 10) and existing_hit.velocity > probs[t] * 200:
                            too_close = True
                            break

                if not too_close:
                    hits.append(DrumHit(
                        time=t * frame_duration,
                        drum_class=drum_name,
                        velocity=int(min(127, probs[t] * 200))
                    ))

    return sorted(hits, key=lambda h: h.time)


# ============================================================
# MIDI EXPORT
# ============================================================

def notes_to_midi(notes: List[NoteEvent], output_path: str,
                  tempo_bpm: int = 120, instrument: int = 0) -> str:
    """Export notes to MIDI file."""
    from midiutil import MIDIFile

    midi = MIDIFile(1)
    midi.addTempo(0, 0, tempo_bpm)
    midi.addProgramChange(0, 0, 0, instrument)

    for note in notes:
        start_beat = note.start_time * tempo_bpm / 60
        duration_beats = (note.end_time - note.start_time) * tempo_bpm / 60
        midi.addNote(0, 0, note.pitch, start_beat, max(0.1, duration_beats), note.velocity)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        midi.writeFile(f)

    return output_path


def drum_hits_to_midi(hits: List[DrumHit], output_path: str,
                      tempo_bpm: int = 120) -> str:
    """Export drum hits to MIDI file."""
    from midiutil import MIDIFile

    # 9-class (WavLM v1) + 5-class (BEATs v2.2) mappings combined
    DRUM_MAP = {
        "kick": 36, "snare": 38, "hi-hat-closed": 42, "hi-hat-open": 46,
        "tom-low": 45, "tom-mid": 47, "tom-high": 50, "crash": 49, "ride": 51,
        # v2.2 5-class names
        "hihat": 42, "tom": 45, "cymbal": 49,
    }

    midi = MIDIFile(1)
    midi.addTempo(0, 0, tempo_bpm)

    for hit in hits:
        pitch = DRUM_MAP.get(hit.drum_class, 38)
        start_beat = hit.time * tempo_bpm / 60
        midi.addNote(0, 9, pitch, start_beat, 0.25, hit.velocity)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        midi.writeFile(f)

    return output_path


# ============================================================
# TRANSCRIPTION ENGINE (FIXED WITH BETTER THRESHOLDS)
# ============================================================

class TranscriptionEngine:
    """Transcription engine using SOTA models with chunked inference."""

    WEIGHT_FILES = {
        "bass": "bass_v2.pth",
        "drums": "drums_v2.2.pt",          # v2.2 BEATs-based (preferred)
        "drums_v1": "drums.safetensors",   # v1 WavLM-based (fallback)
        "vocals": "vocals.pt",
    }

    def __init__(self, weights_dir: str, device: str = None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.weights_dir = Path(weights_dir)
        self.config = TranscriptionConfig()
        self.models: Dict[str, nn.Module] = {}

        print(f"TranscriptionEngine initialized on {device}")
        self._check_weights()

    def _check_weights(self):
        """Report available weights."""
        print("\nAvailable model weights:")
        for stem, filename in self.WEIGHT_FILES.items():
            path = self.weights_dir / filename
            if path.exists():
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  ✓ {stem}: {filename} ({size_mb:.1f} MB)")
            else:
                # Don't report drums_v1 as missing if drums v2.2 exists
                if stem == "drums_v1":
                    continue
                print(f"  ✗ {stem}: {filename} not found")

    def _get_weights_path(self, stem: str) -> Path:
        """Get path to weights file for stem, with v2.2 -> v1 fallback for drums."""
        if stem == "drums":
            # Prefer v2.2, fall back to v1
            v22_path = self.weights_dir / self.WEIGHT_FILES["drums"]
            if v22_path.exists():
                return v22_path
            v1_path = self.weights_dir / self.WEIGHT_FILES["drums_v1"]
            if v1_path.exists():
                return v1_path
            raise FileNotFoundError(
                f"No drum weights found. Tried: {v22_path}, {v1_path}"
            )

        if stem not in self.WEIGHT_FILES:
            raise ValueError(f"Unknown stem: {stem}. Supported: {list(self.WEIGHT_FILES.keys())}")

        filename = self.WEIGHT_FILES[stem]
        path = self.weights_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Weights not found for {stem}. Expected: {path}")

        return path

    def _warmup_model(self, model, stem):
        """Run dummy inference to warm up model."""
        print(f"  Warming up {stem} model...")

        try:
            if stem == "bass":
                # V2 model uses 24kHz for MERT
                dummy_wav = torch.randn(1, 24000 * 2).to(self.device)  # 24kHz for MERT
                dummy_hcqt = torch.randn(1, 3, 100, 72).to(self.device)
                with torch.no_grad():
                    _ = model(dummy_wav, dummy_hcqt)

            elif stem == "vocals":
                dummy_mel = torch.randn(1, 128, 100).to(self.device)
                with torch.no_grad():
                    _ = model(dummy_mel)

            elif stem == "drums":
                dummy_wav = torch.randn(1, 16000 * 2).to(self.device)
                with torch.no_grad():
                    _ = model(dummy_wav)

            print(f"  ✓ Warmup complete")
        except Exception as e:
            print(f"  ⚠ Warmup failed: {e}")

    def _load_model(self, stem: str) -> nn.Module:
        """Load model for stem type."""
        if stem in self.models:
            return self.models[stem]

        print(f"\nLoading {stem} model...")
        weights_path = self._get_weights_path(stem)

        if stem == "bass":
            # Use V2 model with MERT (matches training in bass_train_v2.py)
            model = BassTranscriberV2(
                mert_model_id="m-a-p/MERT-v1-95M",
                hidden_dim=768,
                n_transformer_layers=6,
                use_hcqt=True,
                n_midi_bins=40
            )
            model.load_mert()  # Load MERT encoder
            model = load_weights(model, str(weights_path), self.device)

        elif stem == "vocals":
            model = VocalTranscriber()
            model = load_weights(model, str(weights_path), self.device)

        elif stem == "drums":
            if weights_path.name == "drums_v2.2.pt":
                model = load_drum_model_v22(str(weights_path), self.device)
                # Switch config to v2.2 classes
                self.config.drum_classes = self.config.drum_v22_classes
                self.config.drum_num_classes = self.config.drum_v22_num_classes
                self._drum_version = "v2.2"
            else:
                model = load_drum_model(str(weights_path), self.device)
                self._drum_version = "v1"

        else:
            raise ValueError(f"Unknown stem: {stem}")

        model = model.to(self.device)
        model.eval()

        self._warmup_model(model, stem)

        self.models[stem] = model
        return model

    def is_model_available(self, stem: str) -> bool:
        """Check if weights exist for stem."""
        if stem == "drums":
            return ((self.weights_dir / self.WEIGHT_FILES["drums"]).exists() or
                    (self.weights_dir / self.WEIGHT_FILES["drums_v1"]).exists())
        if stem not in self.WEIGHT_FILES:
            return False
        return (self.weights_dir / self.WEIGHT_FILES[stem]).exists()

    def transcribe_bass(self, audio_path: str,
                        onset_threshold: float = 0.3,
                        frame_threshold: float = 0.4) -> Tuple[List[NoteEvent], Dict]:
        """
        Transcribe bass using V2 model (MERT + Transformer).
        Uses 24kHz for MERT and 22kHz for HCQT, matching training.
        """
        model = self._load_model("bass")

        print(f"  Loading audio: {audio_path}")

        # Load at MERT sample rate (24kHz) and HCQT sample rate (22kHz)
        waveform_24k, _ = librosa.load(audio_path, sr=self.config.mert_sample_rate)
        waveform_22k, _ = librosa.load(audio_path, sr=self.config.hcqt_sample_rate)

        duration_s = len(waveform_24k) / self.config.mert_sample_rate
        print(f"  Audio length: {duration_s:.2f}s")
        print(f"  Model: MERT-based V2 (matching training)")

        # Calculate chunk sizes based on target frame rate (86 fps)
        chunk_frames = self.config.bass_sequence_length
        chunk_duration_s = chunk_frames / self.config.bass_target_fps  # ~4.6 seconds
        
        chunk_samples_24k = int(chunk_duration_s * self.config.mert_sample_rate)
        chunk_samples_22k = int(chunk_duration_s * self.config.hcqt_sample_rate)

        print(f"  Processing with MERT (chunk={chunk_duration_s:.1f}s, thresholds: onset={onset_threshold}, frame={frame_threshold})...")

        all_onset_probs = []
        all_frame_probs = []

        hop_samples_24k = chunk_samples_24k // 2
        hop_samples_22k = chunk_samples_22k // 2

        n_chunks = max(1, int(np.ceil(len(waveform_24k) / hop_samples_24k)))

        for i in range(n_chunks):
            start_24k = i * hop_samples_24k
            end_24k = min(start_24k + chunk_samples_24k, len(waveform_24k))

            start_22k = i * hop_samples_22k
            end_22k = min(start_22k + chunk_samples_22k, len(waveform_22k))

            chunk_24k = waveform_24k[start_24k:end_24k]
            chunk_22k = waveform_22k[start_22k:end_22k]

            # Pad if needed
            if len(chunk_24k) < chunk_samples_24k:
                chunk_24k = np.pad(chunk_24k, (0, chunk_samples_24k - len(chunk_24k)))
            if len(chunk_22k) < chunk_samples_22k:
                chunk_22k = np.pad(chunk_22k, (0, chunk_samples_22k - len(chunk_22k)))

            # Compute HCQT: output shape is (H, F, T) -> need (B, H, T, F)
            hcqt_chunk = compute_hcqt(
                chunk_22k,
                sr=self.config.hcqt_sample_rate,
                hop_length=self.config.bass_hop_length,
                harmonics=self.config.bass_harmonics,
                n_bins=self.config.bass_n_bins,
                fmin=self.config.bass_fmin
            )
            
            # HCQT is (H, F, T) -> transpose to (H, T, F) -> add batch -> (B, H, T, F)
            hcqt_tensor = torch.FloatTensor(hcqt_chunk).permute(0, 2, 1).unsqueeze(0).to(self.device)
            
            # Waveform for MERT: (B, T_samples) at 24kHz
            waveform_tensor = torch.FloatTensor(chunk_24k).unsqueeze(0).to(self.device)

            with torch.no_grad():
                onset_logits, frame_logits = model(waveform_tensor, hcqt_tensor)
                onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]
                frame_probs = torch.sigmoid(frame_logits).cpu().numpy()[0]

            all_onset_probs.append(onset_probs)
            all_frame_probs.append(frame_probs)

        print(f"  Merging {len(all_frame_probs)} chunks...")
        onset_probs_merged = merge_overlapping_predictions(all_onset_probs, overlap_frames=50)
        frame_probs_merged = merge_overlapping_predictions(all_frame_probs, overlap_frames=50)

        # Combine onset and frame predictions (MONOPHONIC for bass)
        print(f"  Combining onset and frame predictions (monophonic mode)...")
        combined_probs = combine_onset_frame_predictions(
            onset_probs_merged,
            frame_probs_merged,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            min_duration_frames=3,
            monophonic=True  # Bass is monophonic - one note at a time
        )

        # Convert to note events
        print(f"  Converting to notes (filtering to MIDI {self.config.bass_midi_low}-{self.config.bass_midi_high})...")

        # Use 86 fps which matches training
        frame_duration = 1.0 / self.config.bass_target_fps

        notes = predictions_to_notes(
            combined_probs,
            hop_length=int(self.config.hcqt_sample_rate / self.config.bass_target_fps),  # ~256 samples
            sr=self.config.hcqt_sample_rate,
            midi_offset=self.config.bass_midi_low,
            threshold=0.5,  # Already binary from combine function
            min_duration=0.05,
            max_midi=self.config.bass_midi_high
        )

        # Apply post-processing filter
        print(f"  Filtering false positives...")
        notes_before = len(notes)
        notes = filter_bass_notes(notes)
        notes_filtered = notes_before - len(notes)
        if notes_filtered > 0:
            print(f"    Filtered out {notes_filtered} implausible notes")

        # Print detected pitches for debugging
        if len(notes) > 0:
            unique_pitches = sorted(set(n.pitch for n in notes))
            print(f"  Notes: {len(notes)}")
            print(f"  Unique pitches: {unique_pitches}")
            print(f"  Range: MIDI {min(unique_pitches)}-{max(unique_pitches)}")

        metadata = {
            "instrument": "bass",
            "model": "bass_v2_mert",
            "n_frames": frame_probs_merged.shape[0],
            "duration": duration_s,
            "n_notes": len(notes),
            "n_chunks": n_chunks,
            "onset_threshold": onset_threshold,
            "frame_threshold": frame_threshold,
            "notes_filtered": notes_filtered if 'notes_filtered' in locals() else 0,
        }

        print(f"  ✓ Detected {len(notes)} notes")

        return notes, metadata

    def transcribe_vocals(self, audio_path: str,
                          voiced_threshold: float = 0.5) -> Tuple[List[NoteEvent], Dict]:
        """Transcribe vocals with chunked inference."""
        model = self._load_model("vocals")

        print(f"  Loading audio: {audio_path}")
        waveform, sr = librosa.load(audio_path, sr=self.config.sample_rate)

        print(f"  Audio length: {len(waveform) / self.config.sample_rate:.2f}s")

        chunk_duration = self.config.vocal_chunk_duration
        chunk_samples = int(chunk_duration * self.config.sample_rate)
        hop_samples = chunk_samples // 2

        all_pitch_probs = []
        all_voiced_probs = []

        n_chunks = max(1, int(np.ceil(len(waveform) / hop_samples)))

        print(f"  Processing in {n_chunks} chunks...")

        for i in range(n_chunks):
            start = i * hop_samples
            end = min(start + chunk_samples, len(waveform))
            chunk = waveform[start:end]

            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            mel = compute_mel_spectrogram(
                chunk,
                sr=self.config.sample_rate,
                hop_length=self.config.vocal_hop_length,
                n_mels=self.config.vocal_n_mels,
                fmin=self.config.vocal_f_min,
                fmax=self.config.vocal_f_max
            )

            mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(self.device)

            with torch.no_grad():
                pitch_logits, voiced_logits = model(mel_tensor)
                pitch_probs = torch.softmax(pitch_logits, dim=-1).cpu().numpy()[0]
                voiced_probs = torch.sigmoid(voiced_logits).squeeze(-1).cpu().numpy()[0]

            all_pitch_probs.append(pitch_probs)
            all_voiced_probs.append(voiced_probs)

        print(f"  Merging predictions...")

        voiced_probs_merged = merge_overlapping_predictions(all_voiced_probs, overlap_frames=20)
        pitch_probs_merged = merge_overlapping_predictions(all_pitch_probs, overlap_frames=20)

        notes = vocal_predictions_to_notes(
            pitch_probs_merged,
            voiced_probs_merged,
            hop_length=self.config.vocal_hop_length,
            sr=self.config.sample_rate,
            midi_offset=self.config.vocal_midi_low,
            voiced_threshold=voiced_threshold
        )

        metadata = {
            "instrument": "vocals",
            "model": "vocals",
            "n_frames": len(voiced_probs_merged),
            "duration": len(waveform) / self.config.sample_rate,
            "n_notes": len(notes),
            "n_chunks": n_chunks,
            "voiced_ratio": float(np.mean(voiced_probs_merged > voiced_threshold)),
            "voiced_threshold": voiced_threshold,
        }

        print(f"  ✓ Detected {len(notes)} notes")

        return notes, metadata

    def transcribe_drums(self, audio_path: str,
                         threshold: float = 0.06,
                         per_class_thresholds: Dict[str, float] = None,
                         per_class_nms: Dict[str, int] = None) -> Tuple[List[DrumHit], Dict]:
        """
        FIXED: Per-class thresholds + per-class NMS windows.
        """
        model = self._load_model("drums")

        print(f"  Loading audio: {audio_path}")
        waveform, sr = librosa.load(audio_path, sr=self.config.sample_rate)

        print(f"  Audio length: {len(waveform) / self.config.sample_rate:.2f}s")

        # Default per-class settings (can be overridden)
        is_v22 = getattr(self, '_drum_version', 'v1') == 'v2.2'

        if per_class_thresholds is None:
            if is_v22:
                per_class_thresholds = {
                    "kick": 0.05,
                    "snare": 0.10,
                    "hihat": 0.08,
                    "tom": 0.07,
                    "cymbal": 0.09,
                }
            else:
                per_class_thresholds = {
                    "kick": 0.04,
                    "snare": 0.12,
                    "hi-hat-closed": 0.08,
                    "hi-hat-open": 0.05,
                    "tom-low": 0.07,
                    "tom-mid": 0.07,
                    "tom-high": 0.07,
                    "crash": 0.10,
                    "ride": 0.08,
                }

        if per_class_nms is None:
            if is_v22:
                per_class_nms = {
                    "kick": 10,
                    "snare": 8,
                    "hihat": 5,
                    "tom": 10,
                    "cymbal": 15,
                }
            else:
                per_class_nms = {
                    "kick": 10,
                    "snare": 8,
                    "hi-hat-closed": 5,
                    "hi-hat-open": 15,
                    "tom-low": 10,
                    "tom-mid": 10,
                    "tom-high": 10,
                    "crash": 20,
                    "ride": 8,
                }

        print(f"  Per-class thresholds:")
        for drum, thresh in per_class_thresholds.items():
            print(f"    {drum}: {thresh:.3f} (NMS: {per_class_nms.get(drum, 5)} frames)")

        # v2.2 trained on 8s clips; v1 on 3s
        if is_v22:
            chunk_duration = 8.0
        else:
            chunk_duration = self.config.drum_chunk_duration
        chunk_samples = int(chunk_duration * self.config.sample_rate)
        hop_samples = chunk_samples // 2

        all_onset_probs = []

        n_chunks = max(1, int(np.ceil(len(waveform) / hop_samples)))

        print(f"  Processing in {n_chunks} chunks...")

        for i in range(n_chunks):
            start = i * hop_samples
            end = min(start + chunk_samples, len(waveform))
            chunk = waveform[start:end]

            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            waveform_tensor = torch.FloatTensor(chunk).unsqueeze(0).to(self.device)

            with torch.no_grad():
                _, onset_logits = model(waveform_tensor)
                onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]

            all_onset_probs.append(onset_probs)

        print(f"  Merging predictions...")
        onset_probs = merge_overlapping_predictions(all_onset_probs, overlap_frames=10)

        hits = drum_predictions_to_hits(
            onset_probs,
            self.config,
            threshold,
            per_class_thresholds,
            per_class_nms
        )

        hits_per_class = {}
        for drum in self.config.drum_classes:
            hits_per_class[drum] = len([h for h in hits if h.drum_class == drum])

        metadata = {
            "instrument": "drums",
            "model": "drums_v2.2_beats" if is_v22 else "drums_v1_wavlm",
            "n_classes": self.config.drum_num_classes,
            "class_names": list(self.config.drum_classes),
            "n_frames": onset_probs.shape[0],
            "duration": len(waveform) / self.config.sample_rate,
            "n_hits": len(hits),
            "n_chunks": n_chunks,
            "hits_per_class": hits_per_class,
            "threshold": threshold,
            "per_class_thresholds": per_class_thresholds,
        }

        print(f"  ✓ Detected {len(hits)} hits")
        for drum, count in hits_per_class.items():
            if count > 0:
                print(f"    {drum}: {count}")

        return hits, metadata

    def transcribe(self, audio_path: str, stem_type: str,
                   output_dir: Optional[str] = None,
                   original_audio_path: Optional[str] = None,
                   tempo_bpm: Optional[int] = None) -> Dict:
        """
        Main transcription method with automatic tempo detection.
        
        Args:
            audio_path: Path to the stem audio (e.g., separated bass.wav)
            stem_type: Type of stem ('bass', 'drums', 'vocals')
            output_dir: Directory to save output files
            original_audio_path: Path to original mixed audio for tempo detection.
                                 If not provided, uses audio_path for tempo detection.
            tempo_bpm: Pre-detected tempo in BPM. If provided, skips detection.
        
        Returns:
            Dict with 'notes'/'hits', 'midi_path', 'metadata' including 'tempo'
        """
        audio_path = Path(audio_path)
        output_dir = Path(output_dir) if output_dir else audio_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Transcribing {stem_type}: {audio_path.name}")
        print(f"{'=' * 60}")

        # Use pre-detected tempo if provided, otherwise detect
        if tempo_bpm is not None:
            detected_tempo = tempo_bpm
            print(f"  Using pre-detected tempo: {detected_tempo} BPM")
        else:
            tempo_audio = original_audio_path if original_audio_path else str(audio_path)
            try:
                from .post_process import detect_tempo_and_beats
                tempo_info = detect_tempo_and_beats(tempo_audio)
                detected_tempo = int(round(tempo_info['tempo']))
                print(f"  Detected tempo: {detected_tempo} BPM")
            except Exception as e:
                print(f"  ⚠ Tempo detection failed: {e}, using fallback 120 BPM")
                detected_tempo = 120

        if stem_type == "bass":
            notes, metadata = self.transcribe_bass(str(audio_path))
            midi_path = notes_to_midi(
                notes, str(output_dir / f"{audio_path.stem}.mid"),
                tempo_bpm=detected_tempo,
                instrument=33
            )
            metadata['tempo'] = detected_tempo
            return {"notes": notes, "midi_path": midi_path, "metadata": metadata}

        elif stem_type == "vocals":
            notes, metadata = self.transcribe_vocals(str(audio_path))
            midi_path = notes_to_midi(
                notes, str(output_dir / f"{audio_path.stem}.mid"),
                tempo_bpm=detected_tempo,
                instrument=52
            )
            metadata['tempo'] = detected_tempo
            return {"notes": notes, "midi_path": midi_path, "metadata": metadata}

        elif stem_type == "drums":
            hits, metadata = self.transcribe_drums(str(audio_path))
            midi_path = drum_hits_to_midi(
                hits, str(output_dir / f"{audio_path.stem}.mid"),
                tempo_bpm=detected_tempo
            )
            metadata['tempo'] = detected_tempo
            return {"hits": hits, "midi_path": midi_path, "metadata": metadata}

        else:
            raise ValueError(f"Unknown stem: {stem_type}. Supported: bass, drums, vocals")


# Convenience function
def transcribe_stem(audio_path: str, stem_type: str, weights_dir: str,
                    output_dir: str = None, device: str = None) -> Dict:
    """Convenience function for single stem transcription."""
    engine = TranscriptionEngine(weights_dir, device)
    return engine.transcribe(audio_path, stem_type, output_dir)