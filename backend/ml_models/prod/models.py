"""
Model architectures for music transcription.
Reconstructed from pretrained weight files.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


# =============================================================================
# BASS MODEL - CNN + Bidirectional LSTM
# =============================================================================

class BassTranscriptionModel(nn.Module):
    """
    Bass transcription model.
    Architecture: CNN (2 conv blocks) -> BiLSTM (2 layers) -> FC

    Input: (batch, 4, freq=72, time) - 4-channel spectrogram (e.g., CQT harmonics)
    Output: (batch, time, 40) - 40 pitch classes
    """

    def __init__(self):
        super().__init__()

        # CNN: 2 conv blocks with BatchNorm and MaxPool
        # Input: (batch, 4, 72, time)
        self.cnn = nn.Sequential(
            # Block 1: 4 -> 16 channels
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> (batch, 16, 36, time/2)
            # Block 2: 16 -> 32 channels
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> (batch, 32, 18, time/4)
        )

        # LSTM input: 32 * 18 = 576
        self.lstm = nn.LSTM(
            input_size=576,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )

        # Output: 512 (bidirectional) -> 40 pitches
        self.fc = nn.Linear(512, 40)

    def forward(self, x):
        """
        Args:
            x: (batch, 4, freq, time) spectrogram
        Returns:
            (batch, time, 40) pitch predictions
        """
        # CNN
        x = self.cnn(x)  # (batch, 32, freq/4, time/4)

        # Reshape for LSTM
        batch, channels, freq, time = x.shape
        x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
        x = x.reshape(batch, time, channels * freq)  # (batch, time, 576)

        # LSTM
        x, _ = self.lstm(x)  # (batch, time, 512)

        # Output
        x = self.fc(x)  # (batch, time, 40)
        return x

    @classmethod
    def load_pretrained(cls, checkpoint_path: str, device: str = "cpu"):
        model = cls()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        model.to(device)
        model.eval()
        return model


# =============================================================================
# VOCALS MODEL - 1D CNN Encoder + BiLSTM + Dual Heads
# =============================================================================

class ConvBlock(nn.Module):
    """Single conv block: Conv1d -> BatchNorm1d -> ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Residual block: Conv -> BN -> ReLU -> Conv -> BN -> Add -> ReLU"""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class VocalEncoder(nn.Module):
    """
    1D CNN encoder with conv blocks and residual blocks.

    Structure from weights:
    - encoder.0: ConvBlock (128 -> 128)
    - encoder.1: ResidualBlock (128)
    - encoder.2: ConvBlock (128 -> 256)
    - encoder.3: ResidualBlock (256)
    - encoder.4: ConvBlock (256 -> 384)
    - encoder.5: ResidualBlock (384)
    - encoder.6: ConvBlock (384 -> 512)
    - encoder.7: ResidualBlock (512)
    - encoder.8: ConvBlock (512 -> 512)
    - encoder.9: ResidualBlock (512)
    - encoder.10: Conv1d (512 -> 512, kernel=1)
    - encoder.11: BatchNorm1d (512)
    """

    def __init__(self, input_channels=128):
        super().__init__()

        self.encoder = nn.Sequential(
            # Block 0-1: 128
            ConvBlock(input_channels, 128),
            ResidualBlock(128),
            # Block 2-3: 128 -> 256
            ConvBlock(128, 256),
            ResidualBlock(256),
            # Block 4-5: 256 -> 384
            ConvBlock(256, 384),
            ResidualBlock(384),
            # Block 6-7: 384 -> 512
            ConvBlock(384, 512),
            ResidualBlock(512),
            # Block 8-9: 512 -> 512
            ConvBlock(512, 512),
            ResidualBlock(512),
            # Final projection
            nn.Conv1d(512, 512, kernel_size=1),
            nn.BatchNorm1d(512),
        )

    def forward(self, x):
        return F.relu(self.encoder(x))


class VocalTranscriptionModel(nn.Module):
    """
    Vocal/melody transcription model.

    Architecture: 1D CNN Encoder -> BiLSTM (3 layers) -> pitch_head + voiced_head

    Input: (batch, n_mels=128, time) mel spectrogram
    Output:
        pitch: (batch, time, 48) pitch probabilities (MIDI 36-84)
        voiced: (batch, time, 1) voiced probability
    """

    def __init__(self, n_mels=128, num_pitch_bins=48, hidden_dim=512, num_layers=3, dropout=0.25):
        super().__init__()

        self.encoder = VocalEncoder(input_channels=n_mels)

        # BiLSTM: input=512, hidden=512, output=1024 (bidirectional)
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Pitch head: 1024 -> 512 -> 256 -> 48
        # Keys: 0, 3, 6 suggest Linear-ReLU-Dropout pattern
        self.pitch_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512),  # 0
            nn.ReLU(),                        # 1
            nn.Dropout(dropout),              # 2
            nn.Linear(512, 256),              # 3
            nn.ReLU(),                        # 4
            nn.Dropout(dropout),              # 5
            nn.Linear(256, num_pitch_bins),   # 6
        )

        # Voiced head: 1024 -> 256 -> 1
        self.voiced_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),   # 0
            nn.ReLU(),                        # 1
            nn.Dropout(dropout),              # 2
            nn.Linear(256, 1),                # 3
        )

    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, time) mel spectrogram
        Returns:
            pitch: (batch, time, 48)
            voiced: (batch, time, 1)
        """
        # Encode: (batch, n_mels, time) -> (batch, 512, time)
        x = self.encoder(x)

        # Reshape for LSTM: (batch, time, 512)
        x = x.permute(0, 2, 1)

        # LSTM: (batch, time, 1024)
        x, _ = self.lstm(x)

        # Heads
        pitch = self.pitch_head(x)    # (batch, time, 48)
        voiced = self.voiced_head(x)  # (batch, time, 1)

        return pitch, voiced

    @classmethod
    def load_pretrained(cls, checkpoint_path: str, device: str = "cpu"):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = checkpoint.get('config', {})

        model = cls(
            n_mels=config.get('n_mels', 128),
            num_pitch_bins=config.get('num_pitch_bins', 48),
            hidden_dim=config.get('hidden_dim', 512),
            num_layers=config.get('num_layers', 3),
            dropout=config.get('dropout', 0.25),
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model


# =============================================================================
# DRUMS MODEL - WavLM + Transcription Heads
# =============================================================================

class DrumsTranscriptionModel(nn.Module):
    """
    Drum transcription model using WavLM encoder.

    Architecture: WavLM -> frame_head + onset_head

    Input: (batch, samples) raw audio waveform at 16kHz
    Output:
        frames: (batch, time, num_drums) frame activations
        onsets: (batch, time, num_drums) onset activations
    """

    def __init__(self, num_drums=9, wavlm_hidden=768):
        super().__init__()

        # WavLM encoder - loaded separately
        self.wavlm = None

        # Heads - structure inferred from weight keys 0, 1, 4
        # Pattern: Linear -> LayerNorm -> ReLU -> Linear (with gaps for ReLU)
        self.frame_head = nn.Sequential(
            nn.Linear(wavlm_hidden, 256),  # 0
            nn.LayerNorm(256),              # 1
            nn.ReLU(),                      # 2 (no weights)
            nn.Dropout(0.1),                # 3 (no weights)
            nn.Linear(256, num_drums),      # 4
        )

        self.onset_head = nn.Sequential(
            nn.Linear(wavlm_hidden, 256),  # 0
            nn.LayerNorm(256),              # 1
            nn.ReLU(),                      # 2
            nn.Dropout(0.1),                # 3
            nn.Linear(256, num_drums),      # 4
        )

    def forward(self, waveform):
        """
        Args:
            waveform: (batch, samples) raw audio at 16kHz
        Returns:
            frames: (batch, time, num_drums)
            onsets: (batch, time, num_drums)
        """
        # Extract features from WavLM
        outputs = self.wavlm(waveform)
        features = outputs.last_hidden_state  # (batch, time, 768)

        # Apply heads
        frames = self.frame_head(features)
        onsets = self.onset_head(features)

        return frames, onsets

    @classmethod
    def load_pretrained(cls, weights_path: str, device: str = "cpu"):
        """Load from safetensors file with WavLM weights."""
        try:
            from transformers import WavLMModel, WavLMConfig
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")

        # Load all weights
        state_dict = {}
        with safe_open(weights_path, framework="pt", device=device) as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

        # Check first weight to get WavLM hidden size
        wavlm_hidden = state_dict['frame_head.0.weight'].shape[1]

        # Check number of drums from output layer
        num_drums = state_dict['frame_head.4.weight'].shape[0]

        model = cls(num_drums=num_drums, wavlm_hidden=wavlm_hidden)

        # Separate WavLM and head weights
        wavlm_state = {}
        head_state = {}
        for k, v in state_dict.items():
            if k.startswith('wavlm.'):
                # Remove 'wavlm.' prefix for loading into WavLMModel
                wavlm_state[k[6:]] = v
            else:
                head_state[k] = v

        # Initialize WavLM from config (don't download pretrained)
        # Infer config from weights
        config = WavLMConfig()
        model.wavlm = WavLMModel(config)
        model.wavlm.load_state_dict(wavlm_state)

        # Load head weights
        model.load_state_dict(head_state, strict=False)

        model.to(device)
        model.eval()
        return model


# =============================================================================
# DRUMS MODEL V2.2 - BEATs + BiGRU + Dual Head (Conv1d onset)
# =============================================================================

class DrumsTranscriptionModelV22(nn.Module):
    """
    Drum transcription model v2.2 using BEATs encoder.

    Architecture: BEATs -> BiGRU -> frame_head (MLP) + onset_head (Conv1d)

    Input: (batch, samples) raw audio waveform at 16kHz
    Output:
        frames: (batch, time, 5) frame activations
        onsets: (batch, time, 5) onset activations

    Classes: kick, snare, hihat, tom, cymbal
    """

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

        # Frame head (MLP)
        self.frame_head = nn.Sequential(
            nn.Linear(gru_out_dim, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden, num_classes),
        )

        # Onset head (Conv1d for temporal context)
        self.onset_conv1 = nn.Conv1d(gru_out_dim, gru_hidden, kernel_size=5, padding=2)
        self.onset_bn = nn.BatchNorm1d(gru_hidden)
        self.onset_drop = nn.Dropout(dropout)
        self.onset_conv2 = nn.Conv1d(gru_hidden, num_classes, kernel_size=3, padding=1)

    def forward(self, waveform):
        """
        Args:
            waveform: (batch, samples) raw audio at 16kHz
        Returns:
            frames: (batch, time, 5)
            onsets: (batch, time, 5)
        """
        # BEATs encoder in float32 (overflows in fp16)
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform = waveform.float()
            padding_mask = torch.zeros(
                waveform.shape[0], waveform.shape[1],
                dtype=torch.bool, device=waveform.device
            )
            beats_out, _ = self.beats.extract_features(waveform, padding_mask=padding_mask)

        # GRU + heads in float32
        with torch.autocast(device_type=beats_out.device.type, enabled=False):
            x = beats_out.float()
            gru_out, _ = self.gru(x)

            # Frame head
            frame_logits = self.frame_head(gru_out)

            # Onset head (Conv1d)
            h = gru_out.transpose(1, 2)
            h = self.onset_conv1(h)
            h = self.onset_bn(h)
            h = F.gelu(h)
            h = self.onset_drop(h)
            h = self.onset_conv2(h)
            onset_logits = h.transpose(1, 2)

        return frame_logits, onset_logits

    @classmethod
    def load_pretrained(cls, weights_path: str, device: str = "cpu"):
        """Load v2.2 model from checkpoint with BEATs config."""
        from .beats import BEATs, BEATsConfig

        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        state_dict = ckpt.get('model_state_dict', ckpt)
        num_classes = ckpt.get('num_classes', 5)

        # Build model
        model = cls(num_classes=num_classes)

        # Separate BEATs weights from head weights
        beats_state = {k[6:]: v for k, v in state_dict.items() if k.startswith('beats.')}
        head_state = {k: v for k, v in state_dict.items() if not k.startswith('beats.')}

        # Load BEATs encoder using saved config
        beats_cfg_dict = ckpt.get('beats_cfg', {})
        cfg = BEATsConfig(beats_cfg_dict)
        cfg.finetuned_model = False
        beats_model = BEATs(cfg)
        beats_model.load_state_dict(beats_state, strict=False)
        model.beats = beats_model

        # Load head weights
        model.load_state_dict(head_state, strict=False)

        model.to(device)
        model.eval()
        return model


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def load_model(model_type: str, weights_path: str, device: str = "cpu"):
    """
    Load a pretrained model.

    Args:
        model_type: One of 'bass', 'vocals', 'drums'
        weights_path: Path to weight file
        device: Device to load model on

    Returns:
        Loaded model in eval mode
    """
    if model_type == 'bass':
        return BassTranscriptionModel.load_pretrained(weights_path, device)
    elif model_type == 'vocals':
        return VocalTranscriptionModel.load_pretrained(weights_path, device)
    elif model_type == 'drums':
        # Check if this is v2.2 weights (BEATs-based)
        if weights_path.endswith('drums_v2.2.pt'):
            return DrumsTranscriptionModelV22.load_pretrained(weights_path, device)
        return DrumsTranscriptionModel.load_pretrained(weights_path, device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")