"""
Tests for ML model architectures (ml_models/prod/models.py).

Verifies forward-pass shapes and basic properties of each model
using random tensors — no real weights required.

Run:
    cd backend
    python -m pytest tests/test_models.py -v
"""

import sys
from pathlib import Path

import torch
import pytest

# Ensure backend is on sys.path so ml_models can be imported
BACKEND_DIR = Path(__file__).parent.parent.resolve()
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml_models.prod.models import (
    BassTranscriptionModel,
    VocalTranscriptionModel,
    ConvBlock,
    ResidualBlock,
    VocalEncoder,
)


# ===========================================================================
# Bass model
# ===========================================================================

class TestBassModel:

    def test_output_shape(self):
        """Bass model: (B, 4, 72, T) → (B, T//4, 40)."""
        model = BassTranscriptionModel()
        model.eval()

        batch, channels, freq, time = 2, 4, 72, 400
        x = torch.randn(batch, channels, freq, time)

        with torch.no_grad():
            out = model(x)

        assert out.shape[0] == batch
        assert out.shape[2] == 40  # 40 pitch classes
        # Time dimension is reduced by factor of 4 (two MaxPool2d(2))
        assert out.shape[1] == time // 4

    def test_single_frame(self):
        """Model should work with very short time dimension."""
        model = BassTranscriptionModel()
        model.eval()

        x = torch.randn(1, 4, 72, 4)  # minimal time=4
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 1, 40)

    def test_deterministic_in_eval(self):
        """Eval mode should produce deterministic outputs."""
        model = BassTranscriptionModel()
        model.eval()

        x = torch.randn(1, 4, 72, 100)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2)

    def test_parameter_count(self):
        """Sanity check: model should have a reasonable number of params."""
        model = BassTranscriptionModel()
        n_params = sum(p.numel() for p in model.parameters())
        # Should be in the hundreds of thousands, not millions
        assert 100_000 < n_params < 5_000_000


# ===========================================================================
# Vocal model
# ===========================================================================

class TestVocalModel:

    def test_output_shapes(self):
        """Vocal model: (B, 128, T) → pitch (B, T, 48), voiced (B, T, 1)."""
        model = VocalTranscriptionModel()
        model.eval()

        batch, n_mels, time = 2, 128, 200
        x = torch.randn(batch, n_mels, time)

        with torch.no_grad():
            pitch, voiced = model(x)

        assert pitch.shape == (batch, time, 48)
        assert voiced.shape == (batch, time, 1)

    def test_custom_pitch_bins(self):
        """Model should respect custom num_pitch_bins."""
        model = VocalTranscriptionModel(num_pitch_bins=60)
        model.eval()

        x = torch.randn(1, 128, 100)
        with torch.no_grad():
            pitch, voiced = model(x)

        assert pitch.shape == (1, 100, 60)
        assert voiced.shape == (1, 100, 1)

    def test_deterministic_in_eval(self):
        """Eval mode should produce deterministic outputs."""
        model = VocalTranscriptionModel()
        model.eval()

        x = torch.randn(1, 128, 50)
        with torch.no_grad():
            p1, v1 = model(x)
            p2, v2 = model(x)
        assert torch.allclose(p1, p2)
        assert torch.allclose(v1, v2)

    def test_parameter_count(self):
        """Vocal model should be larger than bass (deeper encoder + dual heads)."""
        model = VocalTranscriptionModel()
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 1_000_000  # should be several million


# ===========================================================================
# Building blocks
# ===========================================================================

class TestConvBlock:

    def test_output_shape(self):
        """ConvBlock should preserve time dimension."""
        block = ConvBlock(in_channels=64, out_channels=128, kernel_size=3)
        x = torch.randn(2, 64, 100)
        out = block(x)
        assert out.shape == (2, 128, 100)

    def test_relu_activation(self):
        """Output should be non-negative (ReLU)."""
        block = ConvBlock(32, 32)
        x = torch.randn(1, 32, 50)
        out = block(x)
        assert (out >= 0).all()


class TestResidualBlock:

    def test_same_shape(self):
        """Residual block should preserve input shape exactly."""
        block = ResidualBlock(channels=64)
        x = torch.randn(2, 64, 100)
        out = block(x)
        assert out.shape == x.shape

    def test_skip_connection(self):
        """Output should differ from a plain forward (skip adds signal)."""
        block = ResidualBlock(channels=32)
        block.eval()
        x = torch.randn(1, 32, 50)

        with torch.no_grad():
            out = block(x)
            # Output should not be all zeros
            assert out.abs().sum() > 0


class TestVocalEncoder:

    def test_output_shape(self):
        """Encoder: (B, 128, T) → (B, 512, T)."""
        enc = VocalEncoder(input_channels=128)
        enc.eval()
        x = torch.randn(1, 128, 100)

        with torch.no_grad():
            out = enc(x)
        assert out.shape == (1, 512, 100)

    def test_non_negative_output(self):
        """Final ReLU should make output non-negative."""
        enc = VocalEncoder(input_channels=128)
        enc.eval()
        x = torch.randn(1, 128, 50)

        with torch.no_grad():
            out = enc(x)
        assert (out >= 0).all()
