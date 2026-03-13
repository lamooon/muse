"""
MERT-based chord recognition model.

Architecture:
    Input     : (batch, n_samples)  — raw audio waveform at 24kHz
    MERT      : HuBERT-based music encoder (last N layers fine-tuned)
    Output    : (batch, T, hidden_size) → Linear → (batch, T, n_classes)

    T = n_samples // 320  (MERT's CNN stride produces ~75 fps at 24kHz)

MERT (Music undERstanding model with large-scale self-supervised Training)
is pretrained on 160k hours of music at 24kHz. Fine-tuning the last few
transformer layers adapts it to chord recognition while preserving the
rich audio representations from pretraining.

Models:
    m-a-p/MERT-v1-95M   — 12 layers, 768 hidden (recommended for single-GPU)
    m-a-p/MERT-v1-330M  — 24 layers, 1024 hidden
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


# MERT's CNN encoder stride: product of [5, 2, 2, 2, 2, 2, 2] = 320
MERT_STRIDE = 320
MERT_SAMPLE_RATE = 24000


def mert_output_frames(n_samples: int) -> int:
    """Calculate the number of output frames for a given waveform length."""
    return (n_samples - 1) // MERT_STRIDE + 1


class MERTChordModel(nn.Module):
    """
    MERT backbone with a linear chord classification head.

    Freezes all layers except the last `finetune_layers` transformer layers.
    The CNN feature extractor and projection are always frozen.
    """

    def __init__(
        self,
        n_classes: int = 37,
        model_name: str = "m-a-p/MERT-v1-95M",
        finetune_layers: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.model_name = model_name
        self.finetune_layers = finetune_layers

        # Load pretrained MERT
        self.mert = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        hidden_size = self.mert.config.hidden_size  # 768 for 95M, 1024 for 330M

        # Freeze layers
        self._freeze_layers()

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def _freeze_layers(self):
        """Freeze everything except the last N transformer layers."""
        # Freeze CNN feature extractor
        for param in self.mert.feature_extractor.parameters():
            param.requires_grad = False

        # Freeze feature projection
        for param in self.mert.feature_projection.parameters():
            param.requires_grad = False

        # Freeze all but last N transformer layers
        n_layers = len(self.mert.encoder.layers)
        for i, layer in enumerate(self.mert.encoder.layers):
            if i < n_layers - self.finetune_layers:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (batch, n_samples) — raw audio at 24kHz

        Returns:
            logits: (batch, T, n_classes) where T = n_samples // 320
        """
        outputs = self.mert(waveform)
        hidden = outputs.last_hidden_state   # (B, T, hidden_size)
        logits = self.classifier(hidden)     # (B, T, n_classes)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities."""
        return torch.softmax(self.forward(x), dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_mert(cfg: dict, n_classes: int) -> MERTChordModel:
    """Instantiate a MERTChordModel from a config dict."""
    m = cfg.get('mert', {})
    return MERTChordModel(
        n_classes=n_classes,
        model_name=m.get('model_name', 'm-a-p/MERT-v1-95M'),
        finetune_layers=m.get('finetune_layers', 4),
        dropout=m.get('dropout', 0.3),
    )
