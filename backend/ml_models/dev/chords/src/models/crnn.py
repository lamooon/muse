"""
CRNN chord recognition model.

Architecture:
    Input     : (batch, seq_len, n_mels)     — log-mel frames
    Reshape   : (batch, 1, seq_len, n_mels)  — add channel dim for CNN

    CNN block × n_blocks:
        Conv2d(C_in, C_out, 3×3, padding=1)
        BatchNorm2d
        ReLU
        MaxPool2d(1, 2)   ← pool along frequency only, preserve time
        Dropout2d

    After CNN:  (batch, C_last, seq_len, freq_reduced)
    Reshape  :  (batch, seq_len, C_last × freq_reduced)

    BiLSTM   :  (batch, seq_len, 2 × lstm_hidden)

    Output   :  Linear → (batch, seq_len, n_classes)
                (no softmax — use CrossEntropyLoss which expects logits)

Design rationale:
  - MaxPool only on frequency axis so temporal resolution is fully preserved
    for the sequence model. This is critical for chord boundary detection.
  - BiLSTM rather than causal LSTM: in offline transcription mode we can use
    future context. Bidirectional consistently outperforms unidirectional on
    frame-level chord accuracy by ~2–4% in the literature.
  - Dropout2d after each conv block + regular Dropout before the final linear
    layer. Chord data is small; regularisation is essential.
  - No softmax at the end: CrossEntropyLoss in PyTorch operates on raw logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),   # halve frequency, keep time
            nn.Dropout2d(p=dropout / 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CRNN(nn.Module):
    def __init__(
        self,
        n_mels: int = 128,
        n_classes: int = 25,
        cnn_channels: list[int] = None,
        kernel_size: int = 3,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [32, 64, 64]

        # --- CNN encoder ---------------------------------------------------
        blocks = []
        in_ch = 1
        for out_ch in cnn_channels:
            blocks.append(CNNBlock(in_ch, out_ch, kernel=kernel_size, dropout=dropout))
            in_ch = out_ch
        self.cnn = nn.Sequential(*blocks)

        # Calculate frequency dimension after pooling
        # Each block halves the frequency dim → n_mels / 2^n_blocks
        n_pools = len(cnn_channels)
        freq_out = n_mels // (2 ** n_pools)
        assert freq_out > 0, (
            f"Too many CNN blocks ({n_pools}) for n_mels={n_mels}; "
            f"frequency dimension reduces to {freq_out}."
        )
        self.cnn_out_size = cnn_channels[-1] * freq_out

        # --- Sequence model ------------------------------------------------
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # --- Classifier ----------------------------------------------------
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(lstm_hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_mels) — log-mel features

        Returns:
            logits: (batch, seq_len, n_classes)
        """
        B, T, F = x.shape
        x = x.unsqueeze(1)          # (B, 1, T, F)
        x = self.cnn(x)             # (B, C_last, T, F_reduced)

        _, C, T2, F2 = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()  # (B, T, C, F_reduced)
        x = x.view(B, T2, C * F2)   # (B, T, cnn_out_size)

        x, _ = self.lstm(x)         # (B, T, 2*lstm_hidden)
        logits = self.classifier(x) # (B, T, n_classes)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities, shape (batch, seq_len, n_classes)."""
        return torch.softmax(self.forward(x), dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_crnn(cfg: dict, n_classes: int) -> CRNN:
    """Instantiate a CRNN from a config dict."""
    m = cfg['model']
    return CRNN(
        n_mels=cfg['audio']['n_mels'],
        n_classes=n_classes,
        cnn_channels=m['cnn_channels'],
        kernel_size=m['kernel_size'],
        lstm_hidden=m['lstm_hidden'],
        lstm_layers=m['lstm_layers'],
        dropout=m['dropout'],
    )
