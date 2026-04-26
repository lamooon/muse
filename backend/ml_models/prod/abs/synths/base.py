"""Shared Synth interface. Each instrument synth subclasses this."""
from typing import Dict

import torch
import torch.nn as nn


class Synth(nn.Module):
    """Base class for DDSP-based per-instrument synths.

    Subclasses implement `forward(conditioning, n_samples) -> waveform`
    where conditioning is a dict with at least {"f0", "loudness"} torch
    tensors at the synth's frame rate. Output is [B, n_samples].
    """
    sr: int = 24000
    frame_rate: float = 100.0

    def forward(
        self,
        conditioning: Dict[str, torch.Tensor],
        n_samples: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
