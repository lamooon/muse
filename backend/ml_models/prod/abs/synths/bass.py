"""Bass DDSP synth — harmonic + small noise branch.

Per spec §4.2: keep a small 16-bin noise branch for attack / fret noise,
but use a smaller decoder than vocal (~200k params vs ~400k).
"""
from typing import Dict

import torch
import torch.nn as nn

from ..ddsp_ops import filtered_noise_synthesis, harmonic_synthesis
from .base import Synth


class BassSynth(Synth):
    def __init__(
        self,
        sr: int = 24000,
        frame_rate: float = 100.0,
        K: int = 40,
        F_filter: int = 16,
        hidden: int = 64,
        gru_hidden: int = 256,
    ):
        super().__init__()
        self.sr = sr
        self.frame_rate = frame_rate
        self.K = K
        self.F_filter = F_filter

        self.in_mlp = nn.Sequential(
            nn.Linear(2, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=gru_hidden,
            batch_first=True,
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(gru_hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, K + F_filter),
        )

    def forward(
        self,
        conditioning: Dict[str, torch.Tensor],
        n_samples: int,
    ) -> torch.Tensor:
        f0 = conditioning["f0"]
        loudness = conditioning["loudness"]
        if f0.dim() == 1:
            f0 = f0.unsqueeze(0)
            loudness = loudness.unsqueeze(0)

        f0_norm = torch.log(f0 + 1.0) / 10.0
        x = torch.stack([f0_norm, loudness], dim=-1)   # [B, T, 2]
        x = self.in_mlp(x)
        x, _ = self.gru(x)
        out = self.out_mlp(x)

        harmonic_amps = out[..., : self.K]
        noise_coeffs = torch.sigmoid(out[..., self.K :])

        x_harm = harmonic_synthesis(f0, harmonic_amps, n_samples=n_samples, sr=self.sr)
        x_noise = filtered_noise_synthesis(noise_coeffs, n_samples=n_samples, sr=self.sr)
        return x_harm + x_noise
