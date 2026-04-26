"""Vocal DDSP synth — harmonic + filtered noise (faithful to Engel 2020 §4.1)."""
from typing import Dict

import torch
import torch.nn as nn

from ..ddsp_ops import filtered_noise_synthesis, harmonic_synthesis
from .base import Synth


class VocalSynth(Synth):
    def __init__(
        self,
        sr: int = 24000,
        frame_rate: float = 100.0,
        K: int = 60,
        F_filter: int = 65,
        hidden: int = 128,
        gru_hidden: int = 512,
    ):
        super().__init__()
        self.sr = sr
        self.frame_rate = frame_rate
        self.K = K
        self.F_filter = F_filter

        self.f0_mlp = nn.Sequential(
            nn.Linear(1, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.loudness_mlp = nn.Sequential(
            nn.Linear(1, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.gru = nn.GRU(
            input_size=hidden * 2,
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
        f0 = conditioning["f0"]              # [B, T_frames] or [T_frames]
        loudness = conditioning["loudness"]  # [B, T_frames] or [T_frames]
        if f0.dim() == 1:
            f0 = f0.unsqueeze(0)
            loudness = loudness.unsqueeze(0)

        # Crude normalization: log Hz scaled to ~[0, 1]
        f0_norm = torch.log(f0 + 1.0) / 10.0
        f0_feat = self.f0_mlp(f0_norm.unsqueeze(-1))              # [B, T, H]
        loud_feat = self.loudness_mlp(loudness.unsqueeze(-1))     # [B, T, H]
        x = torch.cat([f0_feat, loud_feat], dim=-1)               # [B, T, 2H]
        x, _ = self.gru(x)                                         # [B, T, gru_hidden]
        out = self.out_mlp(x)                                      # [B, T, K+F_filter]

        harmonic_amps = out[..., : self.K]                         # [B, T, K]
        noise_coeffs = out[..., self.K :]                          # [B, T, F_filter]
        # noise coefficients must be non-negative as filter magnitudes
        noise_coeffs = torch.sigmoid(noise_coeffs)

        x_harm = harmonic_synthesis(f0, harmonic_amps, n_samples=n_samples, sr=self.sr)
        x_noise = filtered_noise_synthesis(noise_coeffs, n_samples=n_samples, sr=self.sr)
        return x_harm + x_noise
