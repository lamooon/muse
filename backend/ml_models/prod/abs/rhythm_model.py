"""1D CNN envelope predictor for AbS v4 rhythm scoring.

Predicts the expected amplitude envelope given note timing + loudness.
Used within synthesis-and-compare: generate envelope from candidate note
timings, compare against real stem envelope to score rhythmic alternatives.

Architecture choice: 1D CNN (not GRU) because amplitude envelopes are
locally determined — envelope at time t depends on nearby note
onsets/offsets, not long-range history. 5-layer CNN with kernel=3 gives
~50ms receptive field at 100fps, covering attack-sustain-decay around
each note boundary.
"""
import torch
import torch.nn as nn


class RhythmModel(nn.Module):
    """1D CNN that predicts amplitude envelope from note timing.

    Input channels (3):
        ch0: onset impulse (1.0 at note onset frames, 0 elsewhere)
        ch1: note-active mask (1.0 during note, 0 during silence)
        ch2: loudness from stem audio (frame-rate RMS, fixed)

    Output: [B, T_frames] predicted amplitude envelope (non-negative).
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        layers: int = 5,
        kernel_size: int = 3,
    ):
        super().__init__()
        padding = kernel_size // 2  # same padding

        blocks = []
        for i in range(layers):
            c_in = in_channels if i == 0 else channels
            blocks.extend([
                nn.Conv1d(c_in, channels, kernel_size, padding=padding),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
            ])
        self.conv_stack = nn.Sequential(*blocks)
        self.head = nn.Conv1d(channels, 1, 1)  # 1x1 conv -> single channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: [B, 3, T_frames] input conditioning.
        Returns:
            [B, T_frames] predicted envelope (non-negative via ReLU).
        """
        h = self.conv_stack(x)    # [B, channels, T]
        out = self.head(h)        # [B, 1, T]
        return torch.relu(out.squeeze(1))  # [B, T], non-negative
