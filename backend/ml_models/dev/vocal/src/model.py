"""
ROSVOT-style Conformer + U-Net model with MERT pretrained encoder.
For monophonic vocal melody transcription (onset, pitch, frame).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


# ─── Conformer Components ────────────────────────────

class ConformerFeedForward(nn.Module):
    def __init__(self, d_model, ff_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model, kernel_size=31, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.pointwise1(x)
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * torch.sigmoid(x2)  # GLU
        x = self.depthwise(x)
        x = self.batch_norm(x)
        x = F.silu(x)
        x = self.pointwise2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, conv_kernel_size=31, dropout=0.1):
        super().__init__()
        self.ff1 = ConformerFeedForward(d_model, ff_dim, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ff2 = ConformerFeedForward(d_model, ff_dim, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        residual = x
        x = self.attn_norm(x)
        x, _ = self.attn(x, x, x)
        x = residual + x
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


# ─── U-Net Components ────────────────────────────────

class UNetDownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )
        self.downsample = nn.Conv1d(out_ch, out_ch, 2, stride=2)

    def forward(self, x):
        feat = self.conv(x)
        down = self.downsample(feat)
        return down, feat


class UNetUpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dropout=0.1):
        super().__init__()
        self.upsample = nn.ConvTranspose1d(in_ch, out_ch, 2, stride=2)
        # After upsample (out_ch) + skip concat (in_ch) = out_ch + in_ch
        self.conv = nn.Sequential(
            nn.Conv1d(out_ch + in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.pad(x, (0, skip.shape[-1] - x.shape[-1]))
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─── Full Model ──────────────────────────────────────

class VocalTranscriptionModel(nn.Module):
    """
    MERT encoder → project → U-Net (Conformer bottleneck) → onset/pitch/frame heads
    """

    def __init__(
        self,
        encoder_name="m-a-p/MERT-v1-95M",
        encoder_hidden=768,
        use_weighted_layer_sum=True,
        unet_channels=(256, 512, 512),
        conformer_layers=4,
        conformer_heads=8,
        conformer_ff_dim=2048,
        conformer_conv_kernel=31,
        num_pitches=88,
        dropout=0.1,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)
        self.use_weighted_layer_sum = use_weighted_layer_sum
        if use_weighted_layer_sum:
            num_layers = self.encoder.config.num_hidden_layers + 1
            self.layer_weights = nn.Parameter(torch.ones(num_layers) / num_layers)

        self.input_proj = nn.Sequential(
            nn.Linear(encoder_hidden, unet_channels[0]),
            nn.LayerNorm(unet_channels[0]),
            nn.GELU(),
        )

        self.down_blocks = nn.ModuleList()
        ch = unet_channels
        for i in range(len(ch) - 1):
            self.down_blocks.append(UNetDownBlock(ch[i], ch[i + 1], dropout=dropout))

        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(ch[-1], conformer_heads, conformer_ff_dim,
                           conformer_conv_kernel, dropout)
            for _ in range(conformer_layers)
        ])

        self.up_blocks = nn.ModuleList()
        for i in range(len(ch) - 2, -1, -1):
            self.up_blocks.append(UNetUpBlock(ch[i + 1], ch[i], dropout=dropout))

        head_dim = ch[0]
        # Temporal convolution gives onset head ±2 frame context
        self.onset_conv = nn.Sequential(
            nn.Conv1d(head_dim, head_dim, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.onset_head = nn.Sequential(
            nn.Linear(head_dim, head_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim // 2, 1),
        )
        self.frame_head = nn.Sequential(
            nn.Linear(head_dim, head_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim // 2, 1),
        )
        self.pitch_head = nn.Sequential(
            nn.Linear(head_dim, head_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim, num_pitches + 1),  # +1 for unvoiced
        )

    def encode(self, audio):
        outputs = self.encoder(audio, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if self.use_weighted_layer_sum:
            stacked = torch.stack(hidden_states, dim=0)
            weights = F.softmax(self.layer_weights, dim=0)
            features = (stacked * weights.view(-1, 1, 1, 1)).sum(dim=0)
        else:
            features = hidden_states[-1]
        return features

    def forward(self, audio, target_frames=None):
        features = self.encode(audio)
        x = self.input_proj(features)

        if target_frames is not None and x.shape[1] != target_frames:
            x = x.transpose(1, 2)
            x = F.interpolate(x, size=target_frames, mode='linear', align_corners=False)
            x = x.transpose(1, 2)

        x = x.transpose(1, 2)
        skips = []
        for down in self.down_blocks:
            x, skip = down(x)
            skips.append(skip)

        x = x.transpose(1, 2)
        for conformer in self.conformer_blocks:
            x = conformer(x)
        x = x.transpose(1, 2)

        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = up(x, skip)

        x = x.transpose(1, 2)  # (B, T, head_dim)
        # Onset path: temporal conv with scaled residual (0.1 lets conv signal through)
        onset_feat = x + 0.1 * self.onset_conv(x.transpose(1, 2)).transpose(1, 2)
        return self.onset_head(onset_feat), self.frame_head(x), self.pitch_head(x)


# ─── Losses ──────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets, mask=None):
        logits = logits.squeeze(-1)
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        # Support soft (Gaussian-smoothed) onset targets
        is_positive = targets > 0.5
        pt = torch.where(is_positive, probs, 1 - probs)
        alpha_t = torch.where(is_positive, self.alpha, 1 - self.alpha)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        if mask is not None:
            masked = focal[mask]
            if masked.numel() == 0:
                return torch.tensor(0.0, device=logits.device, requires_grad=True)
            return masked.mean()
        return focal.mean()


class GaussianPitchLoss(nn.Module):
    """Cross-entropy with Gaussian label smoothing for pitch.

    Instead of uniform smoothing, spreads credit to nearby semitones
    using a Gaussian kernel. Being 1 semitone off is penalised less
    than being an octave off — matching how CREPE handles pitch targets.
    """

    def __init__(self, num_classes=89, sigma=1.0, ignore_index=-1):
        super().__init__()
        self.ignore_index = ignore_index
        bins = torch.arange(num_classes).float()
        diff = bins.unsqueeze(0) - bins.unsqueeze(1)  # (C, C)
        kernel = torch.exp(-diff ** 2 / (2 * sigma ** 2))
        kernel = kernel / kernel.sum(dim=1, keepdim=True)
        self.register_buffer('kernel', kernel)

    def forward(self, logits, targets):
        valid = targets != self.ignore_index
        if not valid.any():
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        logits = logits[valid]
        targets = targets[valid]
        soft_labels = self.kernel[targets]  # (N, C)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_labels * log_probs).sum(dim=-1).mean()


class TranscriptionLoss(nn.Module):
    def __init__(self, w_onset=1.0, w_pitch=1.0, w_frame=0.5,
                 onset_alpha=0.85, onset_gamma=2.0, label_smoothing=0.05,
                 pitch_sigma=0.0):
        super().__init__()
        self.onset_loss = FocalLoss(onset_alpha, onset_gamma)
        if pitch_sigma > 0:
            self.pitch_loss = GaussianPitchLoss(num_classes=89, sigma=pitch_sigma)
        else:
            self.pitch_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-1)
        self.w_onset = w_onset
        self.w_pitch = w_pitch
        self.w_frame = w_frame

    def forward(self, onset_logits, frame_logits, pitch_logits,
                onset_targets, frame_targets, pitch_targets, lengths=None):
        B, T = onset_targets.shape
        if lengths is not None:
            mask = torch.arange(T, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            mask = torch.ones(B, T, dtype=torch.bool, device=onset_targets.device)

        l_onset = self.onset_loss(onset_logits, onset_targets, mask=mask)

        l_frame = F.binary_cross_entropy_with_logits(
            frame_logits.squeeze(-1)[mask], frame_targets[mask])

        voiced = mask & (frame_targets > 0.5)
        if voiced.any():
            l_pitch = self.pitch_loss(pitch_logits[voiced], pitch_targets[voiced])
        else:
            l_pitch = torch.tensor(0.0, device=onset_targets.device)

        total = self.w_onset * l_onset + self.w_pitch * l_pitch + self.w_frame * l_frame
        return {'total': total, 'onset': l_onset.detach(),
                'pitch': l_pitch.detach(), 'frame': l_frame.detach()}
