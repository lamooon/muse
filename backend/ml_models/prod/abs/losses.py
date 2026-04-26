"""Loss functions for AbS v4 dual-submodel refinement."""
import torch


def onset_weighted_envelope_loss(
    real_envelope: torch.Tensor,
    pred_envelope: torch.Tensor,
    onset_mask: torch.Tensor,
    alpha: float = 2.0,
) -> torch.Tensor:
    """Onset-weighted L1 loss between amplitude envelopes.

    Args:
        real_envelope: [B, T_frames] real audio RMS envelope.
        pred_envelope: [B, T_frames] predicted envelope from rhythm model.
        onset_mask: [B, T_frames] binary mask, 1.0 within 50ms of note onsets.
        alpha: onset region extra weight (total weight = 1 + alpha).

    Returns:
        Scalar loss (mean over batch and time).
    """
    weight = 1.0 + alpha * onset_mask  # [B, T]
    return (weight * (real_envelope - pred_envelope).abs()).mean()
