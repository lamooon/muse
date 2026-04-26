"""RMVPE — Robust Model for Vocal Pitch Estimation in Polyphonic Music.

Vendored from https://github.com/yxlllc/RMVPE (Wei et al., 2023).
Weights: rmvpe.pt from https://huggingface.co/lj1995/VoiceConversionWebUI
"""
from .inference import RMVPE

__all__ = ["RMVPE"]
