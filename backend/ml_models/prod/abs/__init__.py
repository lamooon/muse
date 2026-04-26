"""Analysis-by-Synthesis refinement.

Public API
----------
``refine`` module
    High-level orchestration over per-instrument and pipeline-level AbS.
    Used directly by ``engine.py`` and a few API task entry points.

``drum`` module
    Drum-specific Stage 3 post-processing (verifier-free).

DSP refinement
    ``dsp.refine_dsp`` — dual-pass (harmonic synth + rhythm CNN) refinement.
    ``spectral.refine_spectral`` — spectral residual refinement.

Synth checkpoints
    ``load_harmonic_synth`` / ``load_rhythm_model`` — load DDSP checkpoints
    from ``prod/weights/`` if present, else return ``None`` so callers
    drop back to the DSP-only path.
"""
from pathlib import Path
from typing import Optional

import torch

from .dsp import refine_dsp
from .refine import (
    refine_per_instrument,
    refine_pipeline,
    refine_drum_hits,
    refine_chords,
    refine_chords_stem_informed,
)
from .spectral import refine_spectral
from .rhythm_model import RhythmModel
from .synths.base import Synth
from .synths.bass import BassSynth
from .synths.vocal import VocalSynth
from .synths.chord import ChordSynth

_WEIGHTS_DIR = Path(__file__).parent.parent / "weights"


def load_harmonic_synth(instrument: str) -> Optional[Synth]:
    path = _WEIGHTS_DIR / f"{instrument}_harmonic.pt"
    if not path.exists():
        return None
    if instrument == "chords":
        synth: Synth = ChordSynth()
    elif instrument == "vocal":
        synth = VocalSynth()
    elif instrument == "bass":
        synth = BassSynth()
    else:
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    synth.load_state_dict(state)
    synth.eval()
    return synth


def load_rhythm_model(instrument: str) -> Optional[RhythmModel]:
    path = _WEIGHTS_DIR / f"{instrument}_rhythm.pt"
    if not path.exists():
        return None
    model = RhythmModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


__all__ = [
    "refine_per_instrument",
    "refine_pipeline",
    "refine_drum_hits",
    "refine_chords",
    "refine_chords_stem_informed",
    "refine_dsp",
    "refine_spectral",
    "load_harmonic_synth",
    "load_rhythm_model",
    "VocalSynth",
    "BassSynth",
    "ChordSynth",
    "RhythmModel",
    "Synth",
]
