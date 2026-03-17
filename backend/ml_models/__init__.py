# backend/ml_models/__init__.py
"""
ML Models package for audio transcription.
Exports the TranscriptionEngine and related utilities.
"""

from pathlib import Path

WEIGHTS_DIR = Path(__file__).parent / "prod" / "weights"

# Import main inference components from prod/
from .prod.inference import (
    TranscriptionEngine,
    TranscriptionConfig,
    NoteEvent,
    DrumHit,
    transcribe_stem,
    load_weights,
    # Model classes (for advanced usage)
    BassTranscriberSOTA,
    DrumTranscriber,
    DrumTranscriberV22,
    VocalTranscriber,
)

__all__ = [
    "WEIGHTS_DIR",
    "TranscriptionEngine",
    "TranscriptionConfig",
    "NoteEvent",
    "DrumHit",
    "transcribe_stem",
    "load_weights",
    "BassTranscriberSOTA",
    "DrumTranscriber",
    "DrumTranscriberV22",
    "VocalTranscriber",
]