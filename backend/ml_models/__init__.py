# backend/ml_models/__init__.py
"""
ML Models package for audio transcription.
Exports the TranscriptionEngine v2 and related types.
"""

from pathlib import Path

WEIGHTS_DIR = Path(__file__).parent / "prod" / "weights"

# Pipeline v2 imports
from .prod.engine import TranscriptionEngine
from .prod.models.base import NoteEvent, DrumHit, TranscriptionResult
from .prod.config import PipelineConfig, DEFAULT_CONFIG

__all__ = [
    "WEIGHTS_DIR",
    "TranscriptionEngine",
    "NoteEvent",
    "DrumHit",
    "TranscriptionResult",
    "PipelineConfig",
    "DEFAULT_CONFIG",
]
