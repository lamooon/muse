from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np
import torch.nn as nn

@dataclass
class NoteEvent:
    start_time: float
    end_time: float
    pitch: int
    velocity: int = 100
    confidence: float = 1.0

@dataclass
class DrumHit:
    time: float
    drum_class: str
    velocity: int = 100
    confidence: float = 1.0

@dataclass
class ChordSegment:
    start_time: float
    end_time: float
    label: str
    confidence: float = 1.0

@dataclass
class TranscriptionResult:
    notes: List[NoteEvent] = field(default_factory=list)
    hits: Optional[List[DrumHit]] = None
    chords: Optional[List[ChordSegment]] = None
    raw_predictions: Dict[str, np.ndarray] = field(default_factory=dict)
    stem_audio_path: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

class BaseTranscriber(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def load_weights(self, path: str, device: str = "cpu") -> None:
        ...

    @abstractmethod
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        ...
