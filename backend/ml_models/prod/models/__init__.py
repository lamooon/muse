from .base import (
    BaseTranscriber, NoteEvent, DrumHit, ChordSegment, TranscriptionResult,
)

def get_architecture_class(name: str) -> type:
    """Lazy import to avoid loading all model deps at import time."""
    if name in ("vocal", "vocal_mert_unet"):
        from .vocal import VocalTranscriber
        return VocalTranscriber
    elif name in ("bass", "bass_mert_hcqt"):
        from .bass import BassTranscriber
        return BassTranscriber
    elif name in ("drums", "drums_beats_bigru"):
        from .drums import DrumTranscriber
        return DrumTranscriber
    elif name in ("chords", "chords_btc"):
        from .chords import ChordTranscriber
        return ChordTranscriber
    else:
        raise ValueError(f"Unknown architecture: {name}")
