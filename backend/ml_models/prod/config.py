from dataclasses import dataclass, field
from typing import Dict, Tuple, Any

@dataclass
class ModelConfig:
    architecture: str
    weights_file: str
    sample_rate: int
    hop_length: int
    midi_range: Tuple[int, int]
    num_classes: int
    extra: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PipelineConfig:
    models: Dict[str, ModelConfig] = field(default_factory=dict)
    demucs_model: str = "htdemucs"
    abs_per_instrument: bool = True
    abs_pipeline: bool = True
    abs_pipeline_max_iter: int = 3
    abs_per_instrument_max_iter: int = 5
    quantize_grid: str = "16th"
    dereverb_stems: bool = False  # WPE dereverberation on non-drum stems
    abs_max_iter_harmonic: int = 5
    abs_max_iter_rhythm: int = 5
    device: str = "cpu"

STEM_TO_INSTRUMENT = {
    "vocals": "vocals",
    "bass": "bass",
    "drums": "drums",
    "other": "chords",
}

DEFAULT_CONFIG = PipelineConfig(
    models={
        "vocals": ModelConfig(
            architecture="vocal",
            weights_file="vocal.pt",
            sample_rate=24000,
            hop_length=240,
            midi_range=(21, 108),
            num_classes=89,
            extra={
                "mert_model": "m-a-p/MERT-v1-95M",
                "mert_dim": 768,
                "onset_weights_file": "vocal_onset.pt",
                "onset_hop_length": 128,
                "onset_n_mels": 128,
                "onset_fmin": 50.0,
                "onset_fmax": 8000.0,
                "onset_fps": 187.5,
                "onset_b_threshold": 0.5,
                "onset_min_separation_ms": 50.0,
            },
        ),
        "bass": ModelConfig(
            architecture="bass",
            weights_file="bass_onset.pt",
            sample_rate=22050,
            hop_length=256,
            midi_range=(28, 67),
            num_classes=41,
            extra={
                "onset_weights_file": "bass_onset.pt",
                "onset_hop_length": 128,
                "onset_n_mels": 128,
                "onset_fmin": 30.0,
                "onset_fmax": 4000.0,
                "onset_fps": 172.27,
                "onset_b_threshold": 0.6,
                "onset_min_separation_ms": 50.0,
            },
        ),
        "drums": ModelConfig(
            architecture="drums",
            weights_file="drums.pt",  # STAR Drums fine-tuned
            sample_rate=16000,
            hop_length=160,  # 100Hz (MERT ~50Hz interpolated to 100Hz)
            midi_range=(0, 0),
            num_classes=5,
            extra={"mert_model": "m-a-p/MERT-v1-95M"},
        ),
        "chords": ModelConfig(
            architecture="chords_btc",
            weights_file="btc_model.pt",
            sample_rate=22050,
            hop_length=2048,
            midi_range=(0, 0),
            num_classes=170,
        ),
    }
)
