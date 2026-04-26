import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict
from .config import ModelConfig, PipelineConfig
from .models import get_architecture_class
from .models.base import BaseTranscriber

class ModelRegistry:
    def __init__(self, weights_dir: Path, device: str = "cpu"):
        self.weights_dir = Path(weights_dir)
        self.device = device
        self._models: Dict[str, BaseTranscriber] = {}

    def get(self, instrument: str, config: ModelConfig) -> BaseTranscriber:
        if instrument not in self._models:
            cls = get_architecture_class(config.architecture)
            model = cls(config=config)
            weights_path = self.weights_dir / config.weights_file
            if weights_path.exists():
                model.load_weights(str(weights_path), self.device)
            model.to(self.device)
            model.eval()
            self._models[instrument] = model
        return self._models[instrument]

    def warmup(self, config: PipelineConfig) -> None:
        for instrument, model_config in config.models.items():
            try:
                self.get(instrument, model_config)
                print(f"  Loaded {instrument} ({model_config.architecture})")
            except Exception as e:
                print(f"  Failed to load {instrument}: {e}")

    def is_loaded(self, instrument: str) -> bool:
        return instrument in self._models
