"""CPU CLAP inference for the Freesound library and English text queries."""

from functools import cached_property
from pathlib import Path

import numpy as np

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE


class ClapEncoder:
    def __init__(self, model_id: str | None = None, *, offline: bool = False):
        self.offline = offline
        config = load_config()
        self.model_id = model_id or config["library"]["clap_model"]
        self.cache_dir = Path(config["paths"]["cache_dir"]) / "clap"

    def _load(self, pretrained_class):
        try:
            return pretrained_class.from_pretrained(self.model_id, cache_dir=self.cache_dir, local_files_only=True)
        except OSError:
            if self.offline:
                raise
            return pretrained_class.from_pretrained(self.model_id, cache_dir=self.cache_dir)

    @cached_property
    def model(self):
        from transformers import ClapModel

        return self._load(ClapModel).cpu().eval()

    @cached_property
    def feature_extractor(self):
        from transformers import ClapFeatureExtractor

        return self._load(ClapFeatureExtractor)

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return self._load(AutoTokenizer)

    def _encode(self, infer, inputs) -> np.ndarray:
        from torch import inference_mode

        with inference_mode():
            result = infer(**inputs)
        # Transformers 4 returns a tensor, while 5 returns a model output.
        embedding = getattr(result, "pooler_output", result)
        return embedding.cpu().numpy().astype(DTYPE, copy=False)

    def audio(self, clips: list[np.ndarray]) -> np.ndarray:
        extractor = self.feature_extractor
        limit = extractor.nb_max_samples
        centered = []
        for clip in clips:
            # Supply at most one CLAP window to avoid its global random crop.
            start = max(0, (len(clip) - limit) // 2)
            centered.append(clip[start:start + limit])
        inputs = extractor(centered, sampling_rate=SAMPLE_RATE, truncation="rand_trunc", return_tensors="pt")
        return self._encode(self.model.get_audio_features, inputs)

    def text(self, query: str) -> np.ndarray:
        inputs = self.tokenizer([query], truncation=True, return_tensors="pt")
        return self._encode(self.model.get_text_features, inputs)[0]
