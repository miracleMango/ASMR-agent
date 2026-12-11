"""Offline TTS backend using a fixed local WAV."""

from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE
from .postprocess import postprocess

_SETTINGS = load_config()["whisper"]["fixture"]


class FixtureBackend:
    name = "fixture"

    def __init__(self, path: Path | None = None):
        if path is None:
            path = Path(__file__).resolve().parents[3] / _SETTINGS["wav"]
        wav = Path(path).read_bytes()
        self.version = sha256(wav).hexdigest()
        self._audio, self._sample_rate = sf.read(BytesIO(wav), dtype=DTYPE.name, always_2d=True)
        if not len(self._audio):
            raise ValueError("The TTS fixture WAV is empty")

    def synthesize(self, text: str, voice_id: str, speed: float, seed: int) -> np.ndarray:
        characters = sum(not character.isspace() for character in text)
        if not characters or not isfinite(speed) or speed <= 0:
            raise ValueError("Fixture synthesis requires text and a positive speed")
        sample_count = max(1, round(self._sample_rate * characters / (_SETTINGS["chars_per_second"] * speed)))
        repeated = self._audio[np.arange(sample_count) % len(self._audio)]
        return postprocess(repeated, self._sample_rate)
