"""Interface for mono, 48 kHz, postprocessed whisper sources."""

from typing import Protocol

import numpy as np


class WhisperBackend(Protocol):
    name: str

    @property
    def version(self) -> str: ...

    def synthesize(self, text: str, voice_id: str, speed: float, seed: int) -> np.ndarray: ...
