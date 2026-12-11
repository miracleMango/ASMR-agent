"""Sample grid and output range shared by the mono event resolvers."""

import numpy as np

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE
from asmr_agent.score.schema import Resolved

_LOW, _HIGH = load_config()["audio"]["sample_range"]


def event_samples(start_s: float, end_s: float) -> int:
    # The T2 renderer rounds absolute timestamps independently.
    return round(end_s * SAMPLE_RATE) - round(start_s * SAMPLE_RATE)


def fit_sample_range(audio: np.ndarray, resolved: Resolved) -> None:
    """Preserve relative levels when overlapping source segments would clip."""
    scale = max(audio.max(initial=0) / _HIGH, audio.min(initial=0) / _LOW)
    if scale > 1:
        audio /= scale
        warning = "Overlapping source audio exceeded full scale; reduced event audio uniformly."
        if warning not in resolved.warnings:
            resolved.warnings.append(warning)
