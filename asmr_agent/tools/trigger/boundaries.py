"""Sample-aligned quiet boundaries for slices and native texture windows."""

import numpy as np
from scipy.ndimage import uniform_filter1d

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE

SLICING = load_config()["library"]["slicing"]


def samples(seconds: float) -> int:
    return round(seconds * SAMPLE_RATE)


def sliding_rms(audio: np.ndarray, seconds: float) -> np.ndarray:
    power = uniform_filter1d(np.square(audio, dtype=np.float64), samples(seconds), mode="nearest")
    return np.sqrt(np.maximum(power, 0))


def crossing(audio: np.ndarray, target: int, low: int, high: int) -> int:
    radius = samples(SLICING["zero_cross_search_s"])
    left = max(low, target - radius, 1)
    right = min(high, target + radius, len(audio) - 1)
    if right < left:
        return target
    signs = np.signbit(audio[left - 1:right + 1])
    points = np.flatnonzero(signs[:-1] != signs[1:]) + left
    return int(points[np.argmin(abs(points - target))]) if len(points) else target


def valley(audio: np.ndarray, rms: np.ndarray, low: int, high: int) -> int:
    if low >= high:
        return low
    target = low + int(np.argmin(rms[low:high + 1]))
    return crossing(audio, target, low, high)
