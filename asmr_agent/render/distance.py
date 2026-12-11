"""Distance-dependent gain, near-field cues and air absorption (§4.5)."""

import numpy as np
from scipy.signal import butter, lfilter

from asmr_agent.config import load_config
from .audio import CHANNELS, DB_PER_DECADE, DTYPE, LEFT, RIGHT, db_to_amplitude

_DISTANCE = load_config()["render"]["distance"]


def distance_gain_db(distance_m: float) -> float:
    return float(np.clip(
        -DB_PER_DECADE * np.log10(distance_m / _DISTANCE["reference_m"]),
        *_DISTANCE["gain_db_range"],
    ))


def _nearfield_fraction(distance_m: float) -> float:
    return float(np.clip(
        (_DISTANCE["nearfield_threshold_m"] - distance_m) / _DISTANCE["nearfield_scaling_distance_m"],
        0,
        1,
    ))


def nearfield_shelf_db(distance_m: float) -> float:
    return _DISTANCE["nearfield_shelf_max_db"] * _nearfield_fraction(distance_m)


def nearfield_ild_db(distance_m: float, azimuth_deg: float) -> float:
    side = abs(np.sin(np.deg2rad(azimuth_deg)))
    return _DISTANCE["nearfield_ild_max_db"] * side * _nearfield_fraction(distance_m)


def ear_gains(distance_m: float, azimuth_deg: float) -> np.ndarray:
    """Apply the near-field ILD exclusively to the contralateral receiver."""
    gains = np.ones(CHANNELS, dtype=DTYPE)
    opposite = LEFT if azimuth_deg > 0 else RIGHT
    gains[opposite] = db_to_amplitude(-nearfield_ild_db(distance_m, azimuth_deg))
    return gains


def air_cutoff_hz(distance_m: float) -> float:
    low, high = _DISTANCE["air_cutoff_hz_range"]
    return float(np.clip(high / (1 + _DISTANCE["air_absorption_per_m"] * distance_m), low, high))


def _low_shelf(sample_rate: int, gain_db: float) -> tuple[np.ndarray, np.ndarray]:
    # Audio EQ Cookbook low shelf with unity shelf slope.
    amplitude = np.sqrt(db_to_amplitude(gain_db))
    angle = 2 * np.pi * _DISTANCE["nearfield_shelf_hz"] / sample_rate
    cosine = np.cos(angle)
    beta = np.sqrt(2 * amplitude) * np.sin(angle)
    plus, minus = amplitude + 1, amplitude - 1
    b = amplitude * np.array([
        plus - minus * cosine + beta,
        2 * (minus - plus * cosine),
        plus - minus * cosine - beta,
    ])
    a = np.array([
        plus + minus * cosine + beta,
        -2 * (minus + plus * cosine),
        plus + minus * cosine - beta,
    ])
    return b, a


class DistanceFilter:
    """Apply distance gain and mono filtering, with state shared across blocks."""

    def __init__(self, sample_rate: int, *, nearfield: bool = True):
        self.sample_rate = sample_rate
        self.nearfield = nearfield
        self._distance: float | None = None
        self._gain = 1.0
        # Both the shelf and the Butterworth low-pass are second-order IIRs.
        self._shelf_state = np.zeros(2)
        self._air_state = np.zeros(2)

    def process(self, mono: np.ndarray, distance_m: float) -> np.ndarray:
        if not mono.size:
            return mono
        previous_gain = self._gain
        if distance_m != self._distance:
            self._gain = db_to_amplitude(distance_gain_db(distance_m))
            if self.nearfield:
                self._shelf = _low_shelf(self.sample_rate, nearfield_shelf_db(distance_m))
            self._air = butter(2, air_cutoff_hz(distance_m), fs=self.sample_rate)
        if self._distance is not None and previous_gain != self._gain:
            mono = mono * np.linspace(previous_gain, self._gain, num=mono.size)
        else:
            mono = mono * self._gain
        self._distance = distance_m

        # Carry the transposed direct-form delay registers through coefficient changes.
        if self.nearfield:
            mono, self._shelf_state = lfilter(*self._shelf, mono, zi=self._shelf_state)
        mono, self._air_state = lfilter(*self._air, mono, zi=self._air_state)
        return mono.astype(DTYPE, copy=False)
