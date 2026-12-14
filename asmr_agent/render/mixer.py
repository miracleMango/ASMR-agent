"""Per-track effects, ducking and mix loudness for the resolved renderer."""

from collections.abc import Mapping, Sequence
from math import exp

import numpy as np
from numba import njit
import pyloudnorm as pyln
from pedalboard import HighpassFilter, HighShelfFilter, LowpassFilter, LowShelfFilter, Pedalboard, Reverb
from scipy.ndimage import maximum_filter1d

from asmr_agent.config import load_config
from asmr_agent.score.schema import DuckingRule, TrackParams
from .audio import DB_PER_DECADE, DTYPE, db_to_amplitude

_MIXER = load_config()["render"]["mixer"]
_DUCKING = _MIXER["ducking"]
_LIMITER = _MIXER["limiter"]


def process_track(audio: np.ndarray, params: TrackParams, sample_rate: int) -> np.ndarray:
    """Apply track EQ, gain and a per-track wet-only send mixed with the dry signal."""
    eq = params.eq
    filters = []
    if eq.highpass_hz is not None:
        filters.append(HighpassFilter(cutoff_frequency_hz=eq.highpass_hz))
    if eq.lowpass_hz is not None:
        filters.append(LowpassFilter(cutoff_frequency_hz=eq.lowpass_hz))
    if eq.high_shelf_db:
        filters.append(HighShelfFilter(cutoff_frequency_hz=_MIXER["high_shelf_hz"], gain_db=eq.high_shelf_db))
    if eq.low_shelf_db:
        filters.append(LowShelfFilter(cutoff_frequency_hz=_MIXER["low_shelf_hz"], gain_db=eq.low_shelf_db))
    if filters:
        audio = Pedalboard(filters)(audio.T, sample_rate).T
    audio *= db_to_amplitude(params.gain_db)
    if params.reverb_send:
        # FreeVerb scales its built-in dry path. Add the original dry track at unity.
        reverb = Reverb(**_MIXER["reverb"], wet_level=params.reverb_send, dry_level=0)
        audio += reverb(audio.T, sample_rate).T
    return audio


@njit(cache=True)
def _follow(peaks: np.ndarray, sample_rate: int, attack_s: float, release_s: float) -> np.ndarray:
    attack = exp(-1 / (sample_rate * attack_s))
    release = exp(-1 / (sample_rate * release_s))
    envelope = np.empty_like(peaks)
    level = 0.0
    for index, peak in enumerate(peaks):
        peak = float(peak)
        coefficient = attack if peak > level else release
        level = peak + coefficient * (level - peak)
        envelope[index] = level
    return envelope


def apply_ducking(stems: Mapping[str, np.ndarray], rules: Sequence[DuckingRule], sample_rate: int) -> None:
    """Apply rules in score order, directly modifying the target stems."""
    threshold = _DUCKING["threshold_dbfs"]
    span = _DUCKING["full_duck_dbfs"] - threshold
    for rule in rules:
        peaks = np.max(np.abs(stems[rule.by]), axis=1)
        envelope = _follow(peaks, sample_rate, _DUCKING["attack_s"], _DUCKING["release_s"])
        # Clamp to the lower endpoint before log10 so silence maps to zero attenuation.
        envelope_db = DB_PER_DECADE * np.log10(np.maximum(envelope, db_to_amplitude(threshold)))
        fraction = np.clip((envelope_db - threshold) / span, 0, 1)
        stems[rule.target] *= db_to_amplitude(-rule.depth_db * fraction)[:, None]


def normalize_mix(stems: Mapping[str, np.ndarray], sample_rate: int, target_lufs: float) -> np.ndarray:
    """Sum the tracks and apply one integrated-loudness gain to every output."""
    first = next(iter(stems.values()))
    mix_prelimit = np.zeros_like(first)
    for stem in stems.values():
        mix_prelimit += stem
    meter = pyln.Meter(sample_rate)
    loudness = meter.integrated_loudness(mix_prelimit)
    if not np.isfinite(loudness):
        raise ValueError("The mix has no measurable integrated loudness")
    gain = 1.0
    for _ in range(_MIXER["loudness_calibration_passes"]):
        offset = target_lufs - loudness
        if abs(offset) <= _MIXER["loudness_calibration_tolerance_lu"]:
            break
        adjustment = db_to_amplitude(offset)
        gain *= adjustment
        mix_prelimit *= adjustment
        # Scaling can change which blocks are above the absolute BS.1770 gate.
        loudness = meter.integrated_loudness(mix_prelimit)
    for stem in stems.values():
        stem *= gain
    return mix_prelimit


def limit_mix(audio: np.ndarray, sample_rate: int, limiter_db: float) -> np.ndarray:
    """Apply a transparent, stereo-linked sample peak limiter without makeup gain."""
    ceiling = float(db_to_amplitude(limiter_db))
    peaks = np.max(np.abs(audio), axis=1)
    if float(peaks.max(initial=0)) <= ceiling:
        return audio

    window = round(sample_rate * _LIMITER["lookahead_s"]) + 1
    future_peaks = maximum_filter1d(peaks, size=window, origin=-(window // 2), mode="constant")
    envelope = _follow(future_peaks, sample_rate, _LIMITER["attack_s"], _LIMITER["release_s"])
    # Include the current peak so both channels are linked even during attack.
    envelope = np.maximum(envelope, peaks)
    gain = ceiling / np.maximum(envelope, ceiling)

    bound = DTYPE.type(ceiling)
    if float(bound) > ceiling:
        bound = np.nextafter(bound, DTYPE.type(0))
    return np.clip(audio * gain[:, None], -bound, bound)
