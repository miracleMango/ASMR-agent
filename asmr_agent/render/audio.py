"""Shared audio units and loading for already-normalized source assets."""

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from asmr_agent.config import load_config

_AUDIO = load_config()["audio"]
DTYPE = np.dtype(_AUDIO["dtype"])
SAMPLE_RATE = _AUDIO["sample_rate"]
CHANNELS = _AUDIO["output_channels"]
LEFT = _AUDIO["left_channel_index"]
RIGHT = CHANNELS - 1 - LEFT
WAV_SUBTYPE = _AUDIO["wav_subtype"]

# 20 log10(amplitude) is the amplitude definition of dB.
DB_PER_DECADE = 20


def db_to_amplitude(db):
    return np.power(10.0, db / DB_PER_DECADE)


def fade_edges(audio: np.ndarray, attack: int, release: int) -> None:
    """Apply half-cosine attack and cosine-squared release in place."""
    if attack:
        phase = np.linspace(0, np.pi, attack)
        audio[:attack] *= ((1 - np.cos(phase)) / 2).astype(DTYPE)
    if release:
        phase = np.linspace(0, np.pi / 2, release)
        audio[-release:] *= (np.cos(phase) ** 2).astype(DTYPE)
        audio[-1] = 0


def load_mono(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load a resolved asset, downmixing and resampling at the input boundary."""
    channels, original_rate = sf.read(path, dtype=DTYPE.name, always_2d=True)
    if not channels.size or not np.isfinite(channels).all():
        raise ValueError(f"Expected a nonempty, finite audio asset at {path}")
    mono = channels.mean(axis=1, dtype=DTYPE)
    if original_rate != sample_rate:
        mono = soxr.resample(mono, original_rate, sample_rate, quality=_AUDIO["resampling_quality"])
    return mono.clip(*_AUDIO["sample_range"])


def normalize_asset(mono: np.ndarray) -> np.ndarray:
    """Apply §2 active RMS normalization to freshly synthesized assets."""
    magnitude = np.abs(mono)
    threshold = magnitude.max(initial=0) * db_to_amplitude(-_AUDIO["asset_active_db_below_peak"])
    active = mono[magnitude > threshold]
    if not active.size:
        return mono.astype(DTYPE)
    rms = np.sqrt(np.mean(np.square(active, dtype=np.float64)))
    return (mono * (db_to_amplitude(_AUDIO["asset_rms_dbfs"]) / rms)).astype(DTYPE)
