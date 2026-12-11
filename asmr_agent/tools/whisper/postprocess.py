"""Convert a native-rate TTS waveform to the pipeline's mono source format."""

import numpy as np
from pedalboard import Compressor, HighpassFilter
from scipy.signal import butter, sosfilt
import soxr

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE, db_to_amplitude, normalize_asset

_CONFIG = load_config()
_AUDIO = _CONFIG["audio"]
_WHISPER = _CONFIG["whisper"]


def postprocess(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample, trim, filter, de-ess and apply active RMS normalization."""
    mono = np.asarray(audio, dtype=DTYPE)
    if mono.ndim == 2:
        mono = mono.mean(axis=1, dtype=DTYPE)
    if sample_rate <= 0 or mono.ndim != 1 or not mono.size or not np.isfinite(mono).all():
        raise ValueError("Expected finite, nonempty TTS audio and a positive sample rate")
    if sample_rate != SAMPLE_RATE:
        mono = soxr.resample(mono, sample_rate, SAMPLE_RATE, quality=_AUDIO["resampling_quality"])
        if not mono.size:
            raise ValueError("TTS audio is too short to resample")

    magnitude = np.abs(mono)
    threshold = magnitude.max() * db_to_amplitude(-_WHISPER["trim_db_below_peak"])
    active = np.flatnonzero(magnitude > threshold)
    if not active.size:
        return mono
    padding = round(_WHISPER["trim_padding_s"] * SAMPLE_RATE)
    mono = mono[max(0, active[0] - padding):active[-1] + padding + 1]
    mono = HighpassFilter(cutoff_frequency_hz=_WHISPER["highpass_hz"])(mono, SAMPLE_RATE)

    # Subtract and replace only the sibilant band, with the same filter phase.
    deesser = _WHISPER["deesser"]
    sos = butter(
        deesser["filter_order"], deesser["frequency_hz_range"],
        btype="bandpass", fs=SAMPLE_RATE, output="sos",
    )
    band = sosfilt(sos, mono).astype(DTYPE)
    compressor = Compressor(
        threshold_db=deesser["threshold_dbfs"], ratio=deesser["ratio"],
        attack_ms=deesser["attack_ms"], release_ms=deesser["release_ms"],
    )
    mono += compressor(band, SAMPLE_RATE) - band

    normalized = normalize_asset(mono)
    low, high = _AUDIO["sample_range"]
    peak_scale = max(1, normalized.max() / high, normalized.min() / low)
    return normalized / peak_scale
