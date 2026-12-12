"""Quantitative checks on the persisted WAV deliverables (§7.1)."""

import json
from pathlib import Path

import numpy as np
import pyloudnorm
from scipy.ndimage import uniform_filter1d
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render.audio import CHANNELS, DB_PER_DECADE, DTYPE, LEFT, RIGHT, WAV_SUBTYPE
from asmr_agent.score.schema import Score, Track

_QA = load_config()["qa"]
_PCM_STEP = 1 / (1 << (int(WAV_SUBTYPE.removeprefix("PCM_")) - 1))
_QUANTIZATION_NOISE_POWER = _PCM_STEP ** 2 / 12  # Variance of uniform rounding noise over one step.


def _db(amplitude: float) -> float | None:
    return float(DB_PER_DECADE * np.log10(amplitude)) if amplitude > 0 else None


def _power(audio: np.ndarray) -> float:
    flat = audio.ravel()
    return float(np.einsum("i,i->", flat, flat, dtype=np.float64))


def _click_count(audio: np.ndarray, track: Track, rate: int) -> int:
    # Compare each ear to its own centered RMS and count each sample at most once.
    if len(audio) < 2:
        return 0
    neighborhood = round(_QA["click_local_rms_window_s"] * rate)
    discontinuities = np.zeros(len(audio) - 1, dtype=bool)
    for ear in (LEFT, RIGHT):
        signal = audio[:, ear]
        power = uniform_filter1d(signal ** 2, size=neighborhood, mode="nearest")
        local_rms = np.sqrt(np.maximum(power[1:], _QUANTIZATION_NOISE_POWER))
        discontinuities |= np.abs(np.diff(signal)) > local_rms * _QA["click_local_rms_multiplier"]
    candidates = np.flatnonzero(discontinuities) + 1
    onset_radius = round(_QA["click_onset_radius_s"] * rate)
    outside = np.ones(len(candidates), dtype=bool)
    for event in track.events:
        resolved = event.resolved
        if resolved is None:
            raise ValueError(f"Missing resolved timing for {track.id}/{event.id}")
        for onset in (resolved.start_s, *(resolved.onsets_s or ())):
            center = round(onset * rate)
            low, high = np.searchsorted(candidates, [center - onset_radius, center + onset_radius + 1])
            outside[low:high] = False
    return int(outside.sum())


def check_quality(score: Score, out_dir: Path) -> dict:
    """Measure saved results and write a machine-readable pass/fail report."""
    meta = score.meta
    entries = {track.id: out_dir / "stems" / f"{track.id}.wav" for track in score.tracks}
    checks = {}
    invalid = []
    durations = {}
    duration_issues = []

    def read(path: Path) -> np.ndarray:
        audio, rate = sf.read(path, dtype=DTYPE.name, always_2d=True)
        label = path.relative_to(out_dir).as_posix()
        if not np.isfinite(audio).all():
            invalid.append(label)
        if rate != meta.sample_rate or audio.shape[1] != CHANNELS:
            duration_issues.append(label)
        durations[label] = len(audio) / rate
        return audio

    mix = read(out_dir / "mix.wav")
    prelimit = read(out_dir / "mix_prelimit.wav")
    difference = -prelimit.astype(np.float64)
    count_by_track = {}
    same_shape = mix.shape == prelimit.shape
    for track in score.tracks:
        stem = read(entries[track.id])
        if stem.shape == prelimit.shape:
            difference += stem
        else:
            same_shape = False
        count_by_track[track.id] = (None if invalid or stem.shape[1] != CHANNELS
                                    else _click_count(stem, track, meta.sample_rate))

    peak = _db(float(np.max(np.abs(mix), initial=0))) if not invalid else None
    peak_limit = score.mix.limiter_db + _QA["peak_tolerance_db"]
    meter = pyloudnorm.Meter(meta.sample_rate)

    def loudness(audio: np.ndarray) -> float | None:
        if invalid or audio.shape[1] != CHANNELS or len(audio) < meter.block_size * meta.sample_rate:
            return None
        value = meter.integrated_loudness(audio)
        return float(value) if np.isfinite(value) else None

    prelimit_lufs = loudness(prelimit)
    mix_lufs = prelimit_lufs if np.array_equal(mix, prelimit) else loudness(mix)
    delta_lu = mix_lufs - prelimit_lufs if mix_lufs is not None and prelimit_lufs is not None else None
    tolerance = _QA["loudness_tolerance_lu"]
    warnings = []
    if mix_lufs is not None and abs(mix_lufs - meta.target_lufs) > tolerance:
        warnings.append(f"Final mix loudness {mix_lufs:.2f} LUFS differs from target {meta.target_lufs:.2f} LUFS.")

    relative_db = None
    if not invalid and same_shape:
        mix_energy = _power(prelimit)
        if mix_energy:
            relative_db = _db(np.sqrt(_power(difference) / mix_energy))
    consistency = not invalid and same_shape and (
        relative_db < _QA["stem_difference_max_db"] if relative_db is not None else not np.any(difference)
    )
    checks["finite"] = dict(passed=not invalid, files=invalid)
    checks["peak"] = dict(passed=not invalid and (peak is None or peak <= peak_limit),
                          dbfs=peak, max_dbfs=peak_limit)
    checks["loudness"] = dict(
        passed=prelimit_lufs is not None and abs(prelimit_lufs - meta.target_lufs) <= tolerance,
        prelimit_lufs=prelimit_lufs, mix_lufs=mix_lufs, limiter_delta_lu=delta_lu,
        target_lufs=meta.target_lufs, tolerance_lu=tolerance,
    )
    checks["stem_consistency"] = dict(passed=bool(consistency), relative_db=relative_db,
                                      max_db=_QA["stem_difference_max_db"])
    checks["clicks"] = dict(passed=all(count == 0 for count in count_by_track.values()), by_track=count_by_track,
                            local_rms_multiplier=_QA["click_local_rms_multiplier"],
                            local_rms_floor_dbfs=_db(np.sqrt(_QUANTIZATION_NOISE_POWER)),
                            rms_window_s=_QA["click_local_rms_window_s"], onset_radius_s=_QA["click_onset_radius_s"])
    checks["duration"] = dict(
        passed=not duration_issues and all(
            abs(actual - meta.duration_s) <= _QA["duration_tolerance_s"] for actual in durations.values()
        ),
        actual_s=durations, expected_s=meta.duration_s, tolerance_s=_QA["duration_tolerance_s"],
        invalid_format=duration_issues,
    )
    report = dict(passed=all(check["passed"] for check in checks.values()), checks=checks, warnings=warnings,
                  orientation_unit_test="tests/test_spatial.py::test_sofa_conversion_and_side_energy")
    (out_dir / "qa_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
