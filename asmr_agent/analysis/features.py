"""Extract the acoustic features and score timeline defined in §4.7."""

import math
from functools import cache
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy import fft, signal
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render.audio import DB_PER_DECADE, DTYPE, LEFT, RIGHT, db_to_amplitude
from asmr_agent.render.distance import distance_gain_db
from asmr_agent.render.spatial import positions_at_times
from asmr_agent.score.schema import Score

_FEATURES = load_config()["features"]
_FEATURE_COLUMNS = ["t_s", "track_id", "feature", "value"]
_TIMELINE_COLUMNS = ["t_s", "track_id", "event_id", "azimuth_deg", "distance_m", "gain_db_total"]
_MIX = "__mix__"


@cache
def load_librosa_features() -> None:
    # Resolve lazy imports so feature analysis can start as soon as the WAVs are ready.
    _ = (librosa.feature.spectral_centroid, librosa.onset.onset_strength,
         librosa.onset.onset_detect, librosa.amplitude_to_db)


def rms_db(frames: np.ndarray) -> np.ndarray:
    floor_power = db_to_amplitude(_FEATURES["db_floor"]) ** 2
    power = np.einsum("ij,ij->i", frames, frames, dtype=np.float64) / frames.shape[1]
    return DB_PER_DECADE / 2 * np.log10(np.maximum(power, floor_power))


def _frames(samples: np.ndarray, length: int, hop: int) -> np.ndarray:
    center = length // 2
    padded = np.pad(samples, (center, length - center - 1))
    return np.lib.stride_tricks.sliding_window_view(padded, length)[::hop]


def _sharpness(frames: np.ndarray, sample_rate: int) -> np.ndarray:
    from mosqito.sq_metrics import sharpness_din_st

    reference = _FEATURES["sharpness_full_scale_pa"]
    return np.array([sharpness_din_st(frame * reference, sample_rate)[0] for frame in frames])


def _measure(audio: np.ndarray, sample_rate: int, mix_rms: np.ndarray | None) -> dict[str, np.ndarray]:
    length = round(_FEATURES["frame_s"] * sample_rate)
    hop = round(_FEATURES["hop_s"] * sample_rate)
    mono = _frames((audio[:, LEFT] + audio[:, RIGHT]) / 2, length, hop)
    rms = rms_db(mono)
    ild = rms_db(_frames(audio[:, LEFT], length, hop)) - rms_db(_frames(audio[:, RIGHT], length, hop))

    window = signal.windows.hann(length, sym=False).astype(DTYPE)
    magnitude = np.abs(fft.rfft(mono * window, axis=1, workers=_FEATURES["fft_workers"], overwrite_x=True))
    frequencies = fft.rfftfreq(length, 1 / sample_rate)
    centroid = librosa.feature.spectral_centroid(S=magnitude.T, freq=frequencies)[0]
    # Convert the one-sided spectrum to energy, with no duplicated DC or Nyquist bin.
    power = magnitude ** 2
    power[:, 0] /= 2
    if length % 2 == 0:
        power[:, -1] /= 2
    total = power.sum(axis=1)
    hf = power[:, frequencies > _FEATURES["high_frequency_hz"]].sum(axis=1)
    ratio = np.divide(hf, total, out=np.zeros_like(total), where=total > 0)
    del power
    envelope = librosa.onset.onset_strength(
        S=librosa.amplitude_to_db(magnitude.T), sr=sample_rate, hop_length=hop, center=False,
    )
    onsets = librosa.onset.onset_detect(onset_envelope=envelope, sr=sample_rate, hop_length=hop)
    time = np.arange(len(mono)) * hop / sample_rate
    onset_time = time[onsets]
    half_window = _FEATURES["onset_window_s"] / 2
    onset_rate = (np.searchsorted(onset_time, time + half_window, side="right")
                  - np.searchsorted(onset_time, time - half_window))
    reference = rms if mix_rms is None else mix_rms
    active = (rms > _FEATURES["active_min_dbfs"]) & (rms > reference - _FEATURES["active_mix_delta_db"])
    metrics = dict(rms_db=rms, spectral_centroid_hz=centroid, hf_ratio=ratio,
                   onset_rate=onset_rate, ild_db=ild, active=active.astype(int))
    if _FEATURES["sharpness_enabled"]:
        metrics["sharpness_acum"] = _sharpness(mono, sample_rate)
    return metrics


def parameter_timeline(score: Score) -> pd.DataFrame:
    hop = round(_FEATURES["hop_s"] * score.meta.sample_rate)
    rate = score.meta.sample_rate
    parts = []
    for track in score.tracks:
        for event in track.events:
            resolved = event.resolved
            if resolved is None:
                raise ValueError(f"Missing resolved timing for {track.id}/{event.id}")
            start = round(resolved.start_s * rate)
            end = round(resolved.end_s * rate)
            samples = np.arange(math.ceil(start / hop) * hop, end, hop)
            t = samples / rate
            spatial = event.spatial
            if spatial.motion:
                az, _, distance = positions_at_times(spatial, (samples - start) / rate).T
            else:
                az = np.full(len(t), spatial.azimuth_deg)
                distance = np.full(len(t), spatial.distance_m)
            parts.append(pd.DataFrame(dict(
                t_s=t, track_id=track.id, event_id=event.id, azimuth_deg=az, distance_m=distance,
                gain_db_total=event.gain_db + track.params.gain_db
                + np.fromiter(map(distance_gain_db, distance), dtype=float, count=len(distance)),
            ), columns=_TIMELINE_COLUMNS))
    return pd.concat(parts, ignore_index=True)


def write_features(score: Score, out_dir: Path) -> None:
    paths = {_MIX: out_dir / "mix_prelimit.wav"}
    paths.update({track.id: out_dir / "stems" / f"{track.id}.wav" for track in score.tracks})
    if len(paths) != len(score.tracks) + 1:
        raise ValueError(f"Track ID {_MIX!r} is reserved for mix features.")
    all_features = []
    mix_rms = None
    for track_id, path in paths.items():
        audio, sample_rate = sf.read(path, dtype=DTYPE.name, always_2d=True)
        metrics = _measure(audio, sample_rate, mix_rms)
        if track_id == _MIX:
            mix_rms = metrics["rms_db"]
        t = np.arange(len(metrics["rms_db"])) * round(_FEATURES["hop_s"] * sample_rate) / sample_rate
        all_features.extend(pd.DataFrame(dict(t_s=t, track_id=track_id, feature=name, value=values))
                            for name, values in metrics.items())
    pd.concat(all_features, ignore_index=True)[_FEATURE_COLUMNS].to_parquet(
        out_dir / "features.parquet", index=False,
    )
    parameter_timeline(score).to_parquet(out_dir / "param_timeline.parquet", index=False)
