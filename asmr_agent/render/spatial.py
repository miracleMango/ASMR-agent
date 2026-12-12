"""Render a mono source through measured, direction-dependent HRIRs."""

from pathlib import Path

import numpy as np
from scipy.signal import oaconvolve
from scipy.spatial import cKDTree

from asmr_agent.config import load_config
from asmr_agent.score.schema import Spatial
from .audio import CHANNELS, DTYPE, SAMPLE_RATE
from .distance import DistanceFilter, ear_gains

_CONFIG = load_config()
_SPATIAL = _CONFIG["render"]["spatial"]
BLOCK_SAMPLES = _SPATIAL["block_samples"]
TURN_DEG = _SPATIAL["azimuth_turn_deg"]


def sofa_azimuth(azimuth_deg: float) -> float:
    return (-azimuth_deg) % TURN_DEG


def block_positions(spatial: Spatial, samples: int, sample_rate: int) -> np.ndarray:
    """Resolve inherited axes and interpolate along the shortest azimuth path."""
    return positions_at_times(spatial, np.arange(0, samples, BLOCK_SAMPLES) / sample_rate)


def positions_at_times(spatial: Spatial, times_s: np.ndarray) -> np.ndarray:
    """Sample the same motion curve for rendering or the parameter timeline."""
    coordinates = {0.0: (spatial.azimuth_deg, spatial.elevation_deg, spatial.distance_m)}
    for frame in spatial.motion_with_defaults():
        coordinates[frame.t] = (frame.az, frame.el, frame.dist)
    times = list(coordinates)
    azimuth, elevation, distance = np.asarray(list(coordinates.values())).T
    unwrapped = np.unwrap(azimuth, period=TURN_DEG)
    half_turn = TURN_DEG / 2
    interpolated_azimuth = (np.interp(times_s, times, unwrapped) + half_turn) % TURN_DEG - half_turn
    return np.column_stack((
        interpolated_azimuth,
        np.interp(times_s, times, elevation),
        np.interp(times_s, times, distance),
    ))


def _unit_vectors(azimuth_deg, elevation_deg) -> np.ndarray:
    azimuth, elevation = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    return np.stack((
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
    ), axis=-1)


class HRTF:
    """Nearest measured HRIR using Cartesian unit directions as KD-tree keys."""

    def __init__(self, path: Path | None = None, sample_rate: int = SAMPLE_RATE):
        if path is None:
            root = Path(__file__).resolve().parents[2]
            path = root / _CONFIG["paths"]["hrtf_dir"] / _SPATIAL["sofa_filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing SOFA file {path}. Run python scripts/download_hrtf.py.")

        import sofar

        sofa = sofar.read_sofa(str(path), verbose=False)
        if not np.all(np.asarray(sofa.Data_SamplingRate) == sample_rate):
            raise ValueError(f"Expected {sample_rate} Hz HRIRs in {path}")
        if sofa.SourcePosition_Type != "spherical" or not sofa.SourcePosition_Units.startswith("degree, degree"):
            raise ValueError(f"Expected spherical SOFA directions in degrees in {path}")
        # SADIE II embeds its interaural delay in the impulse responses.
        if np.any(sofa.Data_Delay):
            raise ValueError(f"Expected embedded delays in {path}")
        directions = np.asarray(sofa.SourcePosition)
        impulses = np.asarray(sofa.Data_IR, dtype=DTYPE)
        if impulses.ndim != 3 or impulses.shape[:2] != (len(directions), CHANNELS):
            raise ValueError(f"Expected two HRIR receivers per measurement in {path}")
        self._tree = cKDTree(_unit_vectors(directions[:, 0], directions[:, 1]))
        self.impulses = np.ascontiguousarray(impulses.transpose(0, 2, 1))

    def nearest_index(self, azimuth_deg: float, elevation_deg: float) -> int:
        direction = _unit_vectors(sofa_azimuth(azimuth_deg), elevation_deg)
        return int(self._tree.query(direction)[1])


def _convolve(mono: np.ndarray, hrir: np.ndarray) -> np.ndarray:
    return oaconvolve(mono[:, None], hrir, mode="full", axes=0)


def render_static(
    mono: np.ndarray, hrtf: HRTF, sample_rate: int, azimuth_deg: float, elevation_deg: float, distance_m: float,
) -> np.ndarray:
    filtered = DistanceFilter(sample_rate).process(mono, distance_m)
    index = hrtf.nearest_index(azimuth_deg, elevation_deg)
    return _convolve(filtered, hrtf.impulses[index]) * ear_gains(distance_m, azimuth_deg)


def render_motion(mono: np.ndarray, hrtf: HRTF, sample_rate: int, positions: np.ndarray) -> np.ndarray:
    """Render one (azimuth, elevation, distance) position per source block."""
    tail = hrtf.impulses.shape[1] - 1
    output = np.zeros((mono.size + tail, CHANNELS), dtype=DTYPE)
    distance = DistanceFilter(sample_rate)
    previous_index = None
    previous_gains = None
    for start, (azimuth, elevation, meters) in zip(range(0, mono.size, BLOCK_SAMPLES), positions, strict=True):
        block = distance.process(mono[start:start + BLOCK_SAMPLES], meters)
        index = hrtf.nearest_index(azimuth, elevation)
        gains = ear_gains(meters, azimuth)
        wet = _convolve(block, hrtf.impulses[index])
        if previous_index is not None and (index != previous_index or not np.array_equal(gains, previous_gains)):
            # Finish the fade before the tail, then overlap-add the full convolution.
            blend = np.ones((len(wet), 1), dtype=DTYPE)
            blend[:len(block), 0] = np.linspace(0, 1, len(block), dtype=DTYPE)
            old = wet if index == previous_index else _convolve(block, hrtf.impulses[previous_index])
            wet = (1 - blend) * old * previous_gains + blend * wet * gains
        else:
            wet *= gains
        output[start:start + len(wet)] += wet
        previous_index, previous_gains = index, gains
    return output
