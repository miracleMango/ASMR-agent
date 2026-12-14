"""Descriptor-matched texture stitching from a single recording."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, signal
from scipy.interpolate import PchipInterpolator
from scipy.spatial.distance import cdist
import soxr

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE, db_to_amplitude, fade_edges
from asmr_agent.score.schema import Rhythm, TriggerSource
from .boundaries import SLICING, crossing, samples, sliding_rms

_CONFIG = load_config()
_TRIGGER = _CONFIG["trigger"]
_CFG = _TRIGGER["texture"]
_FRAME = samples(_CFG["frame_s"])
_HOP = samples(_CFG["hop_s"])
_EPS = np.finfo(DTYPE).eps
_SEMITONES_PER_OCTAVE = 12


@dataclass(frozen=True)
class Seam:
    start: int
    length: int
    outgoing: int
    incoming: int


def descriptors(audio: np.ndarray) -> np.ndarray:
    frames = sliding_window_view(audio, _FRAME)[::_HOP]
    spectrum = np.abs(fft.rfft(frames * np.hanning(_FRAME).astype(DTYPE), axis=1))
    frequencies = fft.rfftfreq(_FRAME, 1 / SAMPLE_RATE)
    edges = np.geomspace(*_CFG["frequency_range_hz"], _CFG["num_log_bands"] + 1)
    bins = np.searchsorted(frequencies, edges)
    magnitudes = np.add.reduceat(spectrum[:, :bins[-1]], bins[:-1], axis=1) / np.diff(bins)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    power = spectrum ** 2 + _EPS
    flatness = np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)
    return np.column_stack((np.log(magnitudes + _EPS), np.log(rms + _EPS), flatness))


def standardize(pool: list[np.ndarray]) -> list[np.ndarray]:
    all_frames = np.concatenate(pool)
    center = all_frames.mean(axis=0)
    scale = np.maximum(all_frames.std(axis=0), _EPS)
    return [(features - center) / scale for features in pool]


def seam_candidates(a: np.ndarray, b: np.ndarray, overlap: int, same: bool,
                    min_exit: int = 0) -> np.ndarray:
    """Return frame-aligned sample pairs ordered by mean trajectory cost."""
    k = max(1, round(overlap / _HOP))
    out_low, out_high = _CFG["exit_range"]
    in_low, in_high = _CFG["entry_range"]
    exits = np.arange(max(int(np.ceil(out_low * len(a))), int(np.ceil(min_exit / _HOP))),
                      int(out_high * len(a)) - k + 1)
    entries = np.arange(int(np.ceil(in_low * len(b))), min(int(in_high * len(b)), len(b) - k) + 1)
    if not len(exits) or not len(entries):
        raise ValueError("No viable texture seam in this recording")
    # Each trajectory sum is a diagonal sum in the pairwise frame cost matrix.
    left = a[exits[0]:exits[-1] + k]
    right = b[entries[0]:entries[-1] + k]
    distances = cdist(left, right, metric="sqeuclidean")
    cost = np.zeros((len(exits), len(entries)))
    for offset in range(k):
        cost += distances[offset:offset + len(exits), offset:offset + len(entries)]
    cost /= k
    energy_out = sliding_window_view(left[:, -2], k).mean(axis=1)
    energy_in = sliding_window_view(right[:, -2], k).mean(axis=1)
    cost += _CFG["rms_valley_weight"] * np.maximum(0, (energy_out[:, None] + energy_in) / 2)
    if same:
        minimum = max(samples(_CFG["min_jump_distance_s"]), 2 * overlap)
        cost[(exits[:, None] - entries) * _HOP < minimum] = np.inf
    count = min(_CFG["top_k_seams"], int(np.isfinite(cost).sum()))
    if not count:
        raise ValueError("Recording too short for the minimum texture jump")
    best = np.argpartition(cost.ravel(), count - 1)[:count]
    row, col = np.unravel_index(best[np.argsort(cost.ravel()[best])], cost.shape)
    return np.column_stack((exits[row], entries[col])) * _HOP


def align_phase(outgoing: np.ndarray, clip: np.ndarray, entry: int, max_entry: int) -> int:
    radius = samples(_CFG["phase_align_max_lag_s"])
    low = max(0, entry - radius)
    high = min(entry + radius, len(clip) - len(outgoing), max_entry)
    region = clip[low:high + len(outgoing)].astype(np.float64)
    correlation = signal.correlate(region, outgoing.astype(np.float64), mode="valid", method="fft")
    cumulative = np.concatenate(([0.0], np.cumsum(region ** 2)))
    energy = cumulative[len(outgoing):] - cumulative[:-len(outgoing)]
    # The norm of the fixed outgoing window cancels in the argmax.
    return low + int(np.argmax(correlation / np.sqrt(np.maximum(energy, _EPS))))


def equal_power(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    theta = np.linspace(0, np.pi / 2, len(left))
    return (np.cos(theta) * left + np.sin(theta) * right).astype(DTYPE)


def _native_window(audio: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    slack = len(audio) - length
    if not slack:
        return audio.copy()
    target = int(rng.integers(slack + 1))
    radius = samples(SLICING["phrase_search_s"])
    low, high = max(0, target - radius), min(slack, target + radius)
    rms = sliding_rms(audio, SLICING["phrase_rms_s"])
    # A fixed-length window has one degree of freedom. Minimize both edge energies.
    energy = rms[low:high + 1] + rms[low + length - 1:high + length]
    start = crossing(audio, low + int(energy.argmin()), low, high)
    return audio[start:start + length].copy()


def _vary(clip: np.ndarray, variation: float, rng: np.random.Generator, target: int):
    pitch = rng.uniform(-1, 1) * variation * _CFG["pitch_variation_semitones"]
    gain = rng.uniform(-1, 1) * variation * _CFG["gain_variation_db"]
    ratio = 2 ** (pitch / _SEMITONES_PER_OCTAVE)
    if len(clip) >= target:
        ratio = min(ratio, len(clip) / target)
    if ratio != 1:
        clip = soxr.resample(clip, SAMPLE_RATE * ratio, SAMPLE_RATE,
                             quality=_CONFIG["audio"]["resampling_quality"])
    return (clip * db_to_amplitude(gain)).astype(DTYPE), ratio


def stitch(
    clips: list[np.ndarray], length: int, variation: float, selection_rng: np.random.Generator,
    variation_rng: np.random.Generator,
) -> tuple[np.ndarray, list[Seam]]:
    """Alternate same-source recordings. Seam positions are relative to the output."""
    current, ratio = _vary(clips[0], variation, variation_rng, length)
    if len(current) >= length:
        return _native_window(current, length, selection_rng), []
    features = standardize([descriptors(clip) for clip in clips])
    output = np.empty(length, dtype=DTYPE)
    seams = []
    position = cursor = index = 0
    while length - position > len(current) - cursor:
        following = (index + 1) % len(clips)
        incoming, next_ratio = _vary(clips[following], variation, variation_rng, length)
        overlap = min(samples(_CFG["crossfade_s"]), int(_CFG["max_overlap_ratio"] * min(len(current), len(incoming))))
        candidates = seam_candidates(features[index], features[following], overlap, index == following,
                                     round(cursor * ratio))
        exit_sample, entry = candidates[selection_rng.integers(len(candidates))]
        # Map native descriptor coordinates into the resampled segments.
        exit_sample = round(exit_sample / ratio)
        max_entry = len(incoming) - overlap
        if index == following:
            max_entry = min(max_entry, exit_sample - max(samples(_CFG["min_jump_distance_s"]), 2 * overlap))
        entry = min(round(entry / next_ratio), max_entry)
        left = current[exit_sample:exit_sample + overlap]
        entry = align_phase(left, incoming, entry, max_entry)
        seam_start = position + exit_sample - cursor
        output[position:seam_start] = current[cursor:exit_sample]
        output[seam_start:seam_start + overlap] = equal_power(left, incoming[entry:entry + overlap])
        seams.append(Seam(seam_start, overlap, exit_sample, entry))
        position, cursor = seam_start + overlap, entry + overlap
        current, ratio, index = incoming, next_ratio, following
    output[position:] = current[cursor:cursor + length - position]
    return output, seams


def modulation(samples_count: int, source: TriggerSource, rng: np.random.Generator) -> np.ndarray:
    rate = np.clip(_CFG["modulation_rate_factor"] * source.density_hz, *_CFG["modulation_rate_range_hz"])
    density = source.density_hz / _CONFIG["score"]["trigger"]["density_hz_range"][1]
    floor = db_to_amplitude(_CFG["modulation_floor_db"])
    shallow, deep = _CFG["modulation_depth_range"]
    depth = deep - density * (deep - shallow)
    high, low = _CFG["modulation_duty_exponent_range"]
    exponent = low + density * (high - low)
    t = np.arange(samples_count, dtype=np.float64) / SAMPLE_RATE
    phase = t * rate
    if source.rhythm == Rhythm.JITTERED:
        knots = [0.0]
        while knots[-1] < t[-1] or len(knots) < 2:
            knots.append(knots[-1] + rng.uniform(*_TRIGGER["jitter_interval_multiplier_range"]) / rate)
        phase = PchipInterpolator(knots, np.arange(len(knots)))(t)
    elif source.rhythm == Rhythm.CLUSTERED:
        start = 0
        while start < samples_count:
            count = rng.integers(*_CFG["modulation_cluster_size"], endpoint=True)
            stop = start + round(count * SAMPLE_RATE / rate)
            pause = round(SAMPLE_RATE / rate)
            phase[start:stop] = np.linspace(0, count, stop - start, endpoint=False)[:samples_count - start]
            phase[stop:stop + pause] = count
            start = stop + pause
    wave = ((1 - np.cos(2 * np.pi * phase)) / 2) ** exponent
    # Lower density reduces peak duty cycle and the overall envelope level.
    return (floor + (1 - floor) * (1 - depth * (1 - wave)) * (1 - depth / 2)).astype(DTYPE)


def texture_audio(clips: list[np.ndarray], length: int, source: TriggerSource, seed: int):
    selection, drift, breath = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    audio, seams = stitch(clips, length, source.variation, selection, drift)
    audio *= modulation(length, source, breath)
    attack = min(samples(_CFG["fade_in_s"]), round(length * _CFG["fade_in_ratio"]))
    release = min(samples(_CFG["fade_out_s"]), round(length * _CFG["fade_out_ratio"]))
    fade_edges(audio, attack, release)
    return audio, seams
