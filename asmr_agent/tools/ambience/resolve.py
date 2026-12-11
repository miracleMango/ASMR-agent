"""Resolve an ambience event to mono. Render ambience without HRTF or azimuth."""

from collections.abc import Collection

import numpy as np
from scipy import fft, signal

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE, normalize_asset
from asmr_agent.score.schema import AmbienceMode, AmbienceSource, Event, ProceduralType, Resolved
from asmr_agent.tools.event_audio import event_samples, fit_sample_range
from asmr_agent.tools.trigger.retrieve import AssetLibrary

_AMBIENCE = load_config()["ambience"]
_RAIN = _AMBIENCE["rain"]


def _color_noise(samples: int, exponent: float, rng: np.random.Generator) -> np.ndarray:
    spectrum = fft.rfft(rng.standard_normal(samples, dtype=DTYPE.name))
    frequencies = fft.rfftfreq(samples)
    spectrum[0] = 0  # Remove the DC component before shaping 1/f^exponent power.
    spectrum[1:] /= frequencies[1:] ** (exponent / 2)
    return fft.irfft(spectrum, n=samples)


def _rain(samples: int, rng: np.random.Generator) -> np.ndarray:
    # A pink bed with Poisson-distributed, exponentially decaying noise ticks.
    bed = _color_noise(samples, 1, rng)
    bed_rms = np.sqrt(np.mean(bed ** 2, dtype=np.float64))
    count = rng.poisson(_RAIN["drop_rate_hz"] * samples / SAMPLE_RATE)
    for start in rng.integers(samples, size=count):
        duration = round(rng.uniform(*_RAIN["drop_duration_s_range"]) * SAMPLE_RATE)
        length = min(duration, samples - start)
        envelope = np.exp(-np.arange(length) / (duration * _RAIN["drop_decay_time_fraction"]))
        amplitude = bed_rms * rng.uniform(*_RAIN["drop_amplitude_over_bed_rms_range"])
        bed[start:start + length] += rng.standard_normal(length) * envelope * amplitude
    bandpass = signal.butter(_RAIN["filter_order"], _RAIN["band_hz"], "bandpass", fs=SAMPLE_RATE, output="sos")
    return signal.sosfilt(bandpass, bed)


def _loop(clip: np.ndarray, samples: int) -> np.ndarray:
    if samples <= len(clip):
        return clip[:samples].copy()
    overlap = round(_AMBIENCE["loop_crossfade_s"] * SAMPLE_RATE)
    if len(clip) < overlap * 2:
        raise ValueError("An ambience loop must span at least two crossfades")
    theta = np.linspace(0, np.pi / 2, overlap, dtype=DTYPE)
    fade_in, fade_out = np.sin(theta), np.cos(theta)
    audio = np.empty(samples, dtype=DTYPE)
    audio[:len(clip)] = clip
    end = len(clip)
    while end < samples:
        start = end - overlap
        audio[start:end] = audio[start:end] * fade_out + clip[:overlap] * fade_in
        end = min(start + len(clip), samples)
        audio[start + overlap:end] = clip[overlap:end - start]
    return audio


def resolve_ambience(
    event: Event, *, seed: int, library: AssetLibrary | None = None,
    previous_resolved: Resolved | None = None, excluded_assets: Collection[str] = (),
) -> tuple[np.ndarray, Resolved]:
    """Return 48 kHz float32 mono and Resolved. Pass the event's derived sub-seed.

    The renderer applies distance and stereo decorrelation. Procedural audio can
    be regenerated locally. Retrieve mode reuses a resolved clip when available.
    """
    source = event.source
    if not isinstance(source, AmbienceSource):
        raise TypeError("resolve_ambience requires an ambience event")
    prior = previous_resolved or event.resolved
    resolved = Resolved(asset_refs=[], start_s=event.start_s, end_s=event.end_s,
                        duration_s=event.end_s - event.start_s)
    samples = event_samples(event.start_s, event.end_s)
    if source.mode == AmbienceMode.RETRIEVE:
        library = library or AssetLibrary()
        reusable = [ref for ref in (prior.asset_refs if prior else ()) if ref not in excluded_assets]
        if reusable:
            clip_id = reusable[0]
        else:
            matches, _ = library.rank(source.query, seed=seed, kind="loop", k=1, excluded_assets=excluded_assets)
            if not matches:
                raise LookupError(f"No ambience loop available for event {event.id!r}")
            clip_id = matches[0].clip_id
        resolved.asset_refs = [clip_id]
        audio = _loop(library.load(clip_id), samples)
    else:
        rng = np.random.default_rng(seed)
        if source.procedural_type == ProceduralType.RAIN:
            audio = _rain(samples, rng)
        else:
            exponent = 1 if source.procedural_type == ProceduralType.PINK else 2
            audio = _color_noise(samples, exponent, rng)
        # Generated ambience has no external library asset; type and seed reproduce it.
        audio = normalize_asset(audio)
    fit_sample_range(audio, resolved)
    return audio, resolved
