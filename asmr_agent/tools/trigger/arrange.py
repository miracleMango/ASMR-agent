"""Resolve a trigger event to one arranged mono array and its score metadata."""

from collections.abc import Collection
import math

import numpy as np
import soxr

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE, db_to_amplitude
from asmr_agent.score.schema import Event, Resolved, Rhythm, TriggerSource
from asmr_agent.tools.event_audio import event_samples, fit_sample_range
from .retrieve import AssetLibrary

_CONFIG = load_config()
_TRIGGER = _CONFIG["trigger"]
_RESAMPLING_QUALITY = _CONFIG["audio"]["resampling_quality"]
_SEMITONES_PER_OCTAVE = 12


def _onsets(event: Event, source: TriggerSource, rng: np.random.Generator) -> list[float]:
    start, end = event.start_s, event.end_s
    interval = 1 / source.density_hz
    duration = end - start
    if source.rhythm == Rhythm.REGULAR:
        times = [0.0]
        times.extend(step * interval for step in range(1, math.ceil(duration * source.density_hz)))
    elif source.rhythm == Rhythm.JITTERED:
        times = []
        offset = 0.0
        while offset < duration:
            times.append(offset)
            offset += interval * rng.uniform(*_TRIGGER["jitter_interval_multiplier_range"])
    else:
        times = []
        cluster_period = interval * _TRIGGER["cluster_density_divisor"]
        min_count, max_count = _TRIGGER["cluster_onsets_range"]
        cluster_count = max(1, math.ceil(duration * source.density_hz / _TRIGGER["cluster_density_divisor"]))
        for cluster in range(cluster_count):
            offset = cluster * cluster_period if cluster else 0.0
            count = rng.integers(min_count, max_count, endpoint=True)
            times.append(offset)
            for gap in rng.uniform(*_TRIGGER["cluster_interval_s_range"], size=count - 1):
                offset += gap
                times.append(offset)
        # At high densities clusters can overlap. Keep a single chronological schedule.
        times.sort()
    end_sample = round(end * SAMPLE_RATE)
    return [start + offset for offset in times if round((start + offset) * SAMPLE_RATE) < end_sample]


def _arrange(
    event: Event, source: TriggerSource, library: AssetLibrary,
    timing_rng: np.random.Generator, selection_rng: np.random.Generator, seed: int,
    previous: Resolved | None, excluded_assets: Collection[str],
) -> Resolved:
    onsets = _onsets(event, source, timing_rng)
    prior_refs = [ref for ref in (previous.asset_refs if previous else ()) if ref not in excluded_assets]
    refs = prior_refs[:len(onsets)]
    candidates = list(dict.fromkeys(prior_refs))
    warnings = list(previous.warnings) if previous else []
    if len(refs) < len(onsets) and len(candidates) < min(len(onsets), 2):
        matches, retrieval_warnings = library.rank(source.query, seed=seed, category=source.category,
                                                   excluded_assets=excluded_assets)
        warnings.extend(warning for warning in retrieval_warnings if warning not in warnings)
        candidates = list(dict.fromkeys([*candidates, *(match.clip_id for match in matches)]))
    if len(refs) < len(onsets) and len(candidates) < min(len(onsets), 2):
        raise ValueError(f"Insufficient distinct clips to arrange trigger event {event.id!r}")
    for _ in range(len(refs), len(onsets)):
        previous_ref = refs[-1] if refs else None
        choices = [ref for ref in candidates if ref != previous_ref]
        refs.append(choices[selection_rng.integers(len(choices))])
    return Resolved(asset_refs=refs, start_s=event.start_s, end_s=event.end_s,
                    duration_s=event.end_s - event.start_s, onsets_s=onsets, warnings=warnings)


def resolve_trigger(
    event: Event, *, seed: int, library: AssetLibrary, previous_resolved: Resolved | None = None,
    excluded_assets: Collection[str] = (),
) -> tuple[np.ndarray, Resolved]:
    """Return 48 kHz float32 mono and Resolved. Pass the event's derived sub-seed.

    An existing event.resolved replays its clip IDs and onsets with no CLAP call.
    Pass previous_resolved for layout-only edits to reuse the prior clips.
    Pass excluded_assets for asset replacements with a fresh retrieval.
    """
    source = event.source
    if not isinstance(source, TriggerSource):
        raise TypeError("resolve_trigger requires a trigger event")
    timing_rng, selection_rng, variation_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    if event.resolved is not None and previous_resolved is None and not excluded_assets:
        resolved = event.resolved.model_copy(deep=True)
    else:
        resolved = _arrange(event, source, library, timing_rng, selection_rng, seed,
                            None if excluded_assets else previous_resolved, excluded_assets)
    if resolved.onsets_s is None or len(resolved.onsets_s) != len(resolved.asset_refs):
        raise ValueError("A resolved trigger requires one asset reference per onset")
    if any(a > b for a, b in zip(resolved.onsets_s, resolved.onsets_s[1:])):
        raise ValueError("Resolved trigger onsets must be chronological")
    if any(a == b for a, b in zip(resolved.asset_refs, resolved.asset_refs[1:])):
        raise ValueError("Adjacent resolved triggers must use distinct clips")

    audio = np.zeros(event_samples(resolved.start_s, resolved.end_s), dtype=DTYPE)
    start_sample = round(resolved.start_s * SAMPLE_RATE)
    semitones = _TRIGGER["pitch_variation_semitones"] * source.variation
    gain_db = _TRIGGER["gain_variation_db"] * source.variation
    clips = {}
    for onset, ref in zip(resolved.onsets_s, resolved.asset_refs, strict=True):
        if ref not in clips:
            clips[ref] = library.load(ref)
        clip = clips[ref]
        pitch = variation_rng.uniform(-semitones, semitones)
        gain = db_to_amplitude(variation_rng.uniform(-gain_db, gain_db))
        if pitch:
            input_rate = SAMPLE_RATE * 2 ** (pitch / _SEMITONES_PER_OCTAVE)
            clip = soxr.resample(clip, input_rate, SAMPLE_RATE, quality=_RESAMPLING_QUALITY)
        offset = round(onset * SAMPLE_RATE) - start_sample
        remaining = len(audio) - offset
        hit = clip[:remaining] * gain
        if len(clip) > remaining and hit.size:
            fade = min(len(hit), round(_TRIGGER["trim_fade_out_s"] * SAMPLE_RATE))
            hit[-fade:] *= np.linspace(0, 1, fade, dtype=DTYPE)[::-1]
        audio[offset:offset + len(hit)] += hit
    fit_sample_range(audio, resolved)
    return audio, resolved
