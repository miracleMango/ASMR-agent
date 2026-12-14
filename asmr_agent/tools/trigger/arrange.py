"""Resolve a trigger event to one arranged mono array and its score metadata."""

from collections.abc import Collection
import math

import numpy as np
import soxr
from scipy import signal

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE, db_to_amplitude, fade_edges
from asmr_agent.score.schema import Event, Resolved, Rhythm, TriggerSource
from asmr_agent.tools.event_audio import event_samples, fit_sample_range
from .retrieve import AssetLibrary, Match, SIBLING_FALLBACK
from .texture import Seam, texture_audio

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


def rank_trigger(source: TriggerSource, library: AssetLibrary, seed: int,
                 excluded_assets: Collection[str]) -> tuple[list[Match], list[str]]:
    """Use identical typed ranking keys at resolution and layout."""
    kinds = ["oneshot", None]
    if source.category in _TRIGGER["texture_categories"]:
        kinds = ["phrase", "loop", *kinds]
    fallback = None
    for kind in kinds:
        matches, warnings = library.rank(source.query, seed=seed, category=source.category,
                                         kind=kind, excluded_assets=excluded_assets)
        if not matches:
            continue
        if kind is not None and matches[0].kind != kind:
            continue
        if SIBLING_FALLBACK in warnings:
            if fallback is None:
                fallback = (matches, warnings)
            continue
        return matches, warnings
    if fallback:
        return fallback
    raise LookupError(f"No eligible trigger recording for {source.category}")


def _cohort(library: AssetLibrary, match: Match, source: TriggerSource, excluded: Collection[str]) -> list[str]:
    if match.freesound_id is None and not hasattr(library, "source_siblings"):
        return [match.clip_id]
    siblings = library.source_siblings(match.clip_id, kind=match.kind, category=source.category,
                                       excluded_assets=excluded)
    if not siblings:  # The category was empty and retrieval fell back to the full library.
        siblings = library.source_siblings(match.clip_id, kind=match.kind, excluded_assets=excluded)
    return siblings or [match.clip_id]


def _arrange(
    event: Event, source: TriggerSource, timing_rng: np.random.Generator, selection_rng: np.random.Generator,
    previous: Resolved | None, candidates: list[str], warnings: list[str],
) -> Resolved:
    onsets = _onsets(event, source, timing_rng)
    if (previous and previous.onsets_s and event.start_s != previous.start_s
            and math.isclose(previous.duration_s, event.end_s - event.start_s)):
        # A move must preserve the original tail guard as well as every clip ID.
        onsets = [event.start_s + (t - previous.start_s) for t in previous.onsets_s]
    if event.end_s - event.start_s > _TRIGGER["guard_min_duration_s"] and previous is None:
        latest = event.end_s - _TRIGGER["min_tail_guard_s"]
        onsets = [t for t in onsets if t <= latest] or onsets[:1]
    refs = previous.asset_refs[:len(onsets)] if previous else []
    while len(refs) < len(onsets):
        choices = candidates
        if refs and len(candidates) >= _TRIGGER["same_source_min_siblings"]:
            choices = [ref for ref in candidates if ref != refs[-1]]
        refs.append(choices[selection_rng.integers(len(choices))])
    return Resolved(asset_refs=refs, start_s=event.start_s, end_s=event.end_s,
                    duration_s=event.end_s - event.start_s, onsets_s=onsets, warnings=warnings)


def _impulses(resolved: Resolved, source: TriggerSource, library: AssetLibrary,
              rng: np.random.Generator, single: bool) -> np.ndarray:
    onsets = resolved.onsets_s
    if onsets is None or len(onsets) != len(resolved.asset_refs):
        raise ValueError("A resolved impulse requires one asset reference per onset")
    if any(a > b for a, b in zip(onsets, onsets[1:])):
        raise ValueError("Resolved trigger onsets must be chronological")
    if not single and any(a == b for a, b in zip(resolved.asset_refs, resolved.asset_refs[1:])):
        raise ValueError("Adjacent resolved triggers must use distinct clips when variants exist")
    audio = np.zeros(event_samples(resolved.start_s, resolved.end_s), dtype=DTYPE)
    start_sample = round(resolved.start_s * SAMPLE_RATE)
    variation = source.variation * (_TRIGGER["single_variant_factor"] if single else 1)
    semitones = _TRIGGER["pitch_variation_semitones"] * variation
    period = rng.uniform(*_TRIGGER["velocity_period_s_range"])
    phase = rng.uniform(0, 2 * np.pi)
    phrase, jitter = _TRIGGER["velocity_phrase_db"], _TRIGGER["velocity_jitter_db"]
    clips = {}
    for onset, ref in zip(onsets, resolved.asset_refs, strict=True):
        if ref not in clips:
            clips[ref] = library.load(ref)
        clip = clips[ref]
        pitch = rng.uniform(-semitones, semitones)
        velocity = phrase * np.sin(phase + 2 * np.pi * (onset - resolved.start_s) / period)
        gain_db = (velocity + rng.uniform(-jitter, jitter)) * variation
        if pitch:
            input_rate = SAMPLE_RATE * 2 ** (pitch / _SEMITONES_PER_OCTAVE)
            clip = soxr.resample(clip, input_rate, SAMPLE_RATE, quality=_RESAMPLING_QUALITY)
        if gain_db < 0:
            cutoff = np.interp(gain_db, [-(phrase + jitter), 0], _TRIGGER["velocity_tone_lpf_hz_range"])
            b, a = signal.butter(1, cutoff, fs=SAMPLE_RATE)
            clip = signal.lfilter(b, a, clip)
        offset = round(onset * SAMPLE_RATE) - start_sample
        remaining = len(audio) - offset
        hit = (clip[:remaining] * db_to_amplitude(gain_db)).astype(DTYPE)
        if len(clip) > remaining and hit.size:
            fade_edges(hit, 0, min(len(hit), round(_TRIGGER["trim_fade_out_s"] * SAMPLE_RATE)))
        audio[offset:offset + len(hit)] += hit
    return audio


def resolve_trigger(
    event: Event, *, seed: int, library: AssetLibrary, previous_resolved: Resolved | None = None,
    excluded_assets: Collection[str] = (), seams: list[Seam] | None = None,
) -> tuple[np.ndarray, Resolved]:
    """Return 48 kHz float32 mono and Resolved. Pass the event's derived sub-seed.

    An existing event.resolved replays its clip IDs and onsets with no CLAP call.
    Pass previous_resolved for layout-only edits to reuse the prior clips.
    Pass excluded_assets for asset replacements with a fresh retrieval.
    """
    source = event.source
    if not isinstance(source, TriggerSource):
        raise TypeError("resolve_trigger requires a trigger event")
    prior = None if excluded_assets else previous_resolved or event.resolved
    if prior:
        candidates = list(dict.fromkeys(prior.asset_refs))
        warnings = list(prior.warnings)
        texture = prior.onsets_s is None
    else:
        matches, warnings = rank_trigger(source, library, seed, excluded_assets)
        candidates = _cohort(library, matches[0], source, excluded_assets)
        texture = source.category in _TRIGGER["texture_categories"] and matches[0].kind in ("phrase", "loop")
    if not candidates:
        raise ValueError(f"No assets for trigger event {event.id!r}")
    if texture:
        length = event_samples(event.start_s, event.end_s)
        clips = [library.load(ref) for ref in candidates]
        audio, joins = texture_audio(clips, length, source, seed)
        if seams is not None:
            seams.extend(joins)
        resolved = Resolved(asset_refs=candidates[:len(joins) + 1], onsets_s=None,
                            start_s=event.start_s, end_s=event.end_s, duration_s=event.end_s - event.start_s,
                            warnings=warnings)
    else:
        timing, selection, drift = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
        if len(candidates) == 1 and prior and SIBLING_FALLBACK not in warnings and hasattr(library, "source_siblings"):
            # A short original event may have played only one of many siblings.
            siblings = library.source_siblings(candidates[0], kind="oneshot", category=source.category)
            candidates = siblings or library.source_siblings(candidates[0], kind="oneshot") or candidates
        if prior is event.resolved and prior is not None and previous_resolved is None:
            resolved = prior.model_copy(deep=True)
        else:
            resolved = _arrange(event, source, timing, selection, prior, candidates, warnings)
        single = len(candidates) == 1
        if SIBLING_FALLBACK in warnings and len(set(resolved.asset_refs)) == 1:
            single = True
        audio = _impulses(resolved, source, library, drift, single)
    fit_sample_range(audio, resolved)
    return audio, resolved
