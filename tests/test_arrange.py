import numpy as np
import pytest

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE
from asmr_agent.score.schema import Event, Rhythm
from asmr_agent.seeds import derive_seed
from asmr_agent.tools.trigger.arrange import _onsets, resolve_trigger


def trigger_event(*, rhythm="jittered", density=1.2, start=3.25, duration=8.0, variation=0.6):
    return Event(id="hit", start_s=start, end_s=start + duration, source={
        "category": "tapping", "query": "soft taps", "density_hz": density,
        "rhythm": rhythm, "variation": variation,
    })


@pytest.mark.parametrize("rhythm", list(Rhythm))
@pytest.mark.parametrize("density", [0.8, 4.0])
def test_density_and_intervals(rhythm, density):
    duration = 120
    event = trigger_event(rhythm=rhythm, density=density, duration=duration)
    settings = load_config()["trigger"]
    frequencies = []
    for root_seed in range(35):
        seed = derive_seed(root_seed, "trigger", event.id)
        onsets = _onsets(event, event.source, np.random.default_rng(seed))
        frequencies.append(len(onsets) / duration)
        assert all(event.start_s <= onset < event.end_s for onset in onsets)
        gaps = np.diff(onsets)
        if rhythm == Rhythm.REGULAR:
            np.testing.assert_allclose(gaps, 1 / density)
        elif rhythm == Rhythm.JITTERED:
            low, high = np.array(settings["jitter_interval_multiplier_range"]) / density
            assert np.all((low <= gaps) & (gaps <= high))
        elif density < 1:  # At this density adjacent clusters cannot overlap.
            low, high = settings["cluster_interval_s_range"]
            clusters = np.split(onsets, np.flatnonzero(gaps > high) + 1)
            assert all(2 <= len(cluster) <= 4 for cluster in clusters[:-1])
            assert all(np.all(np.diff(cluster) >= low) for cluster in clusters)
            np.testing.assert_allclose(np.diff([cluster[0] for cluster in clusters]), 3 / density)
    assert np.mean(frequencies) == pytest.approx(density, rel=0.04)


@pytest.mark.parametrize("rhythm", list(Rhythm))
def test_resolve_deterministic_and_replay_without_clap(asset_library, rhythm):
    event = trigger_event(rhythm=rhythm)
    seed = derive_seed(42, "tr", event.id)
    audio, resolved = resolve_trigger(event, seed=seed, library=asset_library)
    repeated, repeated_resolved = resolve_trigger(event, seed=seed, library=asset_library)
    np.testing.assert_array_equal(audio, repeated)
    assert resolved == repeated_resolved
    assert len(resolved.onsets_s) == len(resolved.asset_refs) > 1
    assert all(a != b for a, b in zip(resolved.asset_refs, resolved.asset_refs[1:]))
    assert resolved.start_s == event.start_s and resolved.end_s == event.end_s
    assert audio.shape == (round(resolved.duration_s * SAMPLE_RATE),)
    assert audio.dtype == np.float32
    baseline, baseline_resolved = resolve_trigger(trigger_event(rhythm=rhythm, variation=0), seed=seed,
                                                 library=asset_library)
    assert baseline_resolved.asset_refs == resolved.asset_refs
    assert not np.array_equal(baseline, audio)

    def unexpected_clap(query):
        pytest.fail(f"Unexpected CLAP call for {query}")

    asset_library._encode_text = unexpected_clap
    replay, replay_resolved = resolve_trigger(event.model_copy(update={"resolved": resolved, "gain_db": -8}),
                                              seed=seed, library=asset_library)
    np.testing.assert_array_equal(audio, replay)
    assert replay_resolved == resolved
    _, moved = resolve_trigger(trigger_event(rhythm=rhythm, start=12.25), seed=seed, library=asset_library,
                               previous_resolved=resolved)
    assert moved.asset_refs == resolved.asset_refs
    np.testing.assert_allclose(np.array(moved.onsets_s) - resolved.onsets_s, 9)


def test_tail_guard_skips_partial_attack(asset_library):
    event = trigger_event(rhythm="regular", duration=1.08, density=1, variation=0)
    _, resolved = resolve_trigger(event, seed=42, library=asset_library)
    assert resolved.onsets_s == [event.start_s]


def test_trim_fades_last_hit_at_event_end(asset_library):
    # §4.3 leaves the second attack outside the guard, then releases over 150 ms.
    event = trigger_event(rhythm="regular", duration=1.18, density=1, variation=0)
    audio, resolved = resolve_trigger(event, seed=42, library=asset_library)
    offset = SAMPLE_RATE
    expected = asset_library.load(resolved.asset_refs[-1])[:len(audio) - offset].copy()
    fade = round(load_config()["trigger"]["trim_fade_out_s"] * SAMPLE_RATE)
    expected[-fade:] *= (np.cos(np.linspace(0, np.pi / 2, fade)) ** 2).astype(np.float32)
    expected[-1] = 0
    np.testing.assert_array_equal(audio[offset:], expected)
    assert audio[-1] == 0


def test_sparse_retrieval_falls_back_and_respects_exclusions(asset_library):
    matches, warnings = asset_library.rank("tap", category="other", seed=42, excluded_assets={"tap_b"})
    assert warnings and [match.clip_id for match in matches] == ["tap_a", "room_loop", "tap_c"]
    assert "tap_b" not in [match.clip_id for match in matches]
    assert matches[1].similarity == pytest.approx(1 / np.sqrt(2))
    _, resolved = resolve_trigger(trigger_event(), seed=42, library=asset_library, excluded_assets={"tap_a"})
    assert "tap_a" not in resolved.asset_refs and resolved.warnings
