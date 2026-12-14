import numpy as np
import pytest
from scipy.signal import find_peaks

from asmr_agent.analysis.qa import _click_count
from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE as SR
from asmr_agent.score.schema import Event, Rhythm, Track
from asmr_agent.tools.trigger import texture
from asmr_agent.tools.trigger.arrange import resolve_trigger


CFG = load_config()["trigger"]["texture"]


def _event(rhythm="jittered", density=2, duration=20):
    return Event(id="brush", start_s=0, end_s=duration, source=dict(
        category="brushing", query="soft brush", rhythm=rhythm, density_hz=density, variation=0.6,
    ))


def _noise(seed, duration=6):
    return np.random.default_rng(seed).normal(0, 0.05, SR * duration).astype(np.float32)


def test_texture_replay_no_clap_or_internal_exemptions(asset_library, monkeypatch):
    pool = {"tap_a": _noise(1), "tap_b": _noise(2)}
    asset_library.index.loc[list(pool), ["category", "kind"]] = ["brushing", "phrase"]
    monkeypatch.setattr(asset_library, "load", pool.__getitem__)
    event = _event()
    joins = []
    audio, resolved = resolve_trigger(event, seed=42, library=asset_library, seams=joins)
    assert len(joins) > 1 and resolved.asset_refs == list(pool)
    assert resolved.onsets_s is None
    assert audio.dtype == np.float32 and audio.shape == (20 * SR,)
    assert np.isfinite(audio).all() and audio[0] == audio[-1] == 0
    again, schedule = resolve_trigger(event, seed=42, library=asset_library)
    assert resolved == schedule
    np.testing.assert_array_equal(audio, again)
    event.resolved = resolved
    track = Track(id="brush", type="trigger", events=[event])
    assert _click_count(np.column_stack((audio, audio)), track, SR) == 0
    monkeypatch.setattr(asset_library, "rank", lambda *a, **kw: pytest.fail("unexpected CLAP"))
    replay, schedule = resolve_trigger(event, seed=42, library=asset_library)
    np.testing.assert_array_equal(audio, replay)
    assert schedule == resolved


def test_native_window_and_phase_alignment():
    clip = _noise(42)
    audio, joins = texture.stitch([clip], 2 * SR, 0, np.random.default_rng(1), np.random.default_rng(2))
    assert joins == []
    assert audio.tobytes() in clip.tobytes()
    offset = SR + round(SR * 0.004)
    length = round(SR * CFG["crossfade_s"])
    assert texture.align_phase(clip[offset:offset + length], clip, SR, len(clip) - length) == offset


@pytest.mark.parametrize("count", [1, 2])
def test_equal_power_continuity(count):
    clips = [_noise(i) for i in range(count)]
    audio, joins = texture.stitch(clips, 25 * SR, 0, np.random.default_rng(1), np.random.default_rng(2))
    width = round(SR * 0.15)
    assert len(joins) > 1
    for join in joins:
        if count == 1:
            assert join.outgoing - join.incoming >= max(round(SR * CFG["min_jump_distance_s"]), 2 * join.length)
        a, b = join.start, join.start + join.length
        for flank in (audio[a-width:a], audio[b:b+width]):
            assert len(flank) == width
            delta = 10 * np.log10(np.mean(audio[a:b] ** 2) / np.mean(flank ** 2))
            assert abs(delta) < 1.5


def test_optimal_spectral_jump_beats_random():
    rng = np.random.default_rng(35)
    clip = _noise(5, 12)
    bands = CFG["num_log_bands"]
    features = texture.descriptors(clip)
    assert features.shape[1] == bands + 2
    normalized, = texture.standardize([features])
    hop = round(SR * CFG["hop_s"])
    overlap = round(SR * CFG["crossfade_s"])
    k = round(overlap / hop)
    best = texture.seam_candidates(normalized, normalized, overlap, True) // hop
    exits = rng.integers(np.ceil(len(features) * 0.55), len(features) * 0.9 - k, 300)
    entries = rng.integers(np.ceil(len(features) * 0.08), len(features) * 0.45, len(exits))
    random = [(a, b) for a, b in zip(exits, entries) if (a-b) * hop >= 1.5 * SR]

    def jump(pair):
        a, b = pair
        return np.linalg.norm(features[a:a+k, :bands] - features[b:b+k, :bands], axis=1).mean()

    assert max(map(jump, best)) < np.mean(list(map(jump, random)))


@pytest.mark.parametrize("rhythm", list(Rhythm))
def test_too_dense_reduces_breath_rate_and_energy(rhythm):
    def envelope(density):
        return texture.modulation(30 * SR, _event(rhythm, density).source, np.random.default_rng(41))

    original, reduced = envelope(2), envelope(2 * 0.7)
    assert reduced.min() >= 10 ** (CFG["modulation_floor_db"] / 20)
    assert reduced.max() <= 1
    assert np.mean(reduced ** 2) < np.mean(original ** 2)
    assert len(find_peaks(reduced)[0]) < len(find_peaks(original)[0])
    assert np.mean(reduced > original.mean()) < np.mean(original > original.mean())
