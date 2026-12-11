import numpy as np
import pytest

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE, db_to_amplitude
from asmr_agent.score.schema import Event
from asmr_agent.tools.ambience import resolve_ambience


def ambience_event(mode, procedural_type=None):
    return Event(id="amb", start_s=5, end_s=12, source={
        "mode": mode, "procedural_type": procedural_type, "query": "room noise",
    })


def test_retrieve_only_loops_and_use_equal_power_crossfade(asset_library):
    event = ambience_event("retrieve")
    audio, resolved = resolve_ambience(event, seed=42, library=asset_library)
    clip = asset_library.load("room_loop")
    overlap = load_config()["ambience"]["loop_crossfade_s"] * SAMPLE_RATE
    theta = np.linspace(0, np.pi / 2, overlap, dtype=np.float32)
    np.testing.assert_array_equal(audio[:len(clip) - overlap], clip[:-overlap])
    np.testing.assert_array_equal(audio[len(clip) - overlap:len(clip)],
                                  clip[-overlap:] * np.cos(theta) + clip[:overlap] * np.sin(theta))
    assert resolved.asset_refs == ["room_loop"]
    assert resolved.onsets_s is None
    assert len(audio) == 7 * SAMPLE_RATE
    with pytest.raises(LookupError, match="No ambience loop"):
        resolve_ambience(event, seed=42, library=asset_library, excluded_assets={"room_loop"})


@pytest.mark.parametrize("kind", ["pink", "brown", "rain"])
def test_procedural_ambience_is_seeded_and_normalized(kind):
    event = ambience_event("procedural", kind)
    audio, resolved = resolve_ambience(event, seed=42)
    repeated, metadata = resolve_ambience(event, seed=42)
    different, _ = resolve_ambience(event, seed=7)
    np.testing.assert_array_equal(audio, repeated)
    assert not np.array_equal(audio, different)
    active = np.abs(audio) > np.abs(audio).max() * db_to_amplitude(-40)
    assert np.sqrt(np.mean(audio[active] ** 2)) == pytest.approx(0.1, abs=1e-6)
    assert metadata == resolved and not resolved.asset_refs and resolved.onsets_s is None
    assert audio.dtype == np.float32 and audio.shape == (7 * SAMPLE_RATE,)
