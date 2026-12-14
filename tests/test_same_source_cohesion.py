import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from asmr_agent.assets import CachedLibrary, prepared_audio
from asmr_agent.cache import Cache
from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE as SR
from asmr_agent.score.schema import Event
from asmr_agent.tools.trigger.arrange import resolve_trigger
from asmr_agent.tools.trigger.retrieve import INDEX_FIELDS, INDEX_FILE, LICENSES_FILE, SIBLING_FALLBACK
from scripts import build_library as builder


def _event(category="tapping", duration=8):
    return Event(id="hit", start_s=0, end_s=duration, source=dict(
        category=category, query="gentle tap", density_hz=2, rhythm="regular", variation=0.5,
    ))


def test_lock_and_switch_entire_source(asset_library, tmp_path, monkeypatch):
    asset_library.index.loc[["tap_a", "tap_b", "tap_c"], "freesound_id"] = [1, 1, 2]
    library = CachedLibrary(asset_library, Cache(tmp_path / "cache"))
    library.allow_retrieval = True
    event = _event()
    _, first = resolve_trigger(event, seed=8, library=library)
    assert set(first.asset_refs) == {"tap_a", "tap_b"}
    assert library.index.loc[first.asset_refs].freesound_id.nunique() == 1
    assert all(a != b for a, b in zip(first.asset_refs, first.asset_refs[1:]))
    for excluded in (["tap_a"], sorted(set(first.asset_refs))):
        _, replaced = resolve_trigger(event, seed=8, library=library, excluded_assets=excluded)
        assert set(replaced.asset_refs) == {"tap_c"}
    library.allow_retrieval = False
    monkeypatch.setattr(asset_library, "rank", lambda *a, **kw: pytest.fail("unexpected ranking"))
    assert library.source_siblings("tap_b") == ["tap_b", "tap_a"]
    assert library.source_siblings("tap_b", excluded_assets=["tap_b"]) == ["tap_a"]
    matches, _ = library.rank(event.source.query, category="tapping", kind="oneshot", seed=8)
    assert matches[0].freesound_id == 1 and matches[0].kind == "oneshot"


def test_density_relayout_reuses_refs_but_changes_timing(asset_library, monkeypatch):
    event = _event()
    _, initial = resolve_trigger(event, seed=9, library=asset_library)
    monkeypatch.setattr(asset_library, "rank", lambda *a, **kw: pytest.fail("unexpected CLAP"))
    event.source.density_hz *= 0.7
    _, reduced = resolve_trigger(event, seed=9, library=asset_library, previous_resolved=initial)
    assert len(reduced.onsets_s) < len(initial.onsets_s)
    assert reduced.asset_refs == initial.asset_refs[:len(reduced.asset_refs)]
    np.testing.assert_allclose(np.diff(reduced.onsets_s), 1 / event.source.density_hz)


def test_single_variant_boost_and_replay(asset_library, monkeypatch):
    event = _event()
    excluded = ["tap_a", "tap_b"]
    audio, resolved = resolve_trigger(event, seed=9, library=asset_library, excluded_assets=excluded)
    assert resolved.warnings.count(SIBLING_FALLBACK) == 1
    assert set(resolved.asset_refs) == {"tap_c"}
    assert not np.array_equal(audio[:SR//2], audio[SR//2:SR])
    event.resolved = resolved
    replay, _ = resolve_trigger(event, seed=9, library=asset_library)
    np.testing.assert_array_equal(audio, replay)
    factor = load_config()["trigger"]["single_variant_factor"]
    assert factor == 1.25
    event.source.variation *= factor
    import asmr_agent.tools.trigger.arrange as arrange
    monkeypatch.setitem(arrange._TRIGGER, "single_variant_factor", 1)
    baseline, _ = resolve_trigger(event, seed=9, library=asset_library)
    np.testing.assert_array_equal(baseline, audio)


def test_texture_loop_fallback_and_cache_keys(asset_library, tmp_path):
    asset_library.index.loc["room_loop", "category"] = "brushing"
    library = CachedLibrary(asset_library, Cache(tmp_path / "cache"))
    library.allow_retrieval = True
    event = _event("brushing", duration=2)
    audio, event.resolved = resolve_trigger(event, seed=32, library=library)
    assert event.resolved.onsets_s is None and event.resolved.asset_refs == ["room_loop"]
    entry = prepared_audio(library, event, 32, lambda: audio)
    for field, value in [("density_hz", 1.4), ("rhythm", "clustered"), ("category", "hair")]:
        edited = event.model_copy(deep=True)
        setattr(edited.source, field, value)
        assert prepared_audio(library, edited, 32, lambda: audio).key != entry.key
    _, discrete = resolve_trigger(_event("hair"), seed=32, library=library)
    assert discrete.onsets_s is not None


def test_offline_cli_and_local_import(tmp_path, monkeypatch, caplog):
    root = tmp_path / "library"
    previews = root / ".build" / "previews"
    previews.mkdir(parents=True)
    mono = np.random.default_rng(5).normal(0, 0.04, 9 * SR).astype(np.float32)
    sf.write(previews / "14.ogg", mono, SR)
    orphan = previews / "15.mp3"
    orphan.write_bytes(b"no metadata")
    row = dict(clip_id="original", category="brushing", tags=["brush"], kind="oneshot", duration_s=1,
               freesound_id=14, source_url="https://example.invalid/14", file_path="original.wav",
               license="https://creativecommons.org/publicdomain/zero/1.0/", author="fixture")
    pd.DataFrame([row], columns=INDEX_FIELDS).to_parquet(root / INDEX_FILE, index=False)
    credit = {k: row[k] for k in ["clip_id", "freesound_id", "source_url", "license", "author"]}
    pd.DataFrame([dict(credit, changes="none", title="Brush")]).to_csv(root / LICENSES_FILE, index=False)
    encoded = []

    def encode(batch):
        encoded.extend(map(len, batch))
        return np.ones((len(batch), 2), dtype=np.float32)

    def encoder(*, offline):
        assert offline
        return SimpleNamespace(model_id="stub", audio=encode)

    def forbidden(*args, **kwargs):
        pytest.fail("offline CLI attempted credentials or HTTP")

    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    monkeypatch.setattr(builder, "ClapEncoder", encoder)
    monkeypatch.setattr(builder, "load_dotenv", forbidden)
    monkeypatch.setattr(builder.httpx, "Client", forbidden)
    caplog.set_level("INFO", logger=builder.LOGGER.name)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["build_library.py", "--library-dir", str(root), *args])
        assert builder.main() == 0
        result = pd.read_parquet(root / INDEX_FILE)
        assert tuple(result.columns) == INDEX_FIELDS
        assert result.clip_id.is_unique
        return result

    first = run("--rebuild-from-cache")
    assert "Unindexed previews retained: 1" in caplog.text
    assert orphan.read_bytes() == b"no metadata"
    assert set(first.kind) == {"oneshot", "phrase"}
    assert len(first[first.kind == "phrase"]) == 2
    assert len(first[first.kind == "oneshot"]) <= 6
    for clip in first.itertuples():
        audio, sr = sf.read(root / clip.file_path)
        assert sr == SR and audio[0] == audio[-1] == 0
        assert np.sqrt(np.mean(audio[-int(0.005*sr):] ** 2)) < 0.01
        if clip.kind == "phrase":
            assert 4 <= clip.duration_s <= 15
            assert clip.clip_id.startswith("brushing_14_phrase_")
    folder = tmp_path / "local" / "hair"
    folder.mkdir(parents=True)
    sf.write(folder / "Soft-brush_2.flac", mono, SR)
    sf.write(folder / "own.wav", mono, SR)
    (folder / "tags.yaml").write_text("own.wav: [comb, rustle]", encoding="utf8")
    merged = run("--local-dir", str(folder.parent))
    local = merged[merged.freesound_id < 0]
    assert set(first.clip_id) < set(merged.clip_id)
    assert set(local.author) == {"self"} and local.freesound_id.nunique() == 2
    assert set(local.license) == {row["license"]}
    assert set(map(tuple, local.tags)) == {("soft", "brush"), ("comb", "rustle")}
    assert set(local.kind) == {"oneshot", "phrase"}
    encoded.clear()
    pd.testing.assert_frame_equal(merged, run("--local-dir", str(folder.parent)))
    pd.testing.assert_frame_equal(merged, run("--rebuild-from-cache"))
    assert encoded == []
