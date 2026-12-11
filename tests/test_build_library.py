from io import BytesIO
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from asmr_agent.render.audio import SAMPLE_RATE
from asmr_agent.score.schema import TriggerCategory
from asmr_agent.tools.trigger.retrieve import AssetLibrary, EMBEDDINGS_FILE, INDEX_FIELDS, INDEX_FILE
from scripts import build_library as builder


@pytest.mark.parametrize(("url", "expected"), [
    ("https://creativecommons.org/publicdomain/zero/1.0/", "CC0"),
    ("http://creativecommons.org/licenses/by/3.0/", "CC-BY"),
    ("https://creativecommons.org/licenses/by-nc/4.0/", None),
    ("https://creativecommons.org/licenses/sampling+/1.0/", None),
    ("https://creativecommons.org/licenses/by-sa/4.0/", None),
])
def test_license_allowlist(url, expected):
    assert builder.license_family(url) == expected


def test_metadata_filter_rejects_search_term_collisions():
    rules = builder.LIBRARY["source_metadata"]
    assert builder._source_matches({"name": "ASMR cleaning ear", "tags": ["cotton-swab"]}, rules["ear_cleaning"])
    assert not builder._source_matches({"name": "Spray near a pencil tip", "tags": ["WD-40"]}, rules["ear_cleaning"])
    assert builder._source_matches({"name": "Fingernail scratch", "tags": ["plastic"]}, rules["scratching"])
    assert not builder._source_matches({"name": "DJ scratch", "tags": ["turntable"]}, rules["scratching"])


def test_build_with_hq_previews_cc0_first_and_resume(tmp_path, t3_audio_path, monkeypatch):
    monkeypatch.setattr(builder, "TriggerCategory", (TriggerCategory.TAPPING,))
    monkeypatch.setattr(builder, "LIBRARY", {**builder.LIBRARY, "queries": {"tapping": ["tapping", "tap", "soft tap"]},
                                             "target_clips_per_category": 2, "clips_per_category_range": [1, 3]})
    monkeypatch.setattr(builder.Freesound, "_pace", lambda self: None)
    sources = {}
    for sound_id, name in [(1, "tap_a"), (2, "room_loop")]:
        audio, rate = sf.read(t3_audio_path / f"{name}.wav", dtype="float32")
        buffer = BytesIO()
        sf.write(buffer, audio, rate, format="OGG")
        sources[sound_id] = buffer.getvalue()

    def sound(sound_id, license_path, tags):
        return {
            "id": sound_id, "name": f"Sound {sound_id}", "username": f"Author {sound_id}",
            "license": f"https://creativecommons.org/{license_path}/", "tags": tags, "duration": 4.25,
            "url": f"https://freesound.org/sounds/{sound_id}/",
            "previews": {
                "preview-hq-ogg": f"https://cdn.freesound.org/{sound_id}-hq.ogg",
                "preview-lq-mp3": f"https://cdn.freesound.org/{sound_id}-lq.mp3",
            },
        }

    bad = sound(3, "licenses/by-nc/4.0", ["tap"])
    cc0 = sound(1, "publicdomain/zero/1.0", ["tap"])
    cc_by = sound(2, "licenses/by/4.0", ["ambience"])
    downloads = []

    def mock(request):
        if request.url.host == "freesound.org":
            assert request.headers["Authorization"] == "Token fixture-token"
            free = 'license:"Creative Commons 0"' in request.url.params["filter"]
            results = [bad, cc0] if free else [cc_by]
            return httpx.Response(200, json={"results": results, "next": None})
        assert request.url.host == "cdn.freesound.org" and "Authorization" not in request.headers
        assert request.url.path.endswith("-hq.ogg")
        sound_id = int(request.url.path.removeprefix("/").split("-")[0])
        downloads.append(sound_id)
        return httpx.Response(200, content=sources[sound_id])

    encoded = []

    def encode(batch):
        encoded.extend(len(clip) for clip in batch)
        return np.array([[1, len(clip) / SAMPLE_RATE] for clip in batch], dtype=np.float32)

    root = tmp_path / "library"
    encoder = SimpleNamespace(model_id="fixture", audio=encode)
    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        for _ in range(2):
            builder.build_library(root, builder.Freesound(client, "fixture-token", root / ".build"), encoder)
    assert downloads == [1, 2]
    assert len(encoded) == 2
    index = pd.read_parquet(root / INDEX_FILE)
    assert tuple(index.columns) == INDEX_FIELDS
    assert list(index["kind"]) == ["oneshot", "loop"]
    assert list(index["freesound_id"]) == [1, 2]
    vectors = np.load(root / EMBEDDINGS_FILE)
    np.testing.assert_allclose(vectors[:, 1], index["duration_s"])
    licenses = pd.read_csv(root / "LICENSES.csv")
    assert list(licenses["author"]) == ["Author 1", "Author 2"]
    assert list(licenses["source_url"]) == list(index["source_url"])
    for row in index.itertuples():
        clip, rate = sf.read(root / row.file_path)
        assert rate == SAMPLE_RATE and clip.ndim == 1
        assert sf.info(root / row.file_path).subtype == "PCM_24"
        assert np.sqrt(np.mean(clip[np.abs(clip) > np.abs(clip).max() * 0.01] ** 2)) == pytest.approx(0.1, abs=1e-6)

    np.save(root / EMBEDDINGS_FILE, vectors[::-1], allow_pickle=False)
    with pytest.raises(ValueError, match="do not match the library index"):
        AssetLibrary(root, encode_text=lambda query: np.ones(2)).rank("tap", seed=0)


def test_freesound_pacing_persists_and_honors_retry_after(tmp_path, monkeypatch):
    now = 100.0

    def sleep(delay):
        nonlocal now
        now += delay

    monkeypatch.setattr(builder, "time", SimpleNamespace(time=lambda: now, sleep=sleep))
    requests = []

    def mock(request):
        requests.append(now)
        if len(requests) == 2:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        builder.Freesound(client, "fixture-token", tmp_path)._get(builder.FREESOUND["search_url"])
        builder.Freesound(client, "fixture-token", tmp_path)._get(builder.FREESOUND["search_url"])
    spacing = builder.FREESOUND["burst_window_s"] / builder.FREESOUND["burst_requests"]
    assert requests == [100, 100 + spacing, 100 + spacing + 3]
