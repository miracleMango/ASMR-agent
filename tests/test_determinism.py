import json

import pandas as pd
import pytest

from asmr_agent.cache import Cache
from asmr_agent.pipeline import Pipeline
from asmr_agent.render import renderer
from asmr_agent.score.edit_ops import apply_edit, render_edit
from asmr_agent.score.schema import validate_score
from asmr_agent.tools.whisper.fixture import FixtureBackend


@pytest.fixture
def short_score(score_data, voices):
    score_data["meta"]["duration_s"] = 20
    for track, end in zip(score_data["tracks"], (20, 12, 16), strict=True):
        track["events"] = track["events"][:1]
        event = track["events"][0]
        event.update(start_s=0 if track["type"] == "ambience" else 4, end_s=end,
                     fade_in_s=0.02, fade_out_s=0.02)
        event["spatial"].pop("motion", None)
    return validate_score(score_data, voice_registry=voices)


def _no_remote(*args, **kwargs):
    pytest.fail("Replay or layout attempted remote work")


def test_replay_edit_and_layout(tmp_path, monkeypatch, short_score, voices, asset_library, sofa_path):
    def fake_encode(command, *, check):
        from pathlib import Path

        Path(command[-1]).write_bytes(b"mp3 fixture")

    monkeypatch.setattr(renderer, "run", fake_encode)
    runs = tmp_path / "runs"
    root = runs / short_score.meta.id

    def pipeline(factory=_no_remote):
        return Pipeline(runs_root=runs, cache=Cache(tmp_path / "cache"),
                        library=asset_library, backend_factory=factory, hrtf_path=sofa_path,
                        ffmpeg=tmp_path / "ffmpeg")

    pipeline(FixtureBackend).render(short_score, root / "v1", voice_registry=voices)
    first = root / "v1"
    replay = pipeline()
    score, _ = replay.read_score(first / "score.json")
    monkeypatch.setattr(asset_library, "rank", _no_remote)
    repeat = tmp_path / "repeat"
    replay.render(score, repeat, voice_registry=voices)
    assert (repeat / "mix.wav").read_bytes() == (first / "mix.wav").read_bytes()
    log = json.loads((repeat / "run_log.json").read_bytes())
    assert log["api_calls"]["total"] == 0
    assert log["cache_keys"]

    features = pd.read_parquet(first / "features.parquet")
    timeline = pd.read_parquet(first / "param_timeline.parquet")
    assert features.columns.to_list() == ["t_s", "track_id", "feature", "value"]
    assert set(features.feature) == {"rms_db", "spectral_centroid_hz", "hf_ratio", "onset_rate", "ild_db", "active"}
    assert {"__mix__", *(track.id for track in score.tracks)} == set(features.track_id)
    assert timeline.columns.to_list() == [
        "t_s", "track_id", "event_id", "azimuth_deg", "distance_m", "gain_db_total",
    ]
    event = score.tracks[1].events[0]
    track_id = score.tracks[1].id
    param_path = f"{track_id}.events[{event.id}]"
    result = apply_edit(score, "set_param", path=f"{param_path}.spatial.distance_m",
                        value=0.24, voice_registry=voices)
    second = render_edit(
        result, runs_root=runs, render_version=lambda edit, path: pipeline().render(
            edit.score, path, voice_registry=voices, edit=edit,
        ),
    )
    log = json.loads((second / "run_log.json").read_bytes())
    assert log["api_calls"]["total"] == log["timings_s"]["resolve"] == log["timings_s"]["layout"] == 0
    previous = score.tracks[1].events[0].resolved
    second_score, _ = pipeline().read_score(second / "score.json")
    assert second_score.tracks[1].events[0].resolved == previous
    assert (second / "mix.wav").read_bytes() != (first / "mix.wav").read_bytes()

    result = apply_edit(second_score, "move_event", event_path=param_path, start_s=5, voice_registry=voices)
    third = render_edit(
        result, runs_root=runs, render_version=lambda edit, path: pipeline().render(
            edit.score, path, voice_registry=voices, edit=edit,
        ),
    )
    third_score, _ = pipeline().read_score(third / "score.json")
    moved = third_score.tracks[1].events[0].resolved
    assert moved.start_s == 5
    assert moved.asset_refs == previous.asset_refs
    log = json.loads((third / "run_log.json").read_bytes())
    assert log["api_calls"]["total"] == log["timings_s"]["resolve"] == 0
    assert log["timings_s"]["layout"] > 0
