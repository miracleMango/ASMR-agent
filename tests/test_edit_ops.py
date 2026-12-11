from datetime import datetime
import json

from pydantic import ValidationError
import pytest

from asmr_agent.score import validate_score
from asmr_agent.score.edit_ops import EditPath, apply_edit, parse_edit_path, render_edit


@pytest.fixture
def resolved_score(score_data, voices):
    for track in score_data["tracks"]:
        for event in track["events"]:
            event["resolved"] = {
                "asset_refs": [f"asset_{event['id']}"],
                "start_s": event["start_s"],
                "end_s": event["end_s"],
                "duration_s": event["end_s"] - event["start_s"],
            }
    return validate_score(score_data, voice_registry=voices)


@pytest.fixture
def new_event():
    return {"id": "t2", "start_s": 42, "end_s": 46, "source": {
        "category": "tapping", "query": "wooden taps", "density_hz": 1,
    }}


@pytest.fixture
def new_track(new_event):
    return {"id": "tr_extra", "type": "trigger", "events": [new_event]}


@pytest.mark.parametrize(("path", "expected"), [
    ("wh_main.params.eq.lowpass_hz", EditPath("wh_main", None, ("params", "eq", "lowpass_hz"))),
    ("tr_page.events[t1].spatial.distance_m", EditPath("tr_page", "t1", ("spatial", "distance_m"))),
    ("mix.ducking[0].depth_db", EditPath(None, None, ("ducking", 0, "depth_db"))),
    ("wh_main.events[w1]", EditPath("wh_main", "w1", ())),
])
def test_path_parser(path, expected):
    assert parse_edit_path(path) == expected


@pytest.mark.parametrize("path", ["tr_page.events[t1]junk", "mix.ducking[-1].depth_db",
                                  "wh_main.params..gain_db", "tr_page.events[t1].resolved"])
def test_malformed_path(path):
    with pytest.raises(ValueError):
        parse_edit_path(path)


@pytest.mark.parametrize(("path", "value", "flags"), [
    ("wh_main.params.eq.lowpass_hz", 5000, (False, False)),
    ("wh_main.params.reverb_send", 0.5, (False, False)),
    ("tr_page.events[t1].spatial.distance_m", 1.0, (False, False)),
    ("tr_page.events[t1].fade_out_s", 0.3, (False, False)),
    ("tr_page.events[t1].source.variation", 0.2, (False, False)),
    ("mix.ducking[0].depth_db", 5, (False, False)),
    ("mix.limiter_db", -2, (False, False)),
    ("wh_main.events[w1].start_s", 5, (False, True)),
    ("wh_main.events[w1].end_s", 17, (False, True)),
    ("tr_page.events[t1].source.density_hz", 0.6, (False, True)),
    ("tr_page.events[t1].source.rhythm", "regular", (False, True)),
    ("tr_page.events[t1].source.category", "fabric", (True, True)),
    ("tr_page.events[t1].source.query", "slow page turn", (True, True)),
    ("wh_main.events[w1].source.speed", 1, (True, True)),
    ("wh_main.events[w1].source.text", "轻一点。", (True, True)),
    ("wh_main.events[w1].source.voice_id", "another_fixture", (True, True)),
    ("amb_rain.events[a1].source", {"query": "rain", "mode": "procedural",
                                   "procedural_type": "rain"}, (True, True)),
])
def test_set_param_flags(resolved_score, voices, path, value, flags):
    before = resolved_score.model_dump()
    voices["another_fixture"] = {}
    result = apply_edit(resolved_score, "set_param", voice_registry=voices, path=path, value=value)
    assert resolved_score.model_dump() == before
    assert result.score.meta.version == resolved_score.meta.version + 1
    assert (result.needs_resolve, result.needs_layout) == flags
    target = parse_edit_path(path)
    if target.event_id:
        ref = (target.track_id, target.event_id)
        track = next(track for track in result.score.tracks if track.id == target.track_id)
        event = next(event for event in track.events if event.id == target.event_id)
        if flags[1]:
            assert event.resolved is None
            assert result.previous_resolved[ref].asset_refs == [f"asset_{target.event_id}"]
            assert (ref in result.resolve_events) == flags[0]
        else:
            assert event.resolved is not None
    else:
        assert not result.layout_events


def test_ambience_procedural_type_change(resolved_score, voices):
    prepared = apply_edit(resolved_score, "set_param", voice_registry=voices,
                          path="amb_rain.events[a1].source", value={
                              "query": "rain", "mode": "procedural", "procedural_type": "rain",
                          })
    result = apply_edit(prepared.score, "set_param", voice_registry=voices,
                        path="amb_rain.events[a1].source.procedural_type", value="pink")
    assert result.needs_resolve and result.needs_layout
    assert result.score.tracks[0].events[0].source.procedural_type == "pink"


def test_set_param_applies_its_value(resolved_score, voices):
    result = apply_edit(resolved_score, "set_param", voice_registry=voices,
                        path="mix.ducking[0].depth_db", value=5)
    assert result.score.mix.ducking[0].depth_db == 5
    assert resolved_score.mix.ducking[0].depth_db == 4


def test_replace_asset(resolved_score, voices):
    result = apply_edit(resolved_score, "replace_asset", voice_registry=voices,
                        event_path="wh_main.events[w1]", exclude=["asset_w1"])
    assert result.score.meta.version == 2
    assert result.needs_resolve and result.needs_layout
    assert result.resolve_events == (("wh_main", "w1"),)
    assert result.layout_events == (("wh_main", "w1"), ("wh_main", "w2"))
    assert result.excluded_assets == {("wh_main", "w1"): ["asset_w1"]}
    assert all(event.resolved is None for event in result.score.tracks[1].events)
    assert result.score.tracks[0].events[0].resolved is not None


def test_move_event_preserves_duration(resolved_score, voices):
    result = apply_edit(resolved_score, "move_event", voice_registry=voices,
                        event_path="wh_main.events[w2]", start_s=52.1)
    assert (result.needs_resolve, result.needs_layout) == (False, True)
    earlier, moved = result.score.tracks[1].events
    assert (moved.start_s, moved.end_s, moved.resolved) == (52.1, 64.1, None)
    assert earlier.resolved is not None
    assert result.score.meta.version == 2


def test_delete_event_reflows_later_whisper(resolved_score, voices):
    result = apply_edit(resolved_score, "delete_event", voice_registry=voices,
                        event_path="wh_main.events[w1]")
    assert (result.needs_resolve, result.needs_layout) == (False, True)
    assert [event.id for event in result.score.tracks[1].events] == ["w2"]
    assert result.score.tracks[1].events[0].resolved is None
    assert result.score.meta.version == 2


def test_add_event(resolved_score, voices, new_event):
    result = apply_edit(resolved_score, "add_event", voice_registry=voices,
                        track_id="tr_page", event=new_event)
    assert result.needs_resolve and result.needs_layout
    assert result.resolve_events == (("tr_page", "t2"),)
    assert result.layout_events == (("tr_page", "t2"),)
    assert result.score.tracks[2].events[0].resolved is not None
    assert result.score.tracks[2].events[-1].id == "t2"
    assert result.score.meta.version == 2


def test_add_and_delete_track(resolved_score, voices, new_track):
    added = apply_edit(resolved_score, "add_track", voice_registry=voices, track=new_track)
    assert added.needs_resolve and added.needs_layout
    assert added.resolve_events == (("tr_extra", "t2"),)
    assert added.score.tracks[-1].id == "tr_extra"
    assert added.score.meta.version == 2
    deleted = apply_edit(added.score, "delete_track", voice_registry=voices, track_id="tr_extra")
    assert deleted.needs_resolve and deleted.needs_layout
    assert deleted.resolve_events == ()
    assert [track.id for track in deleted.score.tracks] == [track.id for track in resolved_score.tracks]
    assert deleted.score.meta.version == 3


@pytest.mark.parametrize(("op", "args", "error"), [
    ("set_param", {"path": "mix.ducking[9].depth_db", "value": 5}, "Unknown parameter path"),
    ("set_param", {"path": "wh_main.params.gain_db", "value": 50}, "less than or equal to 6"),
    ("replace_asset", {"event_path": "tr_page.events[t1].source", "exclude": []}, "ending at the event ID"),
    ("replace_asset", {"event_path": "tr_page.events[t1]", "exclude": "asset_t1"}, "valid list"),
    ("move_event", {"event_path": "wh_main.events[w1]", "start_s": 118}, "exceeds meta.duration_s"),
    ("move_event", {"event_path": "wh_main.events[w1]", "start_s": 45}, "whisper events overlap"),
    ("delete_event", {"event_path": "tr_page.events[t1]"}, "at least 1"),
    ("add_event", {"track_id": "tr_page", "event": {
        "id": "t1", "start_s": 45, "end_s": 55,
        "source": {"category": "wood", "query": "wooden tap", "density_hz": 0.5},
    }}, "event IDs must be unique"),
    ("add_track", {"track": {"id": "empty", "type": "ambience", "events": []}}, "at least 1"),
    ("delete_track", {"track_id": "wh_main"}, "ducking references an unknown track"),
])
def test_invalid_edits_leave_input_unchanged(resolved_score, voices, op, args, error):
    before = resolved_score.model_dump()
    with pytest.raises((ValueError, ValidationError), match=error):
        apply_edit(resolved_score, op, voice_registry=voices, **args)
    assert resolved_score.model_dump() == before


def test_jsonl_appends_after_render(example_score, voices, tmp_path):
    def fake_render(result, out_dir):
        (out_dir / "score.json").write_text(result.score.model_dump_json(), encoding="utf-8")

    first = apply_edit(example_score, "set_param", voice_registry=voices,
                       path="tr_page.events[t1].spatial.distance_m", value=1.0)
    v2 = render_edit(first, runs_root=tmp_path, actor="agent", reason="调整距离", render_version=fake_render)
    second = apply_edit(first.score, "set_param", voice_registry=voices,
                        path="mix.limiter_db", value=-2)
    v3 = render_edit(second, runs_root=tmp_path, actor="script", render_version=fake_render)
    assert v2 == tmp_path / example_score.meta.id / "v2"
    assert v3 == tmp_path / example_score.meta.id / "v3"
    assert json.loads((v3 / "score.json").read_text(encoding="utf-8"))["meta"]["version"] == 3
    log_text = (v2.parent / "edits.jsonl").read_text(encoding="utf-8")
    assert log_text.endswith("\n")
    lines = log_text.splitlines()
    assert len(lines) == 2
    first_row, second_row = map(json.loads, lines)
    assert datetime.fromisoformat(first_row.pop("timestamp")).utcoffset() is not None
    assert first_row == {"from_version": 1, "to_version": 2, "op": "set_param", "args": {
        "path": "tr_page.events[t1].spatial.distance_m", "value": 1.0,
    }, "actor": "agent", "reason": "调整距离"}
    assert (second_row["from_version"], second_row["to_version"], second_row["actor"]) == (2, 3, "script")
    with pytest.raises(FileExistsError):
        render_edit(second, runs_root=tmp_path, render_version=fake_render)
    assert (v2.parent / "edits.jsonl").read_text(encoding="utf-8") == log_text


def test_failed_render_leaves_no_version_or_edit(example_score, voices, tmp_path):
    result = apply_edit(example_score, "set_param", voice_registry=voices, path="mix.limiter_db", value=-2)
    with pytest.raises(NotImplementedError):
        render_edit(result, runs_root=tmp_path)
    assert list((tmp_path / example_score.meta.id).iterdir()) == []
