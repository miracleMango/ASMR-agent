from copy import deepcopy
import json

from pydantic import ValidationError
import pytest

from asmr_agent.score import Score, export_json_schema, validate_score
from asmr_agent.score.schema import AmbienceSource, TriggerSource, WhisperSource


def _set(document, path, value):
    for part in path[:-1]:
        document = document[part]
    document[path[-1]] = value


def _resolved(start_s, end_s):
    return {"asset_refs": ["fixture"], "start_s": start_s, "end_s": end_s,
            "duration_s": end_s - start_s}


def test_appendix_a_passes(example_path, voices):
    score = validate_score(example_path.read_bytes(), voice_registry=voices, allow_resolved=False)
    assert score.meta.id == "rain_night_001"
    assert isinstance(score.tracks[0].events[0].source, AmbienceSource)
    assert isinstance(score.tracks[1].events[0].source, WhisperSource)
    assert isinstance(score.tracks[2].events[0].source, TriggerSource)
    assert validate_score(score.model_dump_json(), voice_registry=voices) == score


def test_defaults_are_serialized(score_data, voices):
    del score_data["schema_version"]
    for key in ("version", "seed", "duration_s", "sample_rate", "target_lufs", "language"):
        del score_data["meta"][key]
    del score_data["mix"]
    del score_data["tracks"][2]["params"]
    del score_data["tracks"][2]["events"][0]["spatial"]
    dumped = json.loads(validate_score(score_data, voice_registry=voices).model_dump_json())
    assert dumped["schema_version"] == "1.0"
    assert dumped["meta"] == {"id": "rain_night_001", "prompt": score_data["meta"]["prompt"],
                              "version": 1, "seed": 42, "duration_s": 120.0,
                              "sample_rate": 48000, "target_lufs": -26.0, "language": "zh"}
    assert dumped["tracks"][2]["params"]["eq"]["highpass_hz"] is None
    assert dumped["tracks"][2]["events"][0]["spatial"]["motion"] == []
    assert dumped["mix"] == {"ducking": None, "limiter_db": -1.0}


@pytest.mark.parametrize("key", ["id", "prompt"])
def test_meta_required(score_data, voices, key):
    del score_data["meta"][key]
    with pytest.raises(ValidationError, match="Field required"):
        validate_score(score_data, voice_registry=voices)


@pytest.mark.parametrize(("path", "value", "error"), [
    (("meta", "id"), "Has spaces", "String should match pattern"),
    (("meta", "duration_s"), 601, "less than or equal to 600"),
    (("meta", "sample_rate"), 44100, "48000"),
    (("meta", "target_lufs"), -15, "less than or equal to -16"),
    (("tracks",), [], "at least 1"),
    (("tracks", 2, "id"), "amb_rain", "track IDs must be unique"),
    (("tracks", 1, "events", 1, "id"), "w1", "event IDs must be unique"),
    (("tracks", 1, "events", 1, "id"), "Invalid!", "String should match pattern"),
    (("tracks", 0, "events", 0, "start_s"), -1, "greater than or equal to 0"),
    (("tracks", 0, "events", 0, "end_s"), 121, "exceeds meta.duration_s"),
    (("tracks", 1, "events", 0, "end_s"), 6, "greater than start_s"),
    (("tracks", 1, "events", 1, "start_s"), 15, "whisper events overlap"),
    (("tracks", 1, "type"), "trigger", "source does not match"),
    (("tracks", 1, "events", 0, "source", "voice_id"), "absent", "not registered"),
    (("tracks", 1, "events", 0, "source", "text"), "Relax", "Chinese whisper text"),
    (("tracks", 1, "events", 0, "source", "text"), "  ", "must not be blank"),
    (("tracks", 1, "events", 0, "source", "speed"), 1.3, "less than or equal to 1.2"),
    (("tracks", 0, "events", 0, "source", "query"), "rain 雨", "no Chinese characters"),
    (("tracks", 2, "events", 0, "source", "query"), "123", "ASCII letter"),
    (("tracks", 2, "events", 0, "source", "density_hz"), 0, "greater than 0"),
    (("tracks", 2, "events", 0, "source", "category"), "bells", "page_turn"),
    (("tracks", 0, "events", 0, "source", "mode"), "procedural", "procedural_type is required"),
    (("tracks", 0, "events", 0, "source", "procedural_type"), "rain", "only valid in that mode"),
    (("tracks", 2, "params", "eq", "lowpass_hz"), 1500, "2000"),
    (("tracks", 2, "events", 0, "spatial", "distance_m"), 0.01, "0.05"),
    (("tracks", 2, "events", 0, "spatial", "motion", 1, "t"), 19, "keyframe t exceeds"),
    (("tracks", 2, "events", 0, "spatial", "motion", 0, "t"), 19, "must be sorted"),
    (("tracks", 1, "events", 0, "fade_in_s"), 0.004, "0.005"),
    (("tracks", 1, "events", 0, "fade_in_s"), 10, "exceeds event duration"),
    (("mix", "ducking", 0, "by"), "does_not_exist", "ducking references an unknown track"),
    (("mix", "limiter_db"), float("nan"), "finite number"),
])
def test_invalid_score(score_data, voices, path, value, error):
    _set(score_data, path, value)
    with pytest.raises(ValidationError, match=error):
        validate_score(score_data, voice_registry=voices)


def test_trigger_overlap(score_data, voices):
    events = score_data["tracks"][2]["events"]
    events.append({**deepcopy(events[0]), "id": "t2"})
    with pytest.raises(ValidationError, match="trigger events overlap"):
        validate_score(score_data, voice_registry=voices)


def test_resolved_whisper_overlap(score_data, voices):
    earlier, later = score_data["tracks"][1]["events"]
    earlier["resolved"] = _resolved(6, 56)
    later["resolved"] = _resolved(50, 62)
    with pytest.raises(ValidationError, match="resolved whisper events overlap"):
        validate_score(score_data, voice_registry=voices)


def test_resolved_onsets_only_for_trigger(score_data, voices):
    score_data["tracks"][1]["events"][0]["resolved"] = {**_resolved(6, 16), "onsets_s": [6]}
    with pytest.raises(ValidationError, match="only valid on trigger tracks"):
        validate_score(score_data, voice_registry=voices)


def test_english_whisper_with_runtime_voice_registration(score_data):
    score_data["meta"]["language"] = "en"
    for event in score_data["tracks"][1]["events"]:
        event["source"].update(text="Close your eyes.", voice_id="custom_english_voice")
    with pytest.raises(ValidationError, match="not registered"):
        Score.model_validate(score_data)
    assert validate_score(score_data, voice_registry={"custom_english_voice"}).meta.language == "en"


def test_keyframe_defaults_follow_the_base_and_previous_frame(score_data, voices):
    spatial_data = score_data["tracks"][2]["events"][0]["spatial"]
    spatial_data["motion"] = [{"t": 0}, {"t": 5, "az": 0, "dist": 0.35}, {"t": 18, "el": 5}]
    spatial = validate_score(score_data, voice_registry=voices).tracks[2].events[0].spatial
    assert [(frame.az, frame.el, frame.dist) for frame in spatial.motion_with_defaults()] == [
        (30, 0, 0.5), (0, 0, 0.35), (0, 5, 0.35),
    ]
    assert spatial.motion[0].az is None
    assert spatial.model_copy(update={"azimuth_deg": -30}).motion_with_defaults()[0].az == -30


def test_schema_export_and_planner_input(score_data, voices):
    planner_schema = export_json_schema()
    assert "resolved" not in planner_schema["$defs"]["Event"]["properties"]
    assert "Resolved" not in planner_schema["$defs"]
    assert "resolved" in export_json_schema(for_planner=False)["$defs"]["Event"]["properties"]
    assert "ASCII" in planner_schema["$defs"]["TriggerSource"]["properties"]["query"]["description"]
    assert "meta.language" in planner_schema["$defs"]["WhisperSource"]["properties"]["text"]["description"]
    score_data["tracks"][0]["events"][0]["resolved"] = None
    with pytest.raises(ValidationError, match="populated by the system"):
        validate_score(score_data, voice_registry=voices, allow_resolved=False)
