from copy import deepcopy

import pytest
from pydantic import ValidationError

from asmr_agent.planner.lint import lint_score
from asmr_agent.score import validate_score


@pytest.mark.parametrize(
    ("track", "event", "change", "rule", "severity"),
    [
        (1, 0, {"end_s": 6.2}, "whisper_text_length", "error"),
        (1, 0, {"spatial": {"distance_m": 0.61}}, "whisper_distance", "error"),
        (0, 0, {"spatial": {"distance_m": 1.49}}, "ambience_distance", "warning"),
        (1, 0, {"start_s": 2.99}, "intro_ambience_only", "warning"),
        (1, 1, {"end_s": 120}, "whisper_duration_ratio", "warning"),
        (1, 0, {"spatial": {"distance_m": 0.2, "motion": [{"t": 4, "dist": 0.7}]}},
         "whisper_distance", "error"),
    ],
)
def test_event_rules(score_data, voices, track, event, change, rule, severity):
    score_data["tracks"][track]["events"][event].update(change)
    issues = lint_score(validate_score(score_data, voice_registry=voices))
    assert {(issue.rule, issue.severity) for issue in issues} == {(rule, severity)}


def test_trigger_density(example_score, voices):
    # 构造校验后被改动的对象，独立测试与 schema 重叠的领域规则。
    example_score.tracks[2].events[0].source.density_hz = 4.01
    with pytest.raises(ValidationError, match="density_hz"):
        validate_score(example_score.model_dump(), voice_registry=voices)
    assert [(issue.rule, issue.severity) for issue in lint_score(example_score)] == [("trigger_density", "error")]


@pytest.mark.parametrize(("third_start", "expected"), [(39.9, True), (40, False)])
def test_simultaneous_trigger_tracks(score_data, voices, third_start, expected):
    template = score_data["tracks"][2]
    # 清掉示例中的运动关键帧，缩短事件后仍可通过 schema。
    template["events"][0].pop("spatial")
    for track_id, start, end in (("second", 30, 60), ("third", third_start, 60)):
        track = deepcopy(template)
        track["id"] = track_id
        track["events"][0].update(start_s=start, end_s=end)
        score_data["tracks"].append(track)
    issues = lint_score(validate_score(score_data, voice_registry=voices))
    assert [(issue.rule, issue.severity) for issue in issues] == (
        [("active_trigger_tracks", "error")] if expected else []
    )


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("轻声翻书。", True),
        ("风格干净，不要背景音乐，保留窗外雨声。", True),
        ("只听翻书声，无背景音。", False),
        ("要纯净、无背景。", False),
        ("听听翻书，不使用任何环境声音。", False),
    ],
)
def test_ambience_presence(score_data, voices, prompt, expected):
    score_data["tracks"].pop(0)
    del score_data["mix"]["ducking"]
    score_data["meta"]["prompt"] = prompt
    issues = lint_score(validate_score(score_data, voice_registry=voices))
    assert [(issue.rule, issue.severity) for issue in issues] == (
        [("ambience_presence", "warning")] if expected else []
    )


def test_rule_thresholds_are_inclusive(score_data, voices):
    ambience, whisper, trigger = score_data["tracks"]
    ambience["events"][0]["spatial"]["distance_m"] = 1.5
    first, second = whisper["events"]
    first.update(start_s=3, end_s=5, spatial={"distance_m": 0.05})
    first["source"]["text"] = "慢慢放下你的手"
    second.update(end_s=120, spatial={"distance_m": 0.6})
    trigger["events"][0]["source"]["density_hz"] = 4
    assert lint_score(validate_score(score_data, voice_registry=voices)) == []
