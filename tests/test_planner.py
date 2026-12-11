from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from pydantic import ValidationError

from asmr_agent.config import load_config
from asmr_agent.planner import Planner, PlannerContext, PlannerError, plan
from asmr_agent.score import export_json_schema, validate_score
from asmr_agent.score.schema import TriggerCategory


def _reply(content, *, finish_reason="stop"):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=20),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
    )


def _read_log(attempts_dir):
    return json.loads((attempts_dir.parent / "v1" / "run_log.json").read_text(encoding="utf-8"))


@pytest.fixture
def mock_planner(tmp_path, voices, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    client = Mock()
    return Planner(client=client, voice_registry=voices, runs_root=tmp_path), client


def test_repair_invalid_json_then_schema_error(mock_planner, tmp_path, score_data, voices):
    planner, client = mock_planner
    raw_outputs = []
    expected_error = None

    def respond(path, *, cast_to, body):
        nonlocal expected_error
        document = deepcopy(score_data)
        document["meta"].update(json.loads(body["messages"][1]["content"]))
        match len(raw_outputs):
            case 0:
                raw = '{"meta":\r\n'
            case 1:
                del document["tracks"][0]["events"][0]["source"]["query"]
                with pytest.raises(ValidationError) as error:
                    validate_score(document, voice_registry=voices, allow_resolved=False)
                expected_error = str(error.value)
                raw = json.dumps(document, ensure_ascii=False)
            case _:
                raw = json.dumps(document, ensure_ascii=False)
        raw_outputs.append(raw)
        return _reply(raw)

    client.post.side_effect = respond
    prompt = "雨夜里轻声哄睡，偶尔翻书。"
    context = PlannerContext(user_profile="偏好左耳", strategy_rules=["每句之后留出静默"])
    score = planner.plan(prompt, duration_s=135, seed=7, context=context)
    assert (score.meta.prompt, score.meta.duration_s, score.meta.seed) == (prompt, 135, 7)
    first, second, third = client.post.call_args_list
    assert first.args == ("/chat/completions",)
    request = first.kwargs["body"]
    config = load_config()["planner"]
    assert request["model"] == config["model"]
    assert request["temperature"] == config["temperature"]
    assert request["max_tokens"] == config["max_tokens"]
    assert request["response_format"] == {"type": "json_object"}
    system = request["messages"][0]["content"]
    assert json.dumps(export_json_schema(for_planner=True), ensure_ascii=False) in system
    assert json.dumps([category.value for category in TriggerCategory]) in system
    for text in ("只输出一个 json", "偏好左耳", "每句之后留出静默", *voices):
        assert text in system
    example = json.loads(system.rsplit("完整 json 示例（时长和内容以实际请求为准）：\n", 1)[1])
    assert validate_score(example, voice_registry=voices, allow_resolved=False)
    assert example["tracks"][0]["events"][0]["source"]["mode"] == "procedural"
    second_messages = second.kwargs["body"]["messages"]
    assert second_messages[-2]["content"] == raw_outputs[0]
    assert "Expecting value" in second_messages[-1]["content"]
    third_messages = third.kwargs["body"]["messages"]
    assert third_messages[-2]["content"] == raw_outputs[1]
    assert expected_error in third_messages[-1]["content"]
    attempts_dir = tmp_path / score.meta.id / "planner_attempts"
    assert [file.read_bytes() for file in sorted(attempts_dir.iterdir())] == [
        raw.encode("utf-8") for raw in raw_outputs
    ]
    log = _read_log(attempts_dir)
    assert log["planner"] == {"model": config["model"], "temperature": config["temperature"],
                              "attempts": 3, "prompt_tokens": 90, "completion_tokens": 60}
    assert log["warnings"] == []
    assert log["timings_s"]["plan"] > 0


def test_repair_lint_error_and_record_non_blocking_warning(mock_planner, tmp_path, score_data):
    planner, client = mock_planner

    def respond(path, *, cast_to, body):
        score_data["meta"].update(json.loads(body["messages"][1]["content"]))
        score_data["tracks"][0]["events"][0]["spatial"]["distance_m"] = 1.2
        whisper = score_data["tracks"][1]["events"][0]
        whisper["spatial"]["distance_m"] = 0.61 if client.post.call_count == 1 else 0.2
        return _reply(json.dumps(score_data, ensure_ascii=False))

    client.post.side_effect = respond
    score = planner.plan("轻声哄睡。")
    repair = client.post.call_args.kwargs["body"]["messages"][-1]["content"]
    assert "whisper_distance" in repair
    assert "ambience_distance" not in repair
    log = _read_log(tmp_path / score.meta.id / "planner_attempts")
    assert log["planner"]["attempts"] == 2
    assert len(log["warnings"]) == 1
    assert log["warnings"][0].startswith("ambience_distance:")


def test_blank_and_truncated_outputs_are_retried_and_preserved(mock_planner):
    planner, client = mock_planner
    client.post.side_effect = [_reply(None), _reply(" \n\t "), _reply('{"meta":', finish_reason="length")]
    with pytest.raises(PlannerError, match="3 次尝试") as error:
        planner.plan("听雨声。")
    attempts_dir = error.value.attempts_dir
    assert client.post.call_count == 3
    assert "返回内容为空" in client.post.call_args_list[1].kwargs["body"]["messages"][-1]["content"]
    assert [file.read_bytes() for file in sorted(attempts_dir.iterdir())] == [b"", b" \n\t ", b'{"meta":']
    assert "token 上限" in _read_log(attempts_dir)["warnings"][-1]


def test_missing_local_key_stops_before_request(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("asmr_agent.planner.planner.load_dotenv", lambda: None)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        plan("听雨声。")


def test_testset_distribution_and_fields():
    path = Path(__file__).resolve().parents[1] / "prompts_testset" / "test_prompts.yaml"
    prompts = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert Counter(entry["category"] for entry in prompts) == {
        "环境类": 4, "耳语主导": 4, "触发音主导": 6, "角色扮演": 3, "空间运动": 3,
    }
    assert len({entry["id"] for entry in prompts}) == len(prompts)
    min_s, max_s = load_config()["score"]["meta"]["duration_s_range"]
    for entry in prompts:
        assert set(entry) == {"id", "prompt", "duration_s", "category"}
        assert type(entry["duration_s"]) is int and min_s <= entry["duration_s"] <= max_s
        assert any("\u4e00" <= char <= "\u9fff" for char in entry["prompt"])
