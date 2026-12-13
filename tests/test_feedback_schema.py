from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from uuid import UUID

from pydantic import ValidationError
import pytest

from asmr_agent.feedback.schema import FeedbackItem, ProposedEdit, TelemetryEvent
from asmr_agent.feedback.store import FeedbackStore


def item(**fields):
    return FeedbackItem(**(dict(score_id="study", version=1, mode="full", t_start=0,
                                t_end=1, polarity="negative", tags=["harsh"]) | fields))


@pytest.mark.parametrize("fields", [
    {"t_start": -1}, {"t_end": 0}, {"t_start": None}, {"t_end": float("inf")},
    {"mode": "global_only", "t_end": None}, {"tags": ["unknown"]}, {"overall_rating": 8},
    {"version": 0}, {"feedback_id": "invalid"}, {"created_at": "2026-01-01"},
    {"score_id": "../outside"}, {"mode": "blind_ab"},
])
def test_feedback_validation(fields):
    with pytest.raises(ValidationError):
        item(**fields)


def test_defaults_and_global_feedback():
    record = item(mode="global_only", t_start=None, t_end=None, overall_rating=7)
    assert UUID(record.feedback_id).version == 4
    assert datetime.fromisoformat(record.created_at).utcoffset().total_seconds() == 0


def test_jsonl_roundtrip_and_duplicate(tmp_path):
    store = FeedbackStore(tmp_path)
    rows = [item(comment="轻一点\n谢谢") for _ in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(store.append_feedback, rows))
    assert {f.feedback_id for f in store.feedback("study")} == {f.feedback_id for f in rows}
    with pytest.raises(FileExistsError):
        store.append_feedback(rows[0])
    event = TelemetryEvent(event_type="tag_click", t_audio_s=4, wall_ms=10, version=1,
                           participant_id="P01", payload={"tag": "harsh"})
    store.append_telemetry("study", [event, event])
    assert store.telemetry("study") == [event, event]


def test_invalid_event_and_confidence():
    with pytest.raises(ValidationError):
        TelemetryEvent(event_type="click", t_audio_s=0, wall_ms=-1, version=1)
    with pytest.raises(ValidationError):
        ProposedEdit(op="set_param", args={}, confidence=2, rationale="超出范围")
