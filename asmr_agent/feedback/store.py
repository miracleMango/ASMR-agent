"""UTF-8 append-only run logs, shared by request threads and job workers."""

import json
from pathlib import Path
from threading import RLock

from asmr_agent.run_paths import DEFAULT_RUNS_ROOT, version_dir
from .schema import FeedbackItem, TelemetryEvent

_LOCK = RLock()


def records(path: Path) -> list[dict]:
    with _LOCK:
        if not path.is_file():
            return []
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]


class FeedbackStore:
    def __init__(self, runs_root: Path = DEFAULT_RUNS_ROOT):
        self.root = Path(runs_root)

    def _file(self, score_id: str, name: str) -> Path:
        return version_dir(score_id, 1, self.root).parent / name

    def append_feedback(self, item: FeedbackItem) -> None:
        path = self._file(item.score_id, "feedback.jsonl")
        with _LOCK:
            if any(row["feedback_id"] == item.feedback_id for row in records(path)):
                raise FileExistsError("该反馈已经提交")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(item.model_dump_json() + "\n")

    def feedback(self, score_id: str) -> list[FeedbackItem]:
        return [FeedbackItem.model_validate(row, context={"historical": True})
                for row in records(self._file(score_id, "feedback.jsonl"))]

    def append_telemetry(self, score_id: str, events: list[TelemetryEvent]) -> None:
        path = self._file(score_id, "telemetry.jsonl")
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.writelines(event.model_dump_json() + "\n" for event in events)

    def telemetry(self, score_id: str) -> list[TelemetryEvent]:
        return [TelemetryEvent.model_validate(row) for row in records(self._file(score_id, "telemetry.jsonl"))]
