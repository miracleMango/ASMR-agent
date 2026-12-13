"""Contracts shared by the listening UI, study logs, and attribution engines."""

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationInfo, field_validator, model_validator

from asmr_agent.config import load_config
from asmr_agent.score.schema import NonnegativeTime, ScoreId

_FEEDBACK = load_config()["feedback"]
_TAGS = {tag["id"]: tag["polarity"] for tag in _FEEDBACK["tags"]}
_GLOBAL = _FEEDBACK["global_only"]
Version = Annotated[int, Field(ge=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FeedbackContent(Contract):
    mode: Literal["full", "global_only", "placebo"] = "full"
    participant_id: str | None = None
    t_start: NonnegativeTime | None = None
    t_end: NonnegativeTime | None = None
    tags: list[str] = Field(default_factory=list)
    polarity: Literal["negative", "positive", "mixed"]
    comment: str = ""
    overall_rating: int | None = Field(default=None, ge=1, le=7)

    @model_validator(mode="after")
    def check_feedback(self, info: ValidationInfo) -> Self:
        if self.t_start is None or self.t_end is None:
            if self.mode != "global_only" or self.t_start != self.t_end:
                raise ValueError("请提供完整的反馈时间区间")
        elif self.t_end <= self.t_start:
            raise ValueError("结束时间必须晚于开始时间")
        if not (info.context or {}).get("historical") and any(tag not in _TAGS for tag in self.tags):
            raise ValueError("未知的感知标签")
        return self

    @property
    def negative_tags(self) -> list[str]:
        if self.tags or self.mode != "global_only":
            return list(dict.fromkeys(tag for tag in self.tags if _TAGS.get(tag) == "negative"))
        return [tag for tag, keywords in _GLOBAL["keywords"].items()
                if tag in _TAGS and _TAGS[tag] == "negative" and any(word in self.comment for word in keywords)]

    @property
    def soften_global(self) -> bool:
        return self.mode == "global_only" and not self.negative_tags and (
            self.polarity == "negative" or
            (self.overall_rating is not None and self.overall_rating <= _GLOBAL["low_rating_max"]))

    @property
    def is_anchor(self) -> bool:
        if self.mode == "global_only":
            return not self.negative_tags and not self.soften_global and (
                self.polarity == "positive" or bool(self.tags) or
                (self.overall_rating is not None and self.overall_rating >= _GLOBAL["high_rating_min"]))
        if self.tags:
            return all(_TAGS.get(tag) == "positive" for tag in self.tags)
        return self.polarity == "positive"


class FeedbackItem(FeedbackContent):
    feedback_id: str = Field(default_factory=lambda: uuid4().hex)
    score_id: ScoreId
    version: Version
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @field_validator("feedback_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        parsed = UUID(value)
        if parsed.hex != value or parsed.version != 4:
            raise ValueError("feedback_id must be UUID4 hex")
        return value

    @field_validator("created_at")
    @classmethod
    def utc_time(cls, value: str) -> str:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None:
            raise ValueError("created_at requires a timezone")
        return stamp.astimezone(UTC).isoformat()


class TelemetryEvent(Contract):
    event_type: Literal["play", "pause", "seek", "region_select", "quick_mark", "tag_click",
                        "submit_feedback", "version_switch", "ab_vote"]
    t_audio_s: NonnegativeTime
    wall_ms: NonnegativeTime
    version: Version
    participant_id: str | None = None
    payload: dict[str, JsonValue] = Field(default_factory=dict)


class ProposedEdit(Contract):
    op: Literal["set_param", "replace_asset", "move_event", "delete_event", "add_event",
                "add_track", "delete_track"]
    args: dict[str, Any]
    target_track_id: ScoreId | None = None
    target_event_id: ScoreId | None = None
    confidence: float = Field(ge=0, le=1)
    rationale: str


class AttributionPlan(Contract):
    feedback_id: str
    engine: str
    edits: list[ProposedEdit]
    summary: str
