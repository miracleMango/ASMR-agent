"""The version 1.0 score contract shared by the planner and audio pipeline."""

from collections.abc import Container, Mapping
from decimal import Decimal
from enum import StrEnum
import re
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from asmr_agent.config import load_config

_CONFIG = load_config()
_SCORE = _CONFIG["score"]
_META = _SCORE["meta"]
_TRACK = _SCORE["track"]
_EQ = _TRACK["eq"]
_EVENT = _SCORE["event"]
_SPATIAL = _SCORE["spatial"]
_WHISPER = _SCORE["whisper"]
_TRIGGER = _SCORE["trigger"]
_MIX = _SCORE["mix"]
_SAMPLE_RATE = _CONFIG["audio"]["sample_rate"]
_HAN = re.compile(r"[\u4e00-\u9fff]")
_ASCII_LETTER = re.compile(r"[A-Za-z]")


def _bounds(values: list[float]) -> dict[str, float]:
    lower, upper = values
    return {"ge": lower, "le": upper}


ScoreId = Annotated[str, Field(pattern=_SCORE["id_pattern"])]
NonnegativeTime = Annotated[float, Field(ge=0)]
Azimuth = Annotated[float, Field(**_bounds(_SPATIAL["azimuth_deg_range"]))]
Elevation = Annotated[float, Field(**_bounds(_SPATIAL["elevation_deg_range"]))]
Distance = Annotated[float, Field(**_bounds(_SPATIAL["distance_m_range"]))]
EnglishQuery = Annotated[
    str,
    Field(description="英文检索词。至少含一个 ASCII 字母 [A-Za-z]，且不得含汉字。"),
]


class TrackType(StrEnum):
    WHISPER = "whisper"
    TRIGGER = "trigger"
    AMBIENCE = "ambience"


class TriggerCategory(StrEnum):
    TAPPING = "tapping"
    SCRATCHING = "scratching"
    PAGE_TURN = "page_turn"
    BRUSHING = "brushing"
    SCISSORS = "scissors"
    CRINKLING = "crinkling"
    LIQUID = "liquid"
    WOOD = "wood"
    KEYBOARD = "keyboard"
    EAR_CLEANING = "ear_cleaning"
    MOUTH_SOUNDS = "mouth_sounds"
    HAIR = "hair"
    FABRIC = "fabric"
    OTHER = "other"


class Rhythm(StrEnum):
    REGULAR = "regular"
    JITTERED = "jittered"
    CLUSTERED = "clustered"


class AmbienceMode(StrEnum):
    RETRIEVE = "retrieve"
    PROCEDURAL = "procedural"


class ProceduralType(StrEnum):
    PINK = "pink"
    BROWN = "brown"
    RAIN = "rain"


class ScoreModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Meta(ScoreModel):
    id: ScoreId
    version: int = Field(default=_META["version"], ge=_META["version"])
    prompt: str = Field(description="用户原始提示词。")
    seed: int = _META["seed"]
    duration_s: float = Field(default=float(_META["duration_s"]), **_bounds(_META["duration_s_range"]))
    sample_rate: int = Field(default=_SAMPLE_RATE, ge=_SAMPLE_RATE, le=_SAMPLE_RATE)
    target_lufs: float = Field(default=float(_META["target_lufs"]), **_bounds(_META["target_lufs_range"]))
    language: str = _META["language"]


class EQ(ScoreModel):
    highpass_hz: float | None = Field(default=None, **_bounds(_EQ["highpass_hz_range"]))
    lowpass_hz: float | None = Field(default=None, **_bounds(_EQ["lowpass_hz_range"]))
    high_shelf_db: float = Field(default=float(_EQ["shelf_db"]), **_bounds(_EQ["shelf_db_range"]))
    low_shelf_db: float = Field(default=float(_EQ["shelf_db"]), **_bounds(_EQ["shelf_db_range"]))


class TrackParams(ScoreModel):
    gain_db: float = Field(default=float(_TRACK["gain_db"]), **_bounds(_TRACK["gain_db_range"]))
    eq: EQ = Field(default_factory=EQ)
    reverb_send: float = Field(default=float(_TRACK["reverb_send"]), **_bounds(_TRACK["reverb_send_range"]))


class Keyframe(ScoreModel):
    t: NonnegativeTime = Field(description="相对事件开始的秒数。")
    az: Azimuth | None = None
    el: Elevation | None = None
    dist: Distance | None = None


class Spatial(ScoreModel):
    azimuth_deg: Azimuth = float(_SPATIAL["azimuth_deg"])
    elevation_deg: Elevation = float(_SPATIAL["elevation_deg"])
    distance_m: Distance = _SPATIAL["distance_m"]
    motion: list[Keyframe] = Field(
        default_factory=list,
        description="按 t 升序。缺省的 az、el、dist 沿用上一个关键帧，首帧沿用 spatial。",
    )

    @model_validator(mode="after")
    def check_motion_order(self) -> Self:
        if any(previous.t > current.t for previous, current in zip(self.motion, self.motion[1:])):
            raise ValueError("spatial.motion must be sorted by t")
        return self

    def motion_with_defaults(self) -> list[Keyframe]:
        """Expand inherited coordinates for rendering without changing the score."""
        coordinates = {"az": self.azimuth_deg, "el": self.elevation_deg, "dist": self.distance_m}
        expanded = []
        for frame in self.motion:
            for axis in coordinates:
                value = getattr(frame, axis)
                if value is not None:
                    coordinates[axis] = value
            expanded.append(frame.model_copy(update=coordinates))
        return expanded


class WhisperSource(ScoreModel):
    text: str = Field(description="非空耳语文本。meta.language 为 zh 时至少含一个汉字。")
    voice_id: str = Field(description="来自运行时音色注册表的音色 ID。")
    speed: float = Field(default=_WHISPER["speed"], **_bounds(_WHISPER["speed_range"]))

    @field_validator("text")
    @classmethod
    def check_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("whisper text must not be blank")
        return value


class QuerySource(ScoreModel):
    query: EnglishQuery

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        if not _ASCII_LETTER.search(value) or _HAN.search(value):
            raise ValueError("query must contain an ASCII letter and no Chinese characters")
        return value


class TriggerSource(QuerySource):
    category: TriggerCategory
    density_hz: float = Field(gt=_TRIGGER["density_hz_range"][0], le=_TRIGGER["density_hz_range"][1])
    rhythm: Rhythm = Rhythm(_TRIGGER["rhythm"])
    variation: float = Field(default=_TRIGGER["variation"], **_bounds(_TRIGGER["variation_range"]))


class AmbienceSource(QuerySource):
    mode: AmbienceMode = AmbienceMode(_SCORE["ambience"]["mode"])
    procedural_type: ProceduralType | None = Field(
        default=None, description="mode 为 procedural 时使用。"
    )

    @model_validator(mode="after")
    def check_procedural_type(self) -> Self:
        if (self.mode == AmbienceMode.PROCEDURAL) != (self.procedural_type is not None):
            raise ValueError("procedural_type is required in procedural mode and only valid in that mode")
        return self


Source = WhisperSource | TriggerSource | AmbienceSource
_SOURCE_TYPES = {
    TrackType.WHISPER: WhisperSource,
    TrackType.TRIGGER: TriggerSource,
    TrackType.AMBIENCE: AmbienceSource,
}


class Resolved(ScoreModel):
    asset_refs: list[str]
    start_s: NonnegativeTime
    end_s: NonnegativeTime
    duration_s: float = Field(gt=0)
    onsets_s: list[NonnegativeTime] | None = Field(default=None, description="触发音的绝对时间。")
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_times(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError("resolved.end_s must be greater than resolved.start_s")
        if self.onsets_s is not None and any(
            not self.start_s <= onset <= self.end_s for onset in self.onsets_s
        ):
            raise ValueError("resolved.onsets_s must be within the resolved event")
        return self


class Event(ScoreModel):
    id: ScoreId
    start_s: NonnegativeTime
    end_s: NonnegativeTime
    source: Source
    spatial: Spatial = Field(default_factory=Spatial)
    gain_db: float = Field(default=float(_EVENT["gain_db"]), **_bounds(_EVENT["gain_db_range"]))
    fade_in_s: float = Field(default=_EVENT["fade_s"], ge=_EVENT["min_fade_s"])
    fade_out_s: float = Field(default=_EVENT["fade_s"], ge=_EVENT["min_fade_s"])
    resolved: Resolved | None = Field(default=None, description="由系统回填，规划器不得输出。")

    @model_validator(mode="after")
    def check_times(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        # Compare decimal seconds so a fade exactly filling its event is valid.
        duration = Decimal(str(self.end_s)) - Decimal(str(self.start_s))
        if Decimal(str(self.fade_in_s)) + Decimal(str(self.fade_out_s)) > duration:
            raise ValueError("fade_in_s + fade_out_s exceeds event duration")
        if any(Decimal(str(frame.t)) > duration for frame in self.spatial.motion):
            raise ValueError("spatial.motion keyframe t exceeds event duration")
        return self


def _check_no_overlap(intervals: list[tuple[float, float]], label: str) -> None:
    ordered = sorted(intervals)
    if any(current[0] < previous[1] for previous, current in zip(ordered, ordered[1:])):
        raise ValueError(f"{label} events overlap")


class Track(ScoreModel):
    id: ScoreId
    type: TrackType
    label: str = ""
    params: TrackParams = Field(default_factory=TrackParams)
    events: list[Event] = Field(min_length=_TRACK["min_events"])

    @model_validator(mode="after")
    def check_events(self) -> Self:
        if len({event.id for event in self.events}) != len(self.events):
            raise ValueError("event IDs must be unique within a track")
        for event in self.events:
            if not isinstance(event.source, _SOURCE_TYPES[self.type]):
                raise ValueError(f"event {event.id!r} source does not match {self.type} track")
            if self.type != TrackType.TRIGGER and event.resolved and event.resolved.onsets_s is not None:
                raise ValueError("resolved.onsets_s is only valid on trigger tracks")
        if self.type in (TrackType.WHISPER, TrackType.TRIGGER):
            _check_no_overlap([(event.start_s, event.end_s) for event in self.events], self.type)
        if self.type == TrackType.WHISPER:
            _check_no_overlap([
                (event.resolved.start_s, event.resolved.end_s)
                for event in self.events if event.resolved is not None
            ], "resolved whisper")
        return self


class DuckingRule(ScoreModel):
    target: ScoreId
    by: ScoreId
    depth_db: float = Field(**_bounds(_MIX["ducking_depth_db_range"]))


class Mix(ScoreModel):
    ducking: list[DuckingRule] | None = None
    limiter_db: float = Field(default=_MIX["limiter_db"], **_bounds(_MIX["limiter_db_range"]))


class Score(ScoreModel):
    schema_version: str = _SCORE["schema_version"]
    meta: Meta
    tracks: list[Track] = Field(min_length=_TRACK["count_range"][0], max_length=_TRACK["count_range"][1])
    mix: Mix = Field(default_factory=Mix)

    @model_validator(mode="after")
    def check_score(self, info: ValidationInfo) -> Self:
        context = info.context or {}
        voice_registry = context.get("voice_registry")
        track_ids = {track.id for track in self.tracks}
        if len(track_ids) != len(self.tracks):
            raise ValueError("track IDs must be unique")
        for rule in self.mix.ducking or []:
            if rule.target not in track_ids or rule.by not in track_ids:
                raise ValueError("ducking references an unknown track ID")

        for track in self.tracks:
            for event in track.events:
                if event.end_s > self.meta.duration_s:
                    raise ValueError(f"event {track.id}/{event.id} exceeds meta.duration_s")
                if not context.get("allow_resolved", True) and "resolved" in event.model_fields_set:
                    raise ValueError("resolved is populated by the system, not by the planner")
                if event.resolved is not None and event.resolved.end_s > self.meta.duration_s:
                    raise ValueError(f"resolved event {track.id}/{event.id} exceeds meta.duration_s")
                if isinstance(event.source, WhisperSource):
                    if voice_registry is None or event.source.voice_id not in voice_registry:
                        raise ValueError(f"voice_id {event.source.voice_id!r} is not registered")
                    if self.meta.language == "zh" and not _HAN.search(event.source.text):
                        raise ValueError("Chinese whisper text must contain a Chinese character")
        return self


def validate_score(
    document: Mapping[str, Any] | str | bytes,
    *,
    voice_registry: Container[str],
    allow_resolved: bool = True,
) -> Score:
    """Validate a decoded document or JSON with the supplied voice registry."""
    context = {"voice_registry": voice_registry, "allow_resolved": allow_resolved}
    if not isinstance(document, Mapping):
        return Score.model_validate_json(document, context=context)
    return Score.model_validate(document, context=context)


def export_json_schema(*, for_planner: bool = True) -> dict[str, Any]:
    """Export the Pydantic schema, hiding system-filled fields for the planner."""
    schema = Score.model_json_schema()
    if for_planner:
        schema["$defs"]["Event"]["properties"].pop("resolved")
        schema["$defs"].pop("Resolved")
    return schema
