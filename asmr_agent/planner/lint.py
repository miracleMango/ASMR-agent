"""Check ASMR domain rules on a validated, planned score."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Literal

from asmr_agent.config import load_config
from asmr_agent.score.schema import Event, Score, TrackType, TriggerSource, WhisperSource

_CONFIG = load_config()
_LINT = _CONFIG["planner"]["lint"]
_MAX_DENSITY_HZ = _CONFIG["score"]["trigger"]["density_hz_range"][-1]
_NO_AMBIENCE = re.compile(_LINT["no_ambience_pattern"])


@dataclass(frozen=True)
class LintIssue:
    rule: str
    severity: Literal["error", "warning"]
    message: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.message}"


def _distances(event: Event) -> set[float]:
    # 遗漏距离的关键帧继承前值，只需检查乐谱中实际填写的距离。
    return {event.spatial.distance_m} | {
        frame.dist for frame in event.spatial.motion if frame.dist is not None
    }


def lint_score(score: Score) -> list[LintIssue]:
    issues: list[LintIssue] = []
    has_ambience = False
    trigger_boundaries: Counter[float] = Counter()
    whisper_seconds = Decimal(0)
    char_rate = Decimal(str(_LINT["whisper_max_chars_per_second"]))
    min_whisper_m, max_whisper_m = _LINT["whisper_distance_m_range"]
    min_ambience_m = _LINT["ambience_min_distance_m"]
    intro_s = _LINT["ambience_only_intro_s"]

    for track in score.tracks:
        has_ambience |= track.type == TrackType.AMBIENCE
        for event in track.events:
            label = f"{track.id}/{event.id}"
            if track.type != TrackType.AMBIENCE and event.start_s < intro_s:
                issues.append(LintIssue("intro_ambience_only", "warning", f"{label} 在开头 {intro_s:g} 秒内出现。"))
            if isinstance(event.source, WhisperSource):
                start, end = Decimal(str(event.start_s)), Decimal(str(event.end_s))
                whisper_seconds += end - start
                # 保守估计停顿所需的时间，标点计入字符数，空白不计。
                chars = sum(not char.isspace() for char in event.source.text)
                allowed_chars = int(char_rate * (end - start))
                if chars > allowed_chars:
                    issues.append(LintIssue("whisper_text_length", "error", f"{label} 有 {chars} 字，时间槽最多容纳 {allowed_chars} 字。"))
                if any(not min_whisper_m <= d <= max_whisper_m for d in _distances(event)):
                    issues.append(LintIssue("whisper_distance", "error", f"{label} 的距离和运动关键帧距离须在 {min_whisper_m:g}–{max_whisper_m:g} m。"))
            elif isinstance(event.source, TriggerSource):
                if event.source.density_hz > _MAX_DENSITY_HZ:
                    issues.append(LintIssue("trigger_density", "error", f"{label} 的密度超过 {_MAX_DENSITY_HZ:g} Hz。"))
                trigger_boundaries[event.start_s] += 1
                trigger_boundaries[event.end_s] -= 1
            elif min(_distances(event)) < min_ambience_m:
                issues.append(LintIssue("ambience_distance", "warning", f"{label} 的距离低于 {min_ambience_m:g} m。"))

    active = 0
    max_active = _LINT["max_active_trigger_tracks"]
    # Schema 保证同轨事件不重叠。同一时刻的结束和开始抵消，衔接不算重叠。
    for time, change in sorted(trigger_boundaries.items()):
        active += change
        if active > max_active:
            issues.append(LintIssue("active_trigger_tracks", "error", f"{time:g} 秒时有 {active} 条触发音轨同时活跃，上限为 {max_active} 条。"))

    if not has_ambience and not _NO_AMBIENCE.search(score.meta.prompt):
        issues.append(LintIssue("ambience_presence", "warning", "请安排至少一条环境音轨，除非提示词明确要求无背景。"))

    # 总时长取所有耳语事件的时间槽之和。
    whisper_ratio = whisper_seconds / Decimal(str(score.meta.duration_s))
    max_whisper_ratio = Decimal(str(_LINT["whisper_max_duration_ratio"]))
    if whisper_ratio > max_whisper_ratio:
        issues.append(LintIssue("whisper_duration_ratio", "warning", f"耳语总时长占 {whisper_ratio:.1%}，建议不超过 {max_whisper_ratio:.0%}。"))

    return issues
