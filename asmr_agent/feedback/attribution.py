"""Deterministic attribution over the same time grid used by the renderer."""

from pathlib import Path
from typing import Protocol

import pandas as pd

from asmr_agent.config import load_config
from asmr_agent.score.schema import Event, Score, Track
from .schema import AttributionPlan, FeedbackItem, ProposedEdit

_CFG = load_config()
_RULES = _CFG["feedback"]["rules"]
_SCORE = _CFG["score"]
ANCHOR_SUMMARY = "已记住你的偏好，将应用到后续生成"


class Attributor(Protocol):
    def attribute(self, feedback: FeedbackItem, score: Score, version_dir: Path) -> AttributionPlan:
        """Return operations for this exact score revision, without mutating it."""
        ...


def _active_events(directory: Path, start: float, end: float) -> pd.DataFrame:
    filters = [("t_s", ">=", start), ("t_s", "<=", end), ("track_id", "!=", "__mix__")]
    features = pd.read_parquet(directory / "features.parquet",
                               filters=[*filters, ("feature", "in", ["active", "rms_db", "hf_ratio"])])
    timeline = pd.read_parquet(directory / "param_timeline.parquet", filters=filters)
    grid = features.pivot(index=["track_id", "t_s"], columns="feature", values="value")
    if grid.empty:
        return pd.DataFrame()
    frames = grid.loc[grid.active == 1].copy()
    frames["track_hf"] = frames.groupby(level="track_id").hf_ratio.transform("mean")
    frames["track_rms"] = frames.groupby(level="track_id").rms_db.transform("mean")
    active = frames.merge(timeline, on=["track_id", "t_s"])
    return (active.groupby(["track_id", "event_id"], as_index=False)
            .agg(rms_db=("rms_db", "mean"), track_hf=("track_hf", "first"),
                 track_rms=("track_rms", "first"), distance_m=("distance_m", "min"))
            .sort_values(["track_rms", "rms_db", "track_id", "event_id"], ascending=[False, False, True, True]))


class RuleAttributor:
    def attribute(self, feedback: FeedbackItem, score: Score, version_dir: Path) -> AttributionPlan:
        plan = AttributionPlan(feedback_id=feedback.feedback_id, engine="rule_v1", edits=[],
                               summary="已记录反馈，所选范围内没有适用的参数调整")
        if feedback.is_anchor:
            plan.summary = ANCHOR_SUMMARY
            return plan
        if feedback.soften_global:
            tracks = {t.id: t for t in score.tracks if t.type != "ambience"}
            if not tracks:
                return plan
            rms = pd.read_parquet(version_dir / "features.parquet", columns=["track_id", "value"],
                                  filters=[("feature", "==", "rms_db"), ("track_id", "in", list(tracks)),
                                           ("t_s", ">=", 0), ("t_s", "<=", score.meta.duration_s)])
            if not rms.empty:
                track = tracks[rms.groupby("track_id").value.mean().idxmax()]
                gain = max(_SCORE["track"]["gain_db_range"][0],
                           track.params.gain_db - _CFG["feedback"]["global_only"]["gain_step_db"])
                if gain != track.params.gain_db:
                    plan.summary = f"整段平均响度最高的非环境轨为 {track.label or track.id}，将轨道增益降至 {gain:g} dB"
                    plan.edits.append(ProposedEdit(
                        op="set_param", args={"path": f"{track.id}.params.gain_db", "value": gain},
                        target_track_id=track.id, confidence=_RULES["confidence"], rationale=plan.summary,
                    ))
            return plan
        if feedback.mode == "global_only":
            feedback = feedback.model_copy(update={"t_start": 0., "t_end": score.meta.duration_s})
        ranked = _active_events(version_dir, feedback.t_start, feedback.t_end)
        if ranked.empty:
            return plan
        # Work on a copy so that multiple spatial rules compose their keyframe changes.
        events = {(track.id, event.id): (track, event)
                  for track in score.model_copy(deep=True).tracks for event in track.events}
        for tag in feedback.negative_tags:
            candidates = ranked
            if tag == "harsh":
                candidates = ranked.sort_values("track_hf", ascending=False, kind="stable")
            elif tag == "too_loud":
                candidates = ranked.sort_values("rms_db", ascending=False, kind="stable")
            elif tag == "too_close":
                candidates = ranked.sort_values("distance_m", kind="stable")
            for row in candidates.itertuples(index=False):
                track, event = events[row.track_id, row.event_id]
                if tag == "too_dense" and track.type != "trigger":
                    continue
                if tag == "dislike_sound" and not (track.type == "trigger" or (
                    track.type == "ambience" and event.source.mode == "retrieve"
                )):
                    continue
                plan.edits.extend(self._proposals(tag, track, event, feedback))
                break
        if plan.edits:
            plan.summary = "；".join(edit.rationale for edit in plan.edits)
        return plan

    def _proposals(self, tag: str, track: Track, event: Event, feedback: FeedbackItem) -> list[ProposedEdit]:
        base = f"{track.id}.events[{event.id}]"
        prefix = f"{feedback.t_start:g}–{feedback.t_end:g} 秒，{track.label or track.id}"
        edits = []

        def propose(op, args, message):
            edits.append(ProposedEdit(op=op, args=args, target_track_id=track.id,
                                      target_event_id=event.id, confidence=_RULES["confidence"],
                                      rationale=prefix + message))

        def set_value(path, old, new, message):
            if old != new:
                propose("set_param", {"path": path, "value": new}, message)

        if tag == "harsh":
            eq = track.params.eq
            hz = _RULES["initial_lowpass_hz"] if eq.lowpass_hz is None else min(
                eq.lowpass_hz, max(_RULES["min_lowpass_hz"], eq.lowpass_hz * _RULES["lowpass_factor"]))
            shelf = max(_SCORE["track"]["eq"]["shelf_db_range"][0], eq.high_shelf_db - _RULES["shelf_step_db"])
            set_value(f"{track.id}.params.eq.lowpass_hz", eq.lowpass_hz, hz, f"高频占比偏高，将低通设为 {hz:g} Hz")
            set_value(f"{track.id}.params.eq.high_shelf_db", eq.high_shelf_db, shelf, f"高架增益降至 {shelf:g} dB")
        elif tag == "too_loud":
            gain = max(_SCORE["event"]["gain_db_range"][0], event.gain_db - _RULES["gain_step_db"])
            set_value(f"{base}.gain_db", event.gain_db, gain, f"响度突出，将事件增益降至 {gain:g} dB")
        elif tag == "too_dense":
            density = event.source.density_hz
            reduced = min(density, max(_RULES["min_density_hz"], density * _RULES["density_factor"]))
            set_value(f"{base}.source.density_hz", density, reduced, f"触发过密，将密度调至 {reduced:g} Hz")
        elif tag == "dislike_sound" and event.resolved and event.resolved.asset_refs:
            propose("replace_asset", {"event_path": base, "exclude": sorted(set(event.resolved.asset_refs))},
                    "将重新选取素材，排除当前片段")
        elif tag in ("too_close", "unnatural_space"):
            spatial = event.spatial
            before = [frame.model_dump() for frame in spatial.motion]
            if tag == "too_close":
                limit = (_CFG["planner"]["lint"]["whisper_distance_m_range"] if track.type == "whisper"
                         else _SCORE["spatial"]["distance_m_range"])[1]

                def farther(distance):
                    return min(limit, distance * _RULES["distance_factor"])

                distance = farther(spatial.distance_m)
                set_value(f"{base}.spatial.distance_m", spatial.distance_m, distance,
                          f"离耳较近，将基础距离设为 {distance:g} 米")
                for frame in spatial.motion:
                    if frame.dist is not None:
                        frame.dist = farther(frame.dist)
                message = "将运动轨迹的距离同步拉远"
            else:
                limit = _RULES["azimuth_limit_deg"]
                az = max(-limit, min(limit, spatial.azimuth_deg * _RULES["motion_factor"]))
                set_value(f"{base}.spatial.azimuth_deg", spatial.azimuth_deg, az, f"将方位角收至 {az:g}°")
                for frame in spatial.motion:
                    if frame.az is not None:
                        frame.az = max(-limit, min(limit, frame.az * _RULES["motion_factor"]))
                message = "收窄轨迹的方位角变化"
            set_value(f"{base}.spatial.motion", before, [f.model_dump() for f in spatial.motion], message)
        return edits
