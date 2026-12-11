"""Validate score edits and record completed edit renders."""

from collections.abc import Callable, Container
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
from typing import Any, Literal

from pydantic import ConfigDict, TypeAdapter
from pydantic_core import to_jsonable_python

from asmr_agent.render.renderer import render
from asmr_agent.run_paths import DEFAULT_RUNS_ROOT, version_dir

from .schema import Event, NonnegativeTime, Resolved, Score, Source, Track, TrackType, validate_score

_EVENT_PATH = re.compile(r"([a-z0-9_]+)\.events\[([a-z0-9_]+)\]((?:\.[a-z][a-z0-9_]*){0,2})")
_PARAM_PATH = re.compile(r"([a-z0-9_]+)\.params\.([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)?)")
_DUCKING_PATH = re.compile(r"mix\.ducking\[(0|[1-9][0-9]*)\]\.(target|by|depth_db)")
_ARGUMENTS = {
    "set_param": {"path", "value"},
    "replace_asset": {"event_path", "exclude"},
    "move_event": {"event_path", "start_s"},
    "delete_event": {"event_path"},
    "add_event": {"track_id", "event"},
    "add_track": {"track"},
    "delete_track": {"track_id"},
}
# §4.9 flag matrix, including the clarifications recorded in DECISIONS.md.
_SOURCE_RESOLVE = {"text", "voice_id", "speed", "query", "category", "mode", "procedural_type"}
_SOURCE_LAYOUT = {"density_hz", "rhythm"}
_EVENT_LAYOUT = {"start_s", "end_s"}
_TIME = TypeAdapter(NonnegativeTime, config=ConfigDict(allow_inf_nan=False))
_ASSET_REFS = TypeAdapter(list[str])
_SOURCE = TypeAdapter(Source)

Actor = Literal["user", "agent", "script"]
EventRef = tuple[str, str]  # (track_id, event_id)


@dataclass(frozen=True)
class EditPath:
    track_id: str | None
    event_id: str | None
    fields: tuple[str | int, ...]


@dataclass(frozen=True)
class EditResult:
    score: Score
    needs_resolve: bool
    needs_layout: bool
    resolve_events: tuple[EventRef, ...]
    layout_events: tuple[EventRef, ...]
    previous_resolved: dict[EventRef, Resolved]
    excluded_assets: dict[EventRef, list[str]]
    op: str
    args: dict[str, Any]


def parse_edit_path(path: str) -> EditPath:
    """Parse track parameters, event paths/fields, and mix parameters."""
    if not isinstance(path, str):
        raise ValueError("Edit path must be a string")
    if match := _EVENT_PATH.fullmatch(path):
        track_id, event_id, suffix = match.groups()
        fields = tuple(suffix[1:].split(".")) if suffix else ()
        if fields and fields[0] in {"id", "resolved"}:
            raise ValueError(f"Event field {fields[0]!r} is system-managed")
        return EditPath(track_id, event_id, fields)
    if match := _PARAM_PATH.fullmatch(path):
        track_id, suffix = match.groups()
        return EditPath(track_id, None, ("params", *suffix.split(".")))
    if match := _DUCKING_PATH.fullmatch(path):
        index, field = match.groups()
        return EditPath(None, None, ("ducking", int(index), field))
    if path in {"mix.ducking", "mix.limiter_db"}:
        return EditPath(None, None, (path.split(".")[1],))
    raise ValueError(f"Invalid edit path: {path!r}")


def _track(document: dict[str, Any], track_id: str) -> dict[str, Any]:
    for track in document["tracks"]:
        if track["id"] == track_id:
            return track
    raise ValueError(f"Unknown track ID: {track_id!r}")


def _event(track: dict[str, Any], event_id: str) -> dict[str, Any]:
    for event in track["events"]:
        if event["id"] == event_id:
            return event
    raise ValueError(f"Unknown event ID: {track['id']}/{event_id}")


def _set_field(root: dict[str, Any], fields: tuple[str | int, ...], value: Any) -> None:
    if not fields:
        raise ValueError("set_param requires a field path")
    target: Any = root
    try:
        for field in fields[:-1]:
            target = target[field]
        last = fields[-1]
        if isinstance(target, dict) and last not in target:
            raise KeyError(last)
        target[last] = value
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"Unknown parameter path: {fields!r}") from None


def _event_input(value: Any) -> dict[str, Any]:
    document = value.model_dump() if isinstance(value, Event) else value
    if not isinstance(document, dict):
        raise ValueError("event must be an object")
    return Event.model_validate({**document, "resolved": None}).model_dump()


def _clear_resolved(
    track: dict[str, Any],
    event_id: str,
    affected_start: float,
    previous: dict[EventRef, Resolved],
) -> list[EventRef]:
    refs = []
    for event in track["events"]:
        # A changed whisper can shift every subsequent event on the same track.
        if event["id"] == event_id or (
            track["type"] == TrackType.WHISPER and event["start_s"] >= affected_start
        ):
            ref = (track["id"], event["id"])
            refs.append(ref)
            if event["resolved"] is not None:
                previous[ref] = Resolved.model_validate(event["resolved"])
            event["resolved"] = None
    return refs


def apply_edit(score: Score, op: str, *, voice_registry: Container[str], **args: Any) -> EditResult:
    """Apply one operation to a copy and validate it before incrementing the version."""
    if op not in _ARGUMENTS:
        raise ValueError(f"Unknown edit operation: {op!r}")
    if args.keys() != _ARGUMENTS[op]:
        raise ValueError(f"{op} expects arguments: {', '.join(sorted(_ARGUMENTS[op]))}")

    document = score.model_dump()
    needs_resolve = needs_layout = False
    resolve_events: list[EventRef] = []
    layout_events: list[EventRef] = []
    previous_resolved: dict[EventRef, Resolved] = {}
    excluded_assets: dict[EventRef, list[str]] = {}

    if op == "add_track":
        track_input = args["track"]
        if isinstance(track_input, Track):
            track_input = track_input.model_dump()
        if not isinstance(track_input, dict) or not isinstance(track_input.get("events"), list):
            raise ValueError("track must be an object with an events list")
        track = Track.model_validate({
            **track_input, "events": [_event_input(event) for event in track_input["events"]],
        }).model_dump()
        document["tracks"].append(track)
        needs_resolve = needs_layout = True
        resolve_events = [(track["id"], event["id"]) for event in track["events"]]
        layout_events = resolve_events.copy()
    elif op == "delete_track":
        document["tracks"].remove(_track(document, args["track_id"]))
        needs_resolve = needs_layout = True
    elif op == "add_event":
        track = _track(document, args["track_id"])
        event = _event_input(args["event"])
        track["events"].append(event)
        needs_resolve = needs_layout = True
        resolve_events.append((track["id"], event["id"]))
        layout_events = _clear_resolved(track, event["id"], event["start_s"], previous_resolved)
    else:
        target = parse_edit_path(args["path"] if op == "set_param" else args["event_path"])
        if target.event_id is None:
            if op != "set_param":
                raise ValueError(f"{op} requires an event path")
            root = document["mix"] if target.track_id is None else _track(document, target.track_id)
            _set_field(root, target.fields, args["value"])
        else:
            track = _track(document, target.track_id)
            event = _event(track, target.event_id)
            ref = (track["id"], event["id"])
            affected_start = event["start_s"]
            if op != "set_param" and target.fields:
                raise ValueError(f"{op} requires a path ending at the event ID")

            if op == "set_param":
                old_source = event["source"]
                value = args["value"]
                if target.fields == ("start_s",):
                    value = _TIME.validate_python(value)
                    affected_start = min(affected_start, value)
                _set_field(event, target.fields, value)
                if target.fields == ("source",):
                    new_source = _SOURCE.validate_python(value).model_dump()
                    event["source"] = new_source
                    changed = {name for name in old_source.keys() | new_source.keys()
                               if old_source.get(name) != new_source.get(name)}
                    needs_resolve = bool(changed & _SOURCE_RESOLVE)
                    needs_layout = needs_resolve or bool(changed & _SOURCE_LAYOUT)
                elif target.fields[0] == "source":
                    needs_resolve = target.fields[-1] in _SOURCE_RESOLVE
                    needs_layout = needs_resolve or target.fields[-1] in _SOURCE_LAYOUT
                else:
                    needs_layout = target.fields[0] in _EVENT_LAYOUT
            elif op == "replace_asset":
                excluded_assets[ref] = _ASSET_REFS.validate_python(args["exclude"])
                needs_resolve = needs_layout = True
            elif op == "move_event":
                start_s = _TIME.validate_python(args["start_s"])
                duration = Decimal(str(event["end_s"])) - Decimal(str(event["start_s"]))
                event["start_s"] = start_s
                event["end_s"] = float(Decimal(str(start_s)) + duration)
                affected_start = min(affected_start, start_s)
                needs_layout = True
            elif op == "delete_event":
                track["events"].remove(event)
                needs_layout = True

            if needs_resolve:
                resolve_events.append(ref)
            if needs_layout:
                layout_events = _clear_resolved(track, ref[1], affected_start, previous_resolved)

    edited = validate_score(document, voice_registry=voice_registry)
    edited.meta.version += 1
    return EditResult(edited, needs_resolve, needs_layout, tuple(resolve_events), tuple(layout_events),
                      previous_resolved, excluded_assets, op, to_jsonable_python(args))


def render_edit(
    result: EditResult,
    *,
    actor: Actor = "user",
    reason: str = "",
    runs_root: Path = DEFAULT_RUNS_ROOT,
    render_version: Callable[[EditResult, Path], None] | None = None,
) -> Path:
    """Render to the next version directory, then append one UTF-8 JSONL record.

    T6 can supply a callback that consumes the edit flags, resolves and lays out
    as needed, then writes the version artifacts.
    """
    if actor not in ("user", "agent", "script") or not isinstance(reason, str):
        raise ValueError("actor must be user, agent or script and reason must be a string")
    meta = result.score.meta
    out_dir = version_dir(meta.id, meta.version, runs_root)
    record = {
        "from_version": meta.version - 1,
        "to_version": meta.version,
        "op": result.op,
        "args": result.args,
        "actor": actor,
        "reason": reason,
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        if render_version is None:
            render(result.score, out_dir)
        else:
            render_version(result, out_dir)
        record["timestamp"] = datetime.now(UTC).isoformat()
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with (out_dir.parent / "edits.jsonl").open("ab", buffering=0) as log:
            log.write(line.encode("utf-8"))
    except Exception:
        shutil.rmtree(out_dir)
        raise
    return out_dir
