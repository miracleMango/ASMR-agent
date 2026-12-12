"""Place synthesized whispers on the score's absolute time axis (§3.3)."""

from collections.abc import Collection, Mapping, Set
from dataclasses import dataclass

from asmr_agent.config import load_config
from asmr_agent.score.edit_ops import EventRef
from asmr_agent.score.schema import Resolved, Score, TrackType, validate_score

_CONFIG = load_config()
_LAYOUT = _CONFIG["layout"]


@dataclass(frozen=True)
class WhisperAsset:
    key: str
    duration_s: float


def layout_whispers(
    score: Score, assets: Mapping[EventRef, WhisperAsset], affected: Set[EventRef],
    *, voice_registry: Collection[str],
) -> tuple[Score, list[str]]:
    """Reflow affected events and retain unaffected resolved intervals."""
    document = score.model_copy(deep=True)
    limit = min(score.meta.duration_s * _LAYOUT["max_duration_scale"],
                _CONFIG["score"]["meta"]["duration_s_range"][1])
    warnings = []
    removed_tracks = set()
    for track in document.tracks:
        if track.type != TrackType.WHISPER or not any((track.id, event.id) in affected for event in track.events):
            continue
        last_end = None
        dropped = False
        kept = []
        for event in sorted(track.events, key=lambda item: item.start_s):
            ref = (track.id, event.id)
            if ref in affected and not dropped:
                asset = assets[ref]
                start = event.start_s
                if last_end is not None:
                    start = max(start, last_end + _LAYOUT["whisper_gap_s"])
                end = start + asset.duration_s
                if end <= limit:
                    event.resolved = Resolved(asset_refs=[asset.key], start_s=start, end_s=end,
                                              duration_s=asset.duration_s)
                else:
                    dropped = True
            if dropped:
                warnings.append(f"Dropped whisper {track.id}/{event.id}: exceeds the layout duration cap.")
                continue
            if event.resolved is None:
                raise ValueError(f"Whisper {track.id}/{event.id} has no resolved interval")
            last_end = event.resolved.end_s
            document.meta.duration_s = max(document.meta.duration_s, last_end)
            kept.append(event)
        if kept:
            track.events = kept
        else:
            removed_tracks.add(track.id)
            warnings.append(f"Removed empty whisper track {track.id} and its ducking references.")

    document.tracks = [track for track in document.tracks if track.id not in removed_tracks]
    if not document.tracks:
        raise ValueError("Whisper layout left no renderable tracks. " + " ".join(warnings))
    if document.mix.ducking is not None:
        document.mix.ducking = [
            rule for rule in document.mix.ducking
            if rule.target not in removed_tracks and rule.by not in removed_tracks
        ]
    return validate_score(document.model_dump(), voice_registry=voice_registry), warnings
