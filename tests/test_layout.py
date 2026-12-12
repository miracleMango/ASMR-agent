from copy import deepcopy

import pytest

from asmr_agent.score.layout import WhisperAsset, layout_whispers
from asmr_agent.score.schema import validate_score


def test_whispers_shift_and_extend(score_data, voices):
    track = score_data["tracks"][1]
    first, second = track["events"]
    first.update(start_s=90, end_s=100)
    second.update(start_s=110, end_s=118)
    score = validate_score(score_data, voice_registry=voices)
    assets = {(track["id"], first["id"]): WhisperAsset("first", 27),
              (track["id"], second["id"]): WhisperAsset("second", 10)}
    resolved, warnings = layout_whispers(score, assets, assets.keys(), voice_registry=voices)
    a, b = resolved.tracks[1].events
    assert (a.resolved.start_s, a.resolved.end_s) == (90, 117)
    assert b.resolved.start_s == pytest.approx(117.3)
    assert resolved.meta.duration_s == pytest.approx(127.3)
    assert score.meta.duration_s == 120
    assert not warnings


def test_drops_entire_tail_after_overflow(example_score, voices):
    track = example_score.tracks[1]
    assets = {(track.id, track.events[0].id): WhisperAsset("first", 4),
              (track.id, track.events[1].id): WhisperAsset("second", 100)}
    resolved, warnings = layout_whispers(example_score, assets, assets.keys(), voice_registry=voices)
    assert len(resolved.tracks[1].events) == 1
    assert resolved.meta.duration_s == example_score.meta.duration_s
    assert track.events[1].id in warnings[0]


def test_empty_track_and_ducking_rules_removed(score_data, voices):
    score = validate_score(score_data, voice_registry=voices)
    track = score.tracks[1]
    assets = {(track.id, event.id): WhisperAsset(event.id, 200) for event in track.events}
    resolved, warnings = layout_whispers(score, assets, assets.keys(), voice_registry=voices)
    assert track.id not in {track.id for track in resolved.tracks}
    assert resolved.mix.ducking == []
    assert any("Removed empty" in warning for warning in warnings)
    only_whisper = deepcopy(score_data)
    only_whisper["tracks"] = [score_data["tracks"][1]]
    only_whisper["mix"]["ducking"] = []
    score = validate_score(only_whisper, voice_registry=voices)
    with pytest.raises(ValueError, match="no renderable tracks"):
        layout_whispers(score, assets, assets.keys(), voice_registry=voices)
