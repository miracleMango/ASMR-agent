import pandas as pd
import pytest

from asmr_agent.feedback.attribution import RuleAttributor
from asmr_agent.feedback.schema import FeedbackItem
from asmr_agent.score.edit_ops import apply_edit
from asmr_agent.score.schema import Resolved


@pytest.fixture
def context(tmp_path, example_score, voices):
    features, timeline = [], []
    # The quietest event is the sharpest. A louder inactive track and an out-of-window
    # frame must never win. Track features and resolved event IDs are joined by timestamp.
    for t in (8., 9., 22., 22.05, 23.):
        for track, event, hf, rms, distance in [
            ("tr_page", "t1", .8, -20, .5), ("wh_main", "w1", .3, -11, .15),
            ("amb_rain", "a1", .95, -8, 2.), ("__mix__", None, .99, -2, 1.)]:
            active = track != "amb_rain" or t < 20
            if track == "wh_main" and t > 20:
                event = "w2"
            for metric, value in [("active", float(active)), ("rms_db", rms), ("hf_ratio", hf)]:
                features.append((t, track, metric, value))
            if event:
                timeline.append((t, track, event, distance))
    pd.DataFrame(features, columns=["t_s", "track_id", "feature", "value"]).to_parquet(
        tmp_path / "features.parquet")
    pd.DataFrame(timeline, columns=["t_s", "track_id", "event_id", "distance_m"]).to_parquet(
        tmp_path / "param_timeline.parquet")
    event = example_score.tracks[-1].events[0]
    event.resolved = Resolved(asset_refs=["a", "b", "a"], start_s=22, end_s=40, duration_s=18)

    def run(tags, **overrides):
        data = dict(score_id=example_score.meta.id, version=1, mode="full", t_start=22,
                    t_end=23, tags=tags, polarity="negative")
        plan = RuleAttributor().attribute(FeedbackItem(**(data | overrides)), example_score, tmp_path)
        score = example_score
        for edit in plan.edits:
            score = apply_edit(score, edit.op, voice_registry=voices, **edit.args).score
        return plan, score

    return example_score, run


def test_harsh(context):
    score, run = context
    plan, edited = run(["harsh"])
    assert len(plan.edits) == 2
    assert {e.target_track_id for e in plan.edits} == {"tr_page"}
    eq = edited.tracks[-1].params.eq
    assert (eq.lowpass_hz, eq.high_shelf_db) == (8000, -2)
    score.tracks[-1].params.eq.lowpass_hz = 3500
    assert run(["harsh"])[1].tracks[-1].params.eq.lowpass_hz == 3000
    score.tracks[-1].params.eq.lowpass_hz = None
    assert run(["harsh"])[1].tracks[-1].params.eq.lowpass_hz == 8000


def test_loud_close_and_bounds(context):
    score, run = context
    event = score.tracks[1].events[1]
    event.gain_db = -29
    event.spatial.distance_m = .45
    plan, edited = run(["too_loud", "too_close"])
    assert [e.target_event_id for e in plan.edits] == ["w2", "w2"]
    event = edited.tracks[1].events[1]
    assert (event.gain_db, event.spatial.distance_m) == (-30, .6)


def test_trigger_and_replacement(context):
    score, run = context
    event = score.tracks[-1].events[0]
    event.source.density_hz = .2
    plan, edited = run(["too_dense", "dislike_sound"])
    assert edited.tracks[-1].events[0].source.density_hz == .15
    assert plan.edits[-1].op == "replace_asset"
    assert plan.edits[-1].args == {"event_path": "tr_page.events[t1]", "exclude": ["a", "b"]}


def test_space(context):
    _, run = context
    plan, edited = run(["unnatural_space"])
    assert plan.edits[0].target_track_id == "wh_main"
    assert abs(edited.tracks[1].events[1].spatial.azimuth_deg) < 60


@pytest.mark.parametrize("tag", ["soothing", "tingles", "great_space"])
def test_anchor(context, tag):
    _, run = context
    assert run([tag], polarity="positive")[0].edits == []


def test_no_active_event(context):
    _, run = context
    assert run(["harsh"], t_start=90, t_end=91)[0].edits == []


@pytest.mark.parametrize("fields", [{"overall_rating": 4, "polarity": "mixed"}, {"polarity": "negative"}])
def test_global_softening(context, fields):
    _, run = context
    plan, _ = run([], mode="global_only", comment="听着不舒服", **fields)
    edit, = plan.edits
    assert edit.args == {"path": "wh_main.params.gain_db", "value": -2}
    assert edit.target_event_id is None


def test_global_keywords_and_explicit_tag_precedence(context):
    _, run = context
    plan, _ = run([], mode="global_only", comment="有点尖", t_start=None, t_end=None)
    # The ambience track is harshest outside the localized test window.
    assert {edit.target_track_id for edit in plan.edits} == {"amb_rain"}
    plan, _ = run(["too_loud"], mode="global_only", comment="有点尖", t_start=None, t_end=None)
    assert len(plan.edits) == 1 and plan.edits[0].args["path"].endswith("gain_db")
    assert run([], mode="global_only", polarity="mixed", overall_rating=5)[0].edits == []


def test_composed_motion_edits(context):
    score, run = context
    from asmr_agent.score.schema import Keyframe

    spatial = score.tracks[1].events[1].spatial
    spatial.motion = [Keyframe(t=0, az=150, dist=.14), Keyframe(t=1, az=-120, dist=.4)]
    _, updated = run(["too_close", "unnatural_space"])
    motion = updated.tracks[1].events[1].spatial.motion
    assert [f.az for f in motion] == [60, -60]
    assert [f.dist for f in motion] == pytest.approx([.224, .6])
    assert spatial.motion[0].az == 150
