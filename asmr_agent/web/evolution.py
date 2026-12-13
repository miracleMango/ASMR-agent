"""Apply all actions for a feedback item in a single versioned render."""

from datetime import UTC, datetime
import json
from pathlib import Path
import shutil
from time import sleep

from asmr_agent.config import load_config
from asmr_agent.feedback.attribution import Attributor
from asmr_agent.feedback.schema import FeedbackItem
from asmr_agent.pipeline import Pipeline
from asmr_agent.score.edit_ops import EditResult, apply_edit, render_edit


def evolve(item: FeedbackItem, source: Path, pipeline: Pipeline, attributor: Attributor) -> dict:
    score, voices = pipeline.read_score(source / "score.json")
    if (score.meta.id, score.meta.version) != (item.score_id, item.version):
        raise ValueError("乐谱与反馈版本不匹配")
    plan = attributor.attribute(item, score, source)
    response = {"score_id": item.score_id, "version": item.version, "summary": plan.summary}
    placebo = item.mode == "placebo"
    if not placebo and not plan.edits:
        return response

    current = score.model_copy(deep=True)
    resolve, layout, previous, excludes = set(), set(), {}, {}
    needs_resolve = needs_layout = False
    if not placebo:
        for edit in plan.edits:
            result = apply_edit(current, edit.op, voice_registry=voices, **edit.args)
            current = result.score
            current.meta.version = item.version
            needs_resolve |= result.needs_resolve
            needs_layout |= result.needs_layout
            resolve.update(result.resolve_events)
            layout.update(result.layout_events)
            previous.update(result.previous_resolved)
            excludes.update(result.excluded_assets)
    current.meta.version += 1
    operation = "placebo_noop" if placebo else "attribution_plan"
    batch = EditResult(current, needs_resolve, needs_layout, tuple(sorted(resolve)), tuple(sorted(layout)),
                       previous, excludes, operation, plan.model_dump(mode="json"))

    def render_version(edit, destination):
        if not placebo:
            pipeline.render(edit.score, destination, voice_registry=voices, edit=edit)
            return
        sleep(load_config()["feedback"]["placebo_delay_s"])
        # Copy the completed artifacts; publish the updated run log last.
        for path in source.iterdir():
            if path.name in {"score.json", "run_log.json"}:
                continue
            if path.is_dir():
                shutil.copytree(path, destination / path.name)
            else:
                shutil.copyfile(path, destination / path.name)
        (destination / "score.json").write_text(current.model_dump_json(indent=2), encoding="utf-8")
        log = json.loads((source / "run_log.json").read_bytes())
        log.update(version=current.meta.version, created_at=datetime.now(UTC).isoformat(),
                   feedback_id=item.feedback_id, status=operation, planner=None,
                   api_calls={"planner": 0, "tts": 0, "total": 0}, timings_s={})
        marker = destination / "run_log.tmp"
        marker.write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")
        marker.replace(destination / "run_log.json")

    render_edit(batch, actor="agent", reason=plan.summary, runs_root=pipeline.runs_root,
                render_version=render_version)
    return dict(response, version=current.meta.version)
