"""Typer entry point for the ASMR generation pipeline (§6)."""

import csv
from datetime import datetime
import json
from pathlib import Path
import re
from subprocess import run
import sys
from time import perf_counter
from typing import Annotated

import typer
import yaml

from .analysis.qa import check_quality
from .config import load_config
from .pipeline import Pipeline, STAGES, whisper_voices
from .planner import PlannerError
from .run_paths import DEFAULT_RUNS_ROOT, version_dir
from .score.edit_ops import EditResult, apply_edit, render_edit
from .tools.whisper.cosyvoice_http import CosyVoiceHttpBackend

_CONFIG = load_config()
_META = _CONFIG["score"]["meta"]
_VERSION_DIR = re.compile(r"v([0-9]+)")
app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _value(value: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _latest_version(root: Path) -> Path:
    versions = [(int(match[1]), child) for child in root.iterdir()
                if (match := _VERSION_DIR.fullmatch(child.name))
                and all((child / name).is_file() for name in ("score.json", "qa_report.json", "run_log.json"))]
    if not versions:
        raise ValueError(f"No completed score version in {root}")
    return max(versions)[1]


def _show_result(path: Path) -> None:
    typer.echo(str(path))
    if not _json(path / "qa_report.json")["passed"]:
        typer.echo("Quality checks failed. See qa_report.json.", err=True)
        raise typer.Exit(1)


@app.command()
def generate(
    prompt: str, duration: float = _META["duration_s"], seed: int = _META["seed"],
    score_id: Annotated[str | None, typer.Option("--id")] = None,
) -> None:
    """Plan and generate one version from a prompt."""
    if score_id is not None and version_dir(score_id, _META["version"]).parent.exists():
        raise ValueError(f"Run ID {score_id!r} already exists")
    _show_result(Pipeline().generate(prompt, duration, seed, score_id=score_id))


@app.command("render")
def render_command(score_path: Path, out: Path | None = None) -> None:
    """Render a score from JSON, resolving events that have no resolved data."""
    pipeline = Pipeline()
    started = perf_counter()
    score, voices = pipeline.read_score(score_path, allow_new_voices=True)
    destination = out if out is not None else version_dir(score.meta.id, score.meta.version)
    pipeline.render(score, destination, voice_registry=voices, started=started)
    _show_result(destination)


@app.command()
def edit(
    run_dir: Path,
    op: Annotated[str, typer.Option()],
    path: str | None = None,
    value: str | None = None,
    event_path: str | None = None,
    exclude: str | None = None,
    start_s: float | None = None,
    track_id: str | None = None,
    event: str | None = None,
    track: str | None = None,
    actor: Annotated[str, typer.Option()] = "user",
    reason: str = "",
) -> None:
    """Apply one score edit to the latest version and render its successor."""
    if actor not in ("user", "agent", "script"):
        raise typer.BadParameter("Use user, agent or script.", param_hint="--actor")
    started = perf_counter()
    run_dir = run_dir.resolve()
    source_dir = _latest_version(run_dir)
    pipeline = Pipeline(runs_root=run_dir.parent)
    score, voices = pipeline.read_score(source_dir / "score.json")
    if score.meta.id != run_dir.name or source_dir.name != f"v{score.meta.version}":
        raise ValueError("Score ID and version must match the run directory.")
    args = {key: arg for key, arg in dict(path=path, value=value, event_path=event_path,
            exclude=exclude, start_s=start_s, track_id=track_id, event=event, track=track).items() if arg is not None}
    for key in ("value", "exclude", "event", "track"):
        if key in args:
            args[key] = _value(args[key])
    # Verify newly introduced whisper voice IDs on the selected backend.
    try:
        result = apply_edit(score, op, voice_registry=voices, **args)
    except ValueError as error:
        if not any(item["msg"].startswith("Value error, voice_id ") for item in getattr(error, "errors", lambda: [])()):
            raise
        voices.update(whisper_voices(pipeline.backend))
        result = apply_edit(score, op, voice_registry=voices, **args)

    def render_version(result: EditResult, destination: Path) -> None:
        pipeline.render(result.score, destination, voice_registry=voices, edit=result, started=started)

    dest = render_edit(result, actor=actor, reason=reason, runs_root=run_dir.parent, render_version=render_version)
    _show_result(dest)


@app.command()
def batch(prompts_path: Path) -> None:
    """Run the prompt set and record both passing and failing rows."""
    items = yaml.safe_load(prompts_path.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty YAML list of prompts")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = DEFAULT_RUNS_ROOT / f"_batch_{timestamp}"
    root.mkdir(parents=True)
    columns = ("id", "category", "requested_duration_s", "duration_s", "qa_passed", "run_dir",
               *(f"{stage}_s" for stage in STAGES), "api_calls", "error")
    failed = 0
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in items:
            row = dict(id=item["id"], category=item["category"], requested_duration_s=item["duration_s"])
            run_id = f"{item['id']}_{timestamp}"
            destination = version_dir(run_id, _META["version"])
            try:
                Pipeline().generate(item["prompt"], item["duration_s"], item.get("seed", _META["seed"]),
                                    score_id=run_id)
                row.update(duration_s=_json(destination / "score.json")["meta"]["duration_s"],
                           qa_passed=_json(destination / "qa_report.json")["passed"])
            except Exception as error:
                row.update(qa_passed=False, error=str(error))
            if (destination / "run_log.json").is_file():
                log = _json(destination / "run_log.json")
                row.update({f"{stage}_s": log["timings_s"].get(stage) for stage in STAGES})
                row.update(run_dir=str(destination), api_calls=log.get("api_calls", {}).get("total"))
            failed += not row["qa_passed"]
            writer.writerow(row)
            stream.flush()
            typer.echo(f"{row['id']}  {'PASS' if row['qa_passed'] else 'FAIL'}")
    typer.echo(str(root / "summary.csv"))
    if failed:
        raise typer.Exit(1)


@app.command()
def build_library() -> None:
    """Build the Freesound library using the project's ingestion script."""
    script = Path(__file__).resolve().parent.parent / "scripts" / "build_library.py"
    result = run([sys.executable, str(script)], check=False)
    if result.returncode:
        raise typer.Exit(result.returncode)


@app.command()
def qa(version: Path) -> None:
    """Recompute automatic checks on an existing version's WAVs."""
    score, _ = Pipeline().read_score(version / "score.json")
    report = check_quality(score, version)
    typer.echo(str(version / "qa_report.json"))
    if not report["passed"]:
        raise typer.Exit(1)


@app.command()
def voices() -> None:
    """List registered TTS voices."""
    typer.echo(json.dumps(CosyVoiceHttpBackend().health()["voices"], ensure_ascii=False))


if __name__ == "__main__":
    try:
        app()
    except (ValueError, OSError, PlannerError) as error:
        typer.echo(str(error), err=True)
        sys.exit(1)
