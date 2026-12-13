"""Run with python -m asmr_agent.web.app from the project directory."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import re
import socket
from threading import RLock
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from pydantic import Field

from asmr_agent.analysis.features import load_librosa_features
from asmr_agent.config import load_config
from asmr_agent.feedback.attribution import ANCHOR_SUMMARY, Attributor, RuleAttributor
from asmr_agent.feedback.schema import Contract, FeedbackItem, TelemetryEvent, Version
from asmr_agent.feedback.store import FeedbackStore, records
from asmr_agent.pipeline import Pipeline
from asmr_agent.planner import Planner
from asmr_agent.run_paths import DEFAULT_RUNS_ROOT, version_dir
from asmr_agent.score.schema import ScoreId
from .blind_ab import blind_router
from .evolution import evolve

_CONFIG = load_config()
_WEB = _CONFIG["web"]
_META = _CONFIG["score"]["meta"]
_LOG = logging.getLogger(__name__)


class Generate(Contract):
    prompt: str = Field(min_length=1, pattern=r"\S")
    duration_s: float = Field(default=_META["duration_s"], ge=_META["duration_s_range"][0],
                              le=_META["duration_s_range"][1])
    seed: int = _META["seed"]


class SubmitFeedback(FeedbackItem):
    # The URL supplies these identifiers; clients can also send a complete FeedbackItem.
    score_id: ScoreId | None = None
    version: Version | None = None
    polarity: Literal["negative", "positive", "mixed"] = "mixed"


class TelemetryBatch(Contract):
    score_id: ScoreId
    events: list[TelemetryEvent] = Field(min_length=1)


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _complete(path: Path) -> bool:
    return all((path / name).is_file() for name in ("score.json", "mix.wav", "qa_report.json", "run_log.json"))


def _versions(run: Path) -> list[int]:
    if not run.is_dir():
        return []
    return sorted(int(path.name[1:]) for path in run.glob("v*")
                  if re.fullmatch(r"v[1-9][0-9]*", path.name) and _complete(path))


def _addresses():
    port = _WEB["port"]
    print(f"本机 http://127.0.0.1:{port}", flush=True)
    try:
        ips = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        for ip in sorted({address[4][0] for address in ips if not address[4][0].startswith("127.")}):
            print(f"局域网 http://{ip}:{port}", flush=True)
    except OSError:
        _LOG.warning("未能读取局域网地址，可通过 ipconfig 查看 Wi-Fi IPv4 地址")


def _radar(directory: Path) -> list[dict]:
    timeline = pd.read_parquet(directory / "param_timeline.parquet",
                               columns=["t_s", "track_id", "event_id", "azimuth_deg", "distance_m"])
    # T6 emits sample-aligned timestamps on the global hop grid.
    grid = timeline.t_s / _WEB["radar_step_s"]
    frames = timeline[np.isclose(grid, np.rint(grid), rtol=0)].copy()
    if frames.empty:
        return []
    active = pd.read_parquet(directory / "features.parquet", filters=[("feature", "==", "active"),
                             ("track_id", "!=", "__mix__")], columns=["t_s", "track_id", "value"])
    frames = frames.merge(active.rename(columns={"value": "active"}), on=["t_s", "track_id"])
    return frames.sort_values(["t_s", "track_id"]).to_dict("records")


def create_app(*, runs_root: Path = DEFAULT_RUNS_ROOT, pipeline_factory=Pipeline,
               attributor: Attributor | None = None, frontend_dist: Path | None = None) -> FastAPI:
    root = Path(runs_root)
    store = FeedbackStore(root)
    engine = attributor if attributor is not None else RuleAttributor()
    jobs = {}
    busy = set()
    lock = RLock()
    pool = ThreadPoolExecutor(max_workers=_WEB["job_workers"], thread_name_prefix="asmr")
    load_dotenv()

    @asynccontextmanager
    async def lifespan(app):
        # Resolve lazy analysis imports before the first listener starts a timed edit.
        load_librosa_features()
        _addresses()
        try:
            yield
        finally:
            pool.shutdown(wait=True)

    app = FastAPI(title="ASMRAgent", lifespan=lifespan)

    def completed(score_id: str, version: int) -> Path:
        path = version_dir(score_id, version, root)
        if not _complete(path):
            raise HTTPException(404, "找不到已完成的音频版本")
        return path

    def enqueue(work, score_id=None):
        job_id = uuid4().hex

        def update(status, message, **result):
            with lock:
                jobs[job_id] = dict(job_id=job_id, status=status, message=message, **result)

        def worker():
            try:
                result = work(update)
            except Exception as error:
                _LOG.exception("Job %s failed", job_id)
                with lock:
                    busy.discard(score_id)
                    update("error", f"任务失败（{type(error).__name__}），请查看服务器日志")
            else:
                with lock:
                    busy.discard(score_id)
                    update("done", "处理完成", **result)

        with lock:
            if score_id is not None:
                busy.add(score_id)
            update("queued", "等待处理")
            pool.submit(worker)
        return {"job_id": job_id}

    @app.get("/api/config")
    def config():
        return {"tags": _CONFIG["feedback"]["tags"], "themes": _WEB["themes"], "modes": _WEB["modes"],
                "tts_backend": os.getenv("WHISPER_BACKEND") or "cosyvoice_http"}

    @app.get("/api/runs")
    def runs():
        items = []
        for run in root.iterdir() if root.is_dir() else ():
            versions = _versions(run)
            if not versions:
                continue
            directory = run / f"v{versions[-1]}"
            meta = _json(directory / "score.json")["meta"]
            items.append({"score_id": run.name, "latest_version": versions[-1], "prompt": meta["prompt"],
                          "duration_s": meta["duration_s"],
                          "created_at": _json(run / f"v{versions[0]}" / "run_log.json")["created_at"]})
        return sorted(items, key=lambda item: item["created_at"], reverse=True)

    @app.post("/api/generate", status_code=202)
    def generate(body: Generate):
        def work(update):
            class JobPlanner(Planner):
                def plan(self, *args, **kwargs):
                    score = super().plan(*args, **kwargs)
                    update("rendering", "正在渲染音频")
                    return score

            update("planning", "正在规划乐谱")
            path = pipeline_factory(runs_root=root).generate(**body.model_dump(), planner_factory=JobPlanner)
            return {"score_id": path.parent.name, "version": int(path.name[1:])}

        return enqueue(work)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        with lock:
            if job_id not in jobs:
                raise HTTPException(404, "未知任务")
            return jobs[job_id]

    api_version = "/api/runs/{score_id}/versions/{version}"

    @app.get(api_version)
    def metadata(score_id: ScoreId, version: Version):
        path = completed(score_id, version)
        score = _json(path / "score.json")
        base = f"/api/runs/{score_id}/versions/{version}/audio"
        tracks = [{key: track.get(key, "") for key in ("id", "type", "label")} |
                  {"audio_url": f"{base}/stems/{track['id']}.wav"} for track in score["tracks"]]
        edits = []
        for row in records(path.parent / "edits.jsonl"):
            if row["to_version"] <= version:
                if row["op"] == "placebo_noop":
                    row = dict(row, op="attribution_plan")
                edits.append(row)
        return {"score": score, "tracks": tracks, "param_timeline": _radar(path),
                "radar_step_s": _WEB["radar_step_s"], "audio_url": f"{base}/mix.mp3",
                "audio": {"mp3": f"{base}/mix.mp3", "wav": f"{base}/mix.wav"},
                "feedback": [f for f in store.feedback(score_id) if f.version <= version], "edits": edits}

    @app.get(api_version + "/audio/{name:path}")
    def audio(score_id: ScoreId, version: Version, name: str):
        directory = completed(score_id, version)
        if name not in {"mix.wav", "mix.mp3"} and not re.fullmatch(r"stems/[a-z0-9_]+\.wav", name):
            raise HTTPException(404, "未知音频文件")
        path = directory / name
        if not path.is_file():
            raise HTTPException(404, "音频不存在")
        return FileResponse(path, media_type="audio/mpeg" if name.endswith(".mp3") else "audio/wav")

    @app.post(api_version + "/feedback")
    def feedback(score_id: ScoreId, version: Version, body: SubmitFeedback, response: Response):
        path = completed(score_id, version)
        if body.score_id not in (None, score_id) or body.version not in (None, version):
            raise HTTPException(422, "反馈与 URL 指定的版本不一致")
        if body.t_end is not None and body.t_end > _json(path / "score.json")["meta"]["duration_s"]:
            raise HTTPException(422, "标记超出音频时长")
        fields = dict(body.model_dump(), score_id=score_id, version=version)
        if "polarity" not in body.model_fields_set:
            if body.is_anchor:
                fields["polarity"] = "positive"
            elif body.soften_global or body.negative_tags:
                fields["polarity"] = "negative"
        item = FeedbackItem.model_validate(fields)
        synchronous = item.is_anchor
        with lock:
            if not synchronous and (score_id in busy or (path.parent / f"v{version + 1}").exists()):
                raise HTTPException(409, "该版本已有演化任务，请刷新版本")
            try:
                store.append_feedback(item)
            except FileExistsError as exc:
                raise HTTPException(409, str(exc)) from exc
            if synchronous:
                return {"feedback_id": item.feedback_id, "score_id": score_id, "version": version,
                        "summary": ANCHOR_SUMMARY}

            def work(update):
                update("rendering", "正在归因与演化音频")
                return evolve(item, path, pipeline_factory(runs_root=root), engine)

            response.status_code = 202
            return {"feedback_id": item.feedback_id, **enqueue(work, score_id)}

    @app.post("/api/telemetry")
    def telemetry(body: TelemetryBatch):
        for version in {event.version for event in body.events}:
            completed(body.score_id, version)
        store.append_telemetry(body.score_id, body.events)
        return {"recorded": len(body.events)}

    app.include_router(blind_router(root, completed))
    dist = Path(frontend_dist) if frontend_dist is not None else Path(_WEB["frontend_dist"])
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=_WEB["host"], port=_WEB["port"], proxy_headers=False)
