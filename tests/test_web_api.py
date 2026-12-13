import asyncio
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient
import httpx
import pytest

from asmr_agent.cache import Cache
from asmr_agent.config import load_config
from asmr_agent.feedback.store import records
from asmr_agent.pipeline import Pipeline
from asmr_agent.score.schema import validate_score
from asmr_agent.web.app import create_app


def poll(client, job_id):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "error"}:
            return job
        sleep(.025)
    pytest.fail("Job did not finish")


@pytest.fixture
def listening(tmp_path, score_data, voices, asset_library, sofa_path, request):
    root = tmp_path / "runs"
    def pipeline(**kwargs):
        def offline():
            pytest.fail("Unexpected remote TTS call")
        return Pipeline(cache=Cache(tmp_path / "cache"), library=asset_library, backend_factory=offline,
                        hrtf_path=sofa_path, **kwargs)

    score_data["meta"].update(id="demo", duration_s=20)
    trigger = score_data["tracks"][-1]
    score_data["tracks"] = score_data["tracks"][:1]
    if getattr(request, "param", None) == "with_trigger":
        trigger["events"][0].update(start_s=0, end_s=20)
        score_data["tracks"].append(trigger)
    event = score_data["tracks"][0]["events"][0]
    event.update(end_s=20, source={"mode": "procedural", "query": "soft rain", "procedural_type": "rain"})
    score_data["mix"]["ducking"] = []
    score = validate_score(score_data, voice_registry=voices)
    pipeline(runs_root=root).render(score, root / "demo/v1", voice_registry=voices)
    dist = tmp_path / "frontend/dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<title>Studio</title>", encoding="utf-8")
    app = create_app(runs_root=root, pipeline_factory=pipeline, frontend_dist=dist)
    with TestClient(app) as client:
        yield root, app, client


def test_catalog_radar_history_range_and_telemetry(listening):
    root, _, client = listening
    v1 = "/api/runs/demo/versions/1"
    assert "Studio" in client.get("/").text
    assert client.get("/api/config").json()["tags"] == load_config()["feedback"]["tags"]
    assert client.get("/api/runs").json()[0]["latest_version"] == 1
    metadata = client.get(v1).json()
    radar = metadata["param_timeline"]
    assert len(radar) == 200
    assert [frame["t_s"] for frame in radar] == pytest.approx([i / 10 for i in range(200)])
    assert {frame["active"] for frame in radar} <= {0, 1}
    for name in ("mix.wav", "mix.mp3", "stems/amb_rain.wav"):
        sample = client.get(v1 + "/audio/" + name, headers={"Range": "bytes=0-1023"})
        file = root / "demo/v1" / name
        assert sample.status_code == 206
        assert sample.headers["accept-ranges"] == "bytes"
        assert sample.headers["content-range"] == f"bytes 0-1023/{file.stat().st_size}"
        assert sample.content == file.read_bytes()[:1024]
    assert client.get(v1 + "/audio/score.json").status_code == 404
    assert client.get(v1 + "/audio/mix.wav", headers={"Range": "bytes=999999999-"}).status_code == 416
    body = dict(tags=["tingles"], polarity="positive", t_start=1, t_end=2)
    assert client.post(v1 + "/feedback", json=dict(body, t_end=21)).status_code == 422
    assert client.post(v1 + "/feedback", json=dict(body, score_id="wrong")).status_code == 422
    assert client.post(v1 + "/feedback", json=body).json()["version"] == 1
    high = client.post(v1 + "/feedback", json={"mode": "global_only", "overall_rating": 6})
    assert high.status_code == 200 and high.json()["version"] == 1
    assert len(client.get(v1).json()["feedback"]) == 2 and not (root / "demo/v2").exists()
    event = dict(event_type="quick_mark", t_audio_s=2, wall_ms=99, version=1)
    assert client.post("/api/telemetry", json=dict(score_id="demo", events=[event])).json() == {"recorded": 1}
    assert records(root / "demo/telemetry.jsonl")[0]["wall_ms"] == 99


@pytest.mark.parametrize("mode", ["full", "placebo", "global_only"])
def test_real_evolution(listening, mode):
    root, _, client = listening
    v1 = root / "demo/v1"
    v2 = root / "demo/v2"
    body = dict(mode=mode, comment="太尖了") if mode == "global_only" else dict(
        mode=mode, t_start=4, t_end=6, tags=["harsh"], polarity="negative")
    url = "/api/runs/demo/versions/1/feedback"
    started = monotonic()
    submission = client.post(url, json=body)
    assert submission.status_code == 202
    assert client.post(url, json=body).status_code == 409
    result = poll(client, submission.json()["job_id"])
    elapsed = monotonic() - started
    assert result["status"] == "done" and result["version"] == 2
    assert elapsed < load_config()["qa"]["parameter_edit_max_s"]
    print(f"{mode} feedback -> v2: {elapsed:.3f} s")
    log = records(root / "demo/edits.jsonl")
    assert len(log) == 1 and log[0]["args"]["feedback_id"] == submission.json()["feedback_id"]
    assert len(log[0]["args"]["edits"]) == 2
    assert json.loads((v2 / "score.json").read_bytes())["meta"]["version"] == 2
    run_log = json.loads((v2 / "run_log.json").read_bytes())
    assert run_log["api_calls"]["total"] == 0
    if mode == "placebo":
        assert run_log["status"] == log[0]["op"] == "placebo_noop"
        for audio in ["mix.wav", "mix.mp3", "stems/amb_rain.wav"]:
            assert hashlib.sha256((v1 / audio).read_bytes()).digest() == hashlib.sha256((v2 / audio).read_bytes()).digest()
        assert "placebo_noop" not in client.get("/api/runs/demo/versions/2").text
    else:
        assert (v1 / "mix.wav").read_bytes() != (v2 / "mix.wav").read_bytes()
        eq = json.loads((v2 / "score.json").read_bytes())["tracks"][0]["params"]["eq"]
        assert eq["lowpass_hz"] == 7200 and eq["high_shelf_db"] == -2


@pytest.mark.parametrize("listening", ["with_trigger"], indirect=True)
def test_global_low_rating_produces_softer_track(listening):
    root, _, client = listening
    url = "/api/runs/demo/versions/1/feedback"
    response = client.post(url, json={"mode": "global_only", "overall_rating": 4})
    assert response.status_code == 202 and poll(client, response.json()["job_id"])["version"] == 2
    for version, gain in [(1, -6), (2, -8)]:
        score = json.loads((root / f"demo/v{version}/score.json").read_bytes())
        assert score["tracks"][1]["params"]["gain_db"] == gain
    assert records(root / "demo/feedback.jsonl")[0]["polarity"] == "negative"


def test_blind_sessions_persist_and_decode_only_in_host_export(listening):
    root, app, client = listening
    a = {"score_id": "demo", "version": 1, "condition": "baseline"}
    job = client.post("/api/runs/demo/versions/1/feedback",
                      json=dict(t_start=2, t_end=4, polarity="negative", tags=["harsh"])).json()
    assert poll(client, job["job_id"])["version"] == 2
    b = dict(a, version=2, condition="candidate")
    response = client.post("/api/blind_ab/sessions", json={"pairs": [[a, b], [b, a]]})
    assert response.status_code == 201
    assert all(s not in response.text for s in ("baseline", "candidate", "demo", "version"))
    session = response.json()
    sid = session["session_id"]
    assert client.get("/api/blind_ab/sessions", params={"session_id": sid}).json() == session
    audio = client.get(session["trials"][0]["audio"]["A"], headers={"Range": "bytes=0-1023"})
    assert audio.status_code == 206 and len(audio.content) == 1024
    body = dict(session_id=sid, trial=1, choice="A", participant_id="P01", reason="柔和,自然")
    for _ in range(2):
        assert client.post("/api/blind_ab/vote", json=body).status_code == 200
    assert client.post("/api/blind_ab/vote", json=dict(body, choice="B")).status_code == 409

    async def export_after_restart(peer):
        transport = httpx.ASGITransport(app=create_app(runs_root=root), client=(peer, 1234))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as host:
            return await host.get("/api/blind_ab/export.csv", headers={"X-Forwarded-For": "127.0.0.1"})

    assert asyncio.run(export_after_restart("192.168.1.20")).status_code == 403
    exported = asyncio.run(export_after_restart("127.0.0.1"))
    assert exported.status_code == 200
    row, = csv.DictReader(StringIO(exported.content.decode("utf-8-sig")))
    assert {row["a_condition"], row["b_condition"]} == {"baseline", "candidate"}
    expected = root / "demo" / ("v" + row["a_version"]) / "mix.wav"
    assert audio.content == expected.read_bytes()[:1024]
    assert (row["choice"], row["reason"], row["participant_id"]) == ("A", "柔和,自然", "P01")


def test_async_generation_and_job_errors(tmp_path):
    started, release = Event(), Event()

    class OfflinePipeline:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompt, **kwargs):
            started.set()
            assert release.wait(5)
            if prompt == "fail":
                raise ValueError("fixture failure")
            return Path("demo/v1")

    with TestClient(create_app(runs_root=tmp_path, pipeline_factory=OfflinePipeline)) as client:
        response = client.post("/api/generate", json={"prompt": "雨夜", "duration_s": 20, "seed": 1})
        assert response.status_code == 202 and started.wait(2)
        job = response.json()["job_id"]
        assert client.get(f"/api/jobs/{job}").json()["status"] == "planning"
        release.set()
        assert poll(client, job)["score_id"] == "demo"
        job = client.post("/api/generate", json={"prompt": "fail"}).json()["job_id"]
        assert poll(client, job)["status"] == "error"
        assert client.get("/api/jobs/no_such_job").status_code == 404
