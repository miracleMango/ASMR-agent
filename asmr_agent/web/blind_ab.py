"""Persist blind assignments and votes. Only the CSV export decodes choices."""

from contextlib import contextmanager
import csv
from datetime import UTC, datetime
from io import StringIO
from ipaddress import ip_address
from pathlib import Path
import secrets
import sqlite3
from typing import Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import Field

from asmr_agent.feedback.schema import Contract, Version
from asmr_agent.score.schema import ScoreId


class Sample(Contract):
    score_id: ScoreId
    version: Version
    condition: str = ""


class NewSession(Contract):
    pairs: list[tuple[Sample, Sample]] = Field(min_length=1)


class Vote(Contract):
    session_id: str
    trial: int = Field(ge=1)
    participant_id: str = Field(min_length=1)
    choice: Literal["A", "B", "tie"]
    reason: str = ""


def blind_router(root: Path, version_path: Callable[[str, int], Path]) -> APIRouter:
    router = APIRouter(prefix="/api/blind_ab")

    @contextmanager
    def database():
        root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(root / "blind_ab.sqlite3")
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS trials (
                    session_id TEXT, trial INTEGER, side TEXT, score_id TEXT, version INTEGER,
                    condition TEXT, PRIMARY KEY(session_id, trial, side))""")
                db.execute("""CREATE TABLE IF NOT EXISTS votes (
                    session_id TEXT, trial INTEGER, participant_id TEXT, choice TEXT, reason TEXT,
                    created_at TEXT, PRIMARY KEY(session_id, trial, participant_id))""")
                yield db
        finally:
            db.close()

    def public_session(session_id, count):
        base = f"/api/blind_ab/sessions/{session_id}"
        return {"session_id": session_id, "trials": [
            {"trial": trial, "audio": {side: f"{base}/{trial}/audio/{side}" for side in ("A", "B")}}
            for trial in range(1, count + 1)]}

    @router.post("/sessions", status_code=201)
    def create_session(body: NewSession):
        session_id = uuid4().hex
        rows = []
        for trial, pair in enumerate(body.pairs, start=1):
            assigned = pair if secrets.randbits(1) else reversed(pair)
            for side, sample in zip(("A", "B"), assigned, strict=True):
                version_path(sample.score_id, sample.version)
                rows.append((session_id, trial, side, sample.score_id, sample.version, sample.condition))
        with database() as db:
            db.executemany("INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?)", rows)
        return public_session(session_id, len(body.pairs))

    @router.get("/sessions")
    def sessions(session_id: str | None = None):
        with database() as db:
            rows = db.execute("""SELECT session_id, MAX(trial) FROM trials
                WHERE (? IS NULL OR session_id = ?) GROUP BY session_id""", (session_id, session_id)).fetchall()
        items = [public_session(*row) for row in rows]
        if session_id is None:
            return items
        if not items:
            raise HTTPException(404, "未知试听任务")
        return items[0]

    @router.get("/sessions/{session_id}/{trial}/audio/{side}")
    def audio(session_id: str, trial: int, side: Literal["A", "B"]):
        with database() as db:
            row = db.execute("SELECT score_id, version FROM trials WHERE session_id=? AND trial=? AND side=?",
                             (session_id, trial, side)).fetchone()
        if row is None:
            raise HTTPException(404, "未知试听样本")
        path = version_path(*row) / "mix.wav"
        return FileResponse(path, media_type="audio/wav")

    @router.post("/vote")
    def vote(body: Vote):
        with database() as db:
            key = (body.session_id, body.trial, body.participant_id)
            if not db.execute("SELECT 1 FROM trials WHERE session_id=? AND trial=?", key[:2]).fetchone():
                raise HTTPException(404, "未知试听任务")
            db.execute("INSERT OR IGNORE INTO votes VALUES (?, ?, ?, ?, ?, ?)",
                       (*key, body.choice, body.reason, datetime.now(UTC).isoformat()))
            saved = db.execute("""SELECT choice, reason FROM votes
                WHERE session_id=? AND trial=? AND participant_id=?""", key).fetchone()
            if tuple(saved) != (body.choice, body.reason):
                raise HTTPException(409, "该参与者已完成本轮投票")
        return {"recorded": True}

    @router.get("/export.csv")
    def export(request: Request):
        # Study participants access the service over Wi-Fi. Decode on the host only.
        try:
            local = request.client and ip_address(request.client.host).is_loopback
        except ValueError:
            local = False
        if not local:
            raise HTTPException(403, "请在服务主机上导出研究数据")
        with database() as db:
            cursor = db.execute("""SELECT v.*, a.score_id AS a_score_id, a.version AS a_version,
                a.condition AS a_condition, b.score_id AS b_score_id, b.version AS b_version,
                b.condition AS b_condition FROM votes v
                JOIN trials a USING(session_id, trial) JOIN trials b USING(session_id, trial)
                WHERE a.side='A' AND b.side='B' ORDER BY v.created_at""")
            buf = StringIO(newline="")
            writer = csv.writer(buf)
            writer.writerow([column[0] for column in cursor.description])
            for row in cursor:
                writer.writerow(["'" + val if isinstance(val, str) and val.lstrip().startswith(
                    ("=", "+", "-", "@")) else val for val in row])
        return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="blind_ab.csv"', "Cache-Control": "no-store"})

    return router
