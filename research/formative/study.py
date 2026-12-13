"""Shared paths, sampling contract and anonymous corpus storage."""
from contextlib import contextmanager
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import hmac
import json
from pathlib import Path
import re
import secrets
import sqlite3
import unicodedata

from dotenv import dotenv_values
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
F = CONFIG["formative"]
TIMESTAMP = re.compile(F["timestamp_regex"])


def credentials():
    return dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def scrub(text):
    """First pass in memory. Free text additionally passes a local privacy review."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    for pattern in (
        r"(?:https?://|www\.)\S+",
        r"[\w.+-]+@[\w.-]+\.\w+",
        r"(?:[@＠][\w.-]+|(?:UC|UCP)[\w-]{20,})",
        r"\b(?:[\w-]+\.)+[a-zA-Z]{2,}(?:/\S*)?",
        r"(?<!\w)\+?\d[\d ()-]{5,}\d(?!\w)",
    ):
        text = re.sub(pattern, "[…]", text, flags=re.IGNORECASE)
    return " ".join(text.split())


@contextmanager
def corpus(source=None, data=DATA):
    path = data / "corpus.sqlite"
    if not source and not path.exists():
        raise ValueError("尚无评论库。请先采集或导入已脱敏的公开样本。")
    data.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        with db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS videos (alias TEXT PRIMARY KEY, category TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS comments (
                    video TEXT NOT NULL REFERENCES videos(alias), position INTEGER NOT NULL,
                    text TEXT NOT NULL, likes INTEGER NOT NULL, timestamped INTEGER NOT NULL,
                    PRIMARY KEY(video, position));
            """)
            if source:
                db.execute("INSERT OR IGNORE INTO settings VALUES ('source', ?)", (source,))
                saved = db.execute("SELECT value FROM settings WHERE key='source'").fetchone()[0]
                if saved != source:
                    raise ValueError("现有语料来自另一来源。请先单独归档 data 目录。")
                db.execute("INSERT OR IGNORE INTO settings VALUES ('salt', ?)", (secrets.token_hex(),))
        yield db
    finally:
        db.close()


def video_alias(db, source_id):
    secret = db.execute("SELECT value FROM settings WHERE key='salt'").fetchone()[0]
    return hmac.new(bytes.fromhex(secret), source_id.encode(), sha256).hexdigest()[:24]


def save_video(db, alias, category, rows):
    """Insert into the caller's transaction."""
    db.execute("INSERT INTO videos VALUES (?,?)", (alias, category))
    db.executemany("INSERT INTO comments VALUES (?,?,?,?,?)", (
        (alias, pos, row["text"], row["likes"], row["timestamped"])
        for pos, row in enumerate(rows)
    ))


def read_sample():
    with corpus() as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute("""
            SELECT alias, category, position, text, likes, timestamped FROM comments
            JOIN videos ON alias=video ORDER BY category, alias, position""")]
        settings = dict(db.execute("SELECT key,value FROM settings WHERE key != 'salt'"))
    return validate_sample(rows), settings


def validate_sample(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["category"]][row["alias"]] += 1
    min_rows, max_rows = F["corpus_size_range"]
    min_videos, max_videos = F["videos_per_category_range"]
    min_comments, max_comments = F["comments_per_video_range"]
    if (set(counts) != set(F["scenes"]) or not min_rows <= len(rows) <= max_rows
            or any(not min_videos <= len(videos) <= max_videos for videos in counts.values())
            or any(not min_comments <= n <= max_comments for videos in counts.values() for n in videos.values())):
        raise ValueError("语料未达到规格 §2.1 的类别、视频配额或评论数，无法发布实证统计。")
    return rows


def csv_safe(value):
    """Neutralize spreadsheet formulas when exporting untrusted comment text."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
