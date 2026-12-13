"""Collect public top-level comments, or import an anonymized public export."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
import re
import sys
import time

import httpx

from study import F, TIMESTAMP, corpus, credentials, save_video, scrub, validate_sample, video_alias


class CommentsUnavailable(Exception):
    pass


class YouTube:
    def __init__(self, client):
        self.client = client
        self.last_request = 0.0

    def get(self, method, **params):
        time.sleep(max(0, F["request_interval_s"] - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        try:
            response = self.client.get(method, params=params)
        except httpx.RequestError:
            raise ValueError("YouTube 网络请求失败，已停止。已提交的视频可用于续采。") from None
        if response.is_error:
            try:
                reasons = {e["reason"] for e in response.json()["error"]["errors"]}
            except (KeyError, TypeError, ValueError):
                reasons = set()
            if method == "commentThreads" and reasons & {"commentsDisabled", "videoNotFound"}:
                raise CommentsUnavailable
            raise ValueError(f"YouTube HTTP {response.status_code}，请检查密钥、配额或限流状态。")
        return response.json()

    def candidates(self, query, title_pattern):
        page = {}
        while True:
            result = self.get(
                "search", part="snippet", type="video", q=query, order="viewCount",
                maxResults=F["search_page_size"], fields="nextPageToken,items(id/videoId,snippet/title)",
                **page,
            )
            ids = [item["id"]["videoId"] for item in result["items"]
                   if re.search(title_pattern, item["snippet"]["title"], re.I)]
            if ids:
                details = self.get(
                    "videos", part="status,contentDetails", id=",".join(ids),
                    fields="items(id,status/privacyStatus,contentDetails(contentRating,regionRestriction))",
                )
                allowed = {v["id"] for v in details["items"]
                           if v["status"]["privacyStatus"] == "public"
                           and not v["contentDetails"].get("regionRestriction")
                           and not v["contentDetails"].get("contentRating", {}).get("ytRating")}
                yield from (i for i in ids if i in allowed)
            if not result.get("nextPageToken"):
                return
            page = {"pageToken": result["nextPageToken"]}

    def comments(self, video):
        rows = []
        seen = set()
        page = {}
        while len(rows) < F["comments_per_video"]:
            result = self.get(
                "commentThreads", part="snippet", videoId=video, order="relevance",
                textFormat="plainText", maxResults=F["youtube_page_size"],
                fields="nextPageToken,items(snippet/topLevelComment(id,snippet(textDisplay,likeCount)))",
                **page,
            )
            for item in result["items"]:
                comment = item["snippet"]["topLevelComment"]
                if comment["id"] in seen:
                    continue
                seen.add(comment["id"])  # Only in memory, for pagination overlap.
                snippet = comment["snippet"]
                raw = snippet["textDisplay"]
                rows.append(dict(text=scrub(raw), likes=snippet["likeCount"],
                                 timestamped=bool(TIMESTAMP.search(raw))))
                if len(rows) == F["comments_per_video"]:
                    break
            if not result.get("nextPageToken"):
                break
            page = {"pageToken": result["nextPageToken"]}
        return rows


def review(rows):
    """Only render to an interactive local terminal. Commit after privacy review."""
    size = F["review_page_size"]
    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        for i, row in enumerate(batch, 1):
            print(f"{i:>2}  {row['text']}")
        while True:
            choice = input("请检查姓名、昵称、自述身份、地址和联系方式。输入行号改写，或 ok 确认整页已脱敏：").strip()
            if choice.casefold() == "ok":
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(batch):
                row = batch[int(choice) - 1]
                row["text"] = scrub(input("输入匿名化文本（可留空，仍计入分母）："))
                print(row["text"])
    return rows


def collect(db, api):
    counts = Counter(dict(db.execute("SELECT category, COUNT(*) FROM videos GROUP BY category")))
    seen = {v for (v,) in db.execute("SELECT alias FROM videos")}
    for category, queries in F["scenes"].items():
        if counts[category] >= F["videos_per_category"]:
            continue
        ranked = [api.candidates(query, pattern) for query, pattern in queries]
        for candidates in zip_longest(*ranked):
            for video in filter(None, candidates):
                alias = video_alias(db, video)
                if alias in seen:
                    continue
                seen.add(alias)
                try:
                    rows = api.comments(video)
                except CommentsUnavailable:
                    continue
                if len(rows) < F["comments_per_video"]:
                    continue
                with db:
                    save_video(db, alias, category, review(rows))
                counts[category] += 1
                print(f"{category} 已完成 {counts[category]} 个视频")
                if counts[category] >= F["videos_per_category"]:
                    break
            if counts[category] >= F["videos_per_category"]:
                break
        if counts[category] < F["videos_per_category"]:
            raise ValueError(f"{category} 合格视频不足，保留进度。")


def import_public_export(path, db):
    # The operator has confirmed all text has already been de-identified.
    groups = defaultdict(list)
    flat = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"video_group", "category", "text", "likes"} <= set(reader.fieldnames or ()):
            raise ValueError("导入 CSV 缺少 video_group、category、text 或 likes。")
        for row in reader:
            if not row["video_group"].strip():
                raise ValueError("缺少视频分组。")
            alias = video_alias(db, row["video_group"])
            flat.append(dict(alias=alias, category=row["category"]))
            likes = int(row["likes"])
            if likes < 0:
                raise ValueError("点赞数必须非负。")
            groups[row["category"], alias].append(dict(
                text=scrub(row["text"]), likes=likes, timestamped=bool(TIMESTAMP.search(row["text"])),
            ))
    validate_sample(flat)
    if len({a for _, a in groups}) != len(groups):
        raise ValueError("同一视频不能跨类别重复入样。")
    prior_groups = set(db.execute("SELECT category,alias FROM videos"))
    if prior_groups and prior_groups != set(groups):
        raise ValueError("导出样本的视频构成已变化，请先归档原 data。")
    for (category, alias), rows in groups.items():
        existing = db.execute("SELECT category FROM videos WHERE alias=?", (alias,)).fetchone()
        if existing:
            prior = db.execute(
                "SELECT text,likes,timestamped FROM comments WHERE video=? ORDER BY position", (alias,)
            ).fetchall()
            if existing != (category,) or prior != [(r["text"], r["likes"], r["timestamped"]) for r in rows]:
                raise ValueError("导出样本已变化。请为新样本使用独立的 data 目录。")
        else:
            save_video(db, alias, category, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-anonymized-csv", type=Path,
                        help="已确认来源公开、采样符合 §2.1 且正文已脱敏的本地 CSV")
    args = parser.parse_args()
    key = credentials().get("YOUTUBE_API_KEY")
    if not args.public_anonymized_csv:
        if not key:
            parser.exit(2, "请先在项目根目录 .env 设置 YOUTUBE_API_KEY。\n")
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            parser.exit(2, "请在本地交互终端运行，避免将未复核的评论写入日志。\n")
    source = "local_public_export" if args.public_anonymized_csv else "youtube_v3"
    with corpus(source) as db:
        with db:
            db.execute("INSERT OR IGNORE INTO settings VALUES ('started_utc',?)",
                       (datetime.now(timezone.utc).isoformat(),))
        if args.public_anonymized_csv:
            with db:
                import_public_export(args.public_anonymized_csv, db)
        else:
            with httpx.Client(base_url=F["youtube_url"] + "/", headers={"X-Goog-Api-Key": key},
                              timeout=F["request_timeout_s"]) as client:
                collect(db, YouTube(client))
        with db:
            db.execute("INSERT OR IGNORE INTO settings VALUES ('finished_utc',?)",
                       (datetime.now(timezone.utc).isoformat(),))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyboardInterrupt, EOFError) as exc:
        raise SystemExit(str(exc) or "采集已中断。") from None
