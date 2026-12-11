"""Build the Freesound HQ preview library or inspect the finished retrieval index."""

import argparse
from collections.abc import Collection, Iterator
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from itertools import zip_longest
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from dotenv import load_dotenv

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, SAMPLE_RATE, WAV_SUBTYPE, db_to_amplitude, load_mono, normalize_asset
from asmr_agent.score.schema import TriggerCategory
from asmr_agent.seeds import derive_seed
from asmr_agent.tools.trigger.clap import ClapEncoder
from asmr_agent.tools.trigger.retrieve import (
    AssetLibrary, EMBEDDINGS_DIGEST_FIELD, EMBEDDINGS_FILE, INDEX_FIELDS, INDEX_FILE, LICENSES_FILE,
)

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config()
LIBRARY = CONFIG["library"]
FREESOUND = LIBRARY["freesound"]
SLICING = LIBRARY["slicing"]
SEARCH_FIELDS = "id,name,url,username,license,tags,duration,previews"
LICENSE_FILTERS = {"CC0": "Creative Commons 0", "CC-BY": "Attribution"}
HQ_PREVIEWS = {"preview-hq-ogg": ".ogg", "preview-hq-mp3": ".mp3"}


def license_family(license_url: str) -> str | None:
    license = urlsplit(license_url)
    if license.scheme not in {"https", "http"} or license.hostname not in {
        "creativecommons.org", "www.creativecommons.org",
    }:
        return None
    parts = license.path.strip("/").split("/")
    if parts[:2] == ["publicdomain", "zero"]:
        return "CC0"
    if parts[:2] == ["licenses", "by"]:
        return "CC-BY"
    return None


def _retry_wait(response: httpx.Response) -> float:
    value = response.headers.get("Retry-After")
    if value:
        try:
            return max(0, int(value))
        except ValueError:
            try:
                return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                pass
    return FREESOUND["burst_window_s"]


class Freesound:
    def __init__(self, client: httpx.Client, token: str, staging: Path):
        self.client = client
        self.token = token
        staging.mkdir(parents=True, exist_ok=True)
        self.preview_dir = staging / "previews"
        self.preview_dir.mkdir(exist_ok=True)
        self.request_log = staging / "request_times.json"
        self.requests = json.loads(self.request_log.read_text(encoding="utf-8")) if self.request_log.exists() else []

    def _pace(self) -> None:
        now = time.time()
        self.requests = [stamp for stamp in self.requests if now - stamp < FREESOUND["sustained_window_s"]]
        if len(self.requests) >= FREESOUND["sustained_requests"]:
            raise RuntimeError("Freesound daily request budget exhausted. Resume after the quota resets.")
        spacing = FREESOUND["burst_window_s"] / FREESOUND["burst_requests"]
        if self.requests:
            delay = self.requests[-1] + spacing - now
            if delay > 0:
                time.sleep(delay)
        self.requests.append(time.time())
        pending = self.request_log.with_suffix(".part")
        pending.write_text(json.dumps(self.requests), encoding="utf-8")
        pending.replace(self.request_log)

    def _get(self, url: str, *, params: dict | None = None) -> httpx.Response:
        headers = {"Authorization": f"Token {self.token}"} if url == FREESOUND["search_url"] else {}
        for attempt in range(FREESOUND["attempts"]):
            self._pace()
            try:
                response = self.client.get(url, params=params, headers=headers)
            except httpx.TransportError:
                if attempt + 1 == FREESOUND["attempts"]:
                    raise
                continue
            if response.status_code != httpx.codes.TOO_MANY_REQUESTS:
                if response.is_server_error and attempt + 1 < FREESOUND["attempts"]:
                    continue
                response.raise_for_status()
                return response
            delay = _retry_wait(response)
            if delay > FREESOUND["retry_wait_cap_s"] or attempt + 1 == FREESOUND["attempts"]:
                raise RuntimeError("Freesound returned HTTP 429. Resume the build after the quota resets.")
            time.sleep(delay)
        raise RuntimeError("Freesound request attempts are exhausted")

    def candidates(self, query: str, family: str) -> Iterator[dict]:
        min_s = LIBRARY["oneshot_duration_s_range"][0]
        max_s = FREESOUND["search_max_duration_s"]
        for page in range(1, FREESOUND["max_pages_per_query"] + 1):
            response = self._get(FREESOUND["search_url"], params={
                "query": query, "page": page, "page_size": FREESOUND["page_size"], "fields": SEARCH_FIELDS,
                "filter": f'license:"{LICENSE_FILTERS[family]}" duration:[{min_s} TO {max_s}]',
            }).json()
            for sound in response["results"]:
                if license_family(sound["license"]) == family and sound.get("username") and sound.get("url"):
                    yield sound
            if not response.get("next"):
                break

    def preview(self, sound: dict) -> Path | None:
        sound_id = int(sound["id"])
        for extension in HQ_PREVIEWS.values():
            path = self.preview_dir / f"{sound_id}{extension}"
            if path.is_file():
                return path
        for field, extension in HQ_PREVIEWS.items():
            url = sound.get("previews", {}).get(field)
            if not url:
                continue
            preview = urlsplit(url)
            if preview.scheme != "https" or preview.hostname not in FREESOUND["preview_hosts"]:
                continue
            try:
                response = self._get(url)
            except httpx.HTTPStatusError as error:
                if error.response.status_code == httpx.codes.NOT_FOUND:
                    continue
                raise
            path = self.preview_dir / f"{sound_id}{extension}"
            partial = path.with_suffix(".part")
            partial.write_bytes(response.content)
            try:
                info = sf.info(partial)
                if info.frames > 0:
                    partial.replace(path)
                    return path
            except sf.LibsndfileError:
                LOGGER.warning("Unreadable HQ preview for Freesound %s (%s)", sound_id, extension)
            finally:
                partial.unlink(missing_ok=True)
        return None


def _metadata_words(sound: dict) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", " ".join([sound["name"], *sound["tags"]]).lower()))


def _source_matches(sound: dict, rules: dict) -> bool:
    if not rules:
        return True
    words = _metadata_words(sound)
    if words.intersection(rules.get("exclude_words", ())):
        return False
    required = rules.get("require_word_groups", ())
    return not required or any(words.issuperset(group) for group in required)


def _slices(mono: np.ndarray, sound: dict) -> Iterator[tuple[str, np.ndarray]]:
    loop_min = max(SLICING["min_loop_duration_s"], 2 * CONFIG["ambience"]["loop_crossfade_s"])
    has_loop_tag = any(tag.lower() in SLICING["loop_tags"] for tag in sound["tags"])
    words = _metadata_words(sound)
    has_loop_words = any(words.issuperset(group) for group in SLICING["loop_word_groups"])
    if len(mono) >= loop_min * SAMPLE_RATE and (has_loop_tag or has_loop_words):
        yield "loop", mono
        return
    level = np.abs(mono)
    threshold = level.max() * db_to_amplitude(-CONFIG["audio"]["asset_active_db_below_peak"])
    active = np.flatnonzero(level > threshold)
    if not active.size:
        return
    from librosa import frames_to_samples, onset

    min_len, max_len = (round(s * SAMPLE_RATE) for s in LIBRARY["oneshot_duration_s_range"])
    hop = SLICING["onset_hop_samples"]
    detected = frames_to_samples(onset.onset_detect(y=mono, sr=SAMPLE_RATE, hop_length=hop, backtrack=True),
                                 hop_length=hop)
    # The first attack may start before the detector has enough history.
    starts = []
    padding = round(SLICING["pre_roll_s"] * SAMPLE_RATE)
    for sample in sorted({int(active[0]), *(int(point) for point in detected)}):
        start = max(0, sample - padding)
        if not starts or start - starts[-1] >= min_len:
            starts.append(start)
    fade = round(SLICING["edge_fade_s"] * SAMPLE_RATE)
    for start, next_start in zip(starts, [*starts[1:], len(mono)], strict=True):
        end = min(next_start, start + max_len)
        clip = mono[start:end].copy()
        if not clip.size or not np.any(np.abs(clip) > threshold):
            continue
        if len(clip) < min_len:
            clip = np.pad(clip, (0, min_len - len(clip)))
        edge = min(fade, len(clip) // 2)
        envelope = np.linspace(0, 1, edge, dtype=DTYPE)
        if edge:
            clip[:edge] *= envelope
            clip[-edge:] *= envelope[::-1]
        yield "oneshot", clip


def _ingest(root: Path, category: TriggerCategory, sound: dict, preview: Path, limit: int) -> Iterator[dict]:
    try:
        mono = load_mono(preview)
    except (ValueError, sf.LibsndfileError):
        LOGGER.warning("Cannot decode HQ preview for Freesound %s", sound["id"])
        return
    min_sample, max_sample = CONFIG["audio"]["sample_range"]
    folder = root / "clips" / category
    folder.mkdir(parents=True, exist_ok=True)
    for ordinal, (kind, clip) in enumerate(_slices(mono, sound)):
        audio = normalize_asset(clip)
        if not np.any(audio) or audio.min() < min_sample or audio.max() >= max_sample:
            continue  # The normalized audio cannot be used as a nonempty PCM clip.
        clip_id = f"{category}_{sound['id']}_{ordinal}"
        path = folder / f"{clip_id}.wav"
        pending = path.with_suffix(".part")
        sf.write(pending, audio, SAMPLE_RATE, subtype=WAV_SUBTYPE, format="WAV")
        pending.replace(path)
        yield {
            "clip_id": clip_id, "category": str(category), "tags": sound["tags"],
            "duration_s": len(audio) / SAMPLE_RATE, "kind": kind, "source_url": sound["url"],
            "freesound_id": sound["id"], "author": sound["username"], "license": sound["license"],
            "file_path": path.relative_to(root).as_posix(), "title": sound["name"],
            "changes": "HQ preview converted to mono, resampled and RMS-normalized"
                       + (", onset sliced and edge faded" if kind == "oneshot" else ""),
        }
        limit -= 1
        if not limit:
            break


def _category_sounds(freesound: Freesound, queries: list[str]) -> Iterator[dict]:
    # Exhaust configured CC0 search results before considering CC BY.
    for family in LICENSE_FILTERS:
        streams = (freesound.candidates(query, family) for query in queries)
        for batch in zip_longest(*streams):
            yield from (sound for sound in batch if sound is not None)


def _collect(
    root: Path, freesound: Freesound, *, categories: Collection[TriggerCategory] | None = None,
    reserved_sounds: Collection[int] = (),
) -> list[dict]:
    queries = LIBRARY["queries"]
    lo, hi = LIBRARY["queries_per_category_range"]
    if set(queries) != set(TriggerCategory) or any(not lo <= len(words) <= hi for words in queries.values()):
        raise ValueError("Configure 3–5 Freesound queries for every trigger category")
    minimum, maximum = LIBRARY["clips_per_category_range"]
    target = LIBRARY["target_clips_per_category"]
    if not minimum <= target <= maximum:
        raise ValueError("Library category target is out of range")
    rows = []
    used_sounds = set(reserved_sounds)
    for category in TriggerCategory if categories is None else categories:
        selected = []
        seen = set()
        rules = LIBRARY["source_metadata"].get(category, {})
        for sound in _category_sounds(freesound, queries[category]):
            sound_id = sound["id"]
            if sound_id in seen or sound_id in used_sounds:
                continue
            seen.add(sound_id)
            if not _source_matches(sound, rules):
                continue
            preview = freesound.preview(sound)
            if preview is None:
                continue
            slots = min(rules.get("max_clips_per_source", SLICING["max_clips_per_source"]), target - len(selected))
            source_rows = list(_ingest(root, category, sound, preview, slots))
            if source_rows:
                selected.extend(source_rows)
                used_sounds.add(sound_id)
            if len(selected) == target:
                break
        LOGGER.info("%s: %d clips", category, len(selected))
        rows.extend(selected)
    return rows


def _embeddings(root: Path, staging: Path, rows: list[dict], encoder: ClapEncoder) -> np.ndarray:
    cache = staging / "embeddings"
    cache.mkdir(exist_ok=True)
    output = []
    batch_size = LIBRARY["clap_batch_size"]
    for first in range(0, len(rows), batch_size):
        group = rows[first:first + batch_size]
        wavs = [root / row["file_path"] for row in group]
        keys = [sha256(encoder.model_id.encode() + path.read_bytes()).hexdigest() for path in wavs]
        cached = [cache / f"{key}.npy" for key in keys]
        missing = [i for i, path in enumerate(cached) if not path.is_file()]
        if missing:
            vectors = encoder.audio([load_mono(wavs[i]) for i in missing])
            if vectors.ndim != 2 or len(vectors) != len(missing) or not np.isfinite(vectors).all():
                raise ValueError("CLAP did not return a finite vector for each input clip")
            for i, vector in zip(missing, vectors, strict=True):
                pending = cached[i].with_suffix(".part")
                with pending.open("wb") as handle:
                    np.save(handle, vector, allow_pickle=False)
                pending.replace(cached[i])
        output.extend(np.load(path, allow_pickle=False) for path in cached)
        LOGGER.info("CLAP %d/%d", min(first + batch_size, len(rows)), len(rows))
    return np.stack(output)


def build_library(root: Path, freesound: Freesound, encoder: ClapEncoder) -> pd.DataFrame:
    return _publish(root, _collect(root, freesound), encoder)


def _publish(root: Path, rows: list[dict], encoder: ClapEncoder) -> pd.DataFrame:
    if not rows:
        raise RuntimeError("No eligible Freesound clips were found")
    df = pd.DataFrame(rows)
    vectors = _embeddings(root, root / ".build", rows, encoder)
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary)
        embeddings = staged / EMBEDDINGS_FILE
        np.save(embeddings, vectors, allow_pickle=False)
        table = pa.Table.from_pandas(df[list(INDEX_FIELDS)], preserve_index=False)
        metadata = {**table.schema.metadata, EMBEDDINGS_DIGEST_FIELD: sha256(embeddings.read_bytes()).hexdigest().encode()}
        pq.write_table(table.replace_schema_metadata(metadata), staged / INDEX_FILE)
        df[["clip_id", "freesound_id", "title", "author", "source_url", "license", "changes"]].to_csv(
            staged / LICENSES_FILE, index=False, encoding="utf-8",
        )
        for name in (LICENSES_FILE, EMBEDDINGS_FILE, INDEX_FILE):
            (staged / name).replace(root / name)
    return df


def print_stats(index: pd.DataFrame) -> bool:
    lo, hi = LIBRARY["clips_per_category_range"]
    total_lo, total_hi = LIBRARY["approximate_clip_count_range"]
    counts = index.groupby(["category", "kind"]).size().unstack(fill_value=0)
    print("| Category | One-shots | Loops | Total |\n|---|---:|---:|---:|")
    complete = total_lo <= len(index) <= total_hi and "loop" in counts and counts["loop"].sum() > 0
    for category in TriggerCategory:
        row = counts.loc[category] if category in counts.index else {}
        one_shots, loops = row.get("oneshot", 0), row.get("loop", 0)
        total = one_shots + loops
        complete &= lo <= total <= hi
        print(f"| {category} | {one_shots} | {loops} | {total} |")
    print(f"| **Total** | {(index['kind'] == 'oneshot').sum()} | {(index['kind'] == 'loop').sum()} | {len(index)} |")
    return bool(complete)


def demo(root: Path) -> bool:
    library = AssetLibrary(root)
    complete = print_stats(library.index)
    print("\n| Category | Query | Rank | Clip ID | Tags | Cosine |\n|---|---|---:|---|---|---:|")
    for category, queries in LIBRARY["queries"].items():
        for query in queries[:LIBRARY["demo_queries_per_category"]]:
            seed = derive_seed(CONFIG["score"]["meta"]["seed"], category, query)
            matches, _ = library.rank(query, category=category, k=LIBRARY["demo_results_per_query"], seed=seed)
            for rank, match in enumerate(matches, 1):
                tags = ", ".join(match.tags).replace("|", "\\|")
                print(f"| {category} | {query} | {rank} | {match.clip_id} | {tags} | {match.similarity:.4f} |")
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", type=Path, default=REPO_ROOT / CONFIG["paths"]["library_dir"])
    parser.add_argument("--demo", action="store_true", help="Show library counts and top CLAP hits per category")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not args.demo:
        load_dotenv(REPO_ROOT / ".env")
        token = os.getenv("FREESOUND_API_KEY", "").strip()
        if not token:
            parser.error("Set FREESOUND_API_KEY in the repository .env before building the library")

    import torch

    torch.set_num_threads(LIBRARY["clap_cpu_threads"])
    if args.demo:
        return 0 if demo(args.library_dir) else 1
    staging = args.library_dir / ".build"
    staging.mkdir(parents=True, exist_ok=True)
    # The database lock is released when the process exits, including after interruption.
    with closing(sqlite3.connect(staging / "build.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise RuntimeError(f"A build is already running for {args.library_dir}") from error
            raise
        with httpx.Client(timeout=FREESOUND["timeout_s"]) as client:
            freesound = Freesound(client, token, staging)
            index = build_library(args.library_dir, freesound, ClapEncoder())
    if not print_stats(index):
        LOGGER.error("The library did not meet the configured category, total, or loop coverage requirements")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
