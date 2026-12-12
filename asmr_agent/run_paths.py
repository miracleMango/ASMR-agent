"""Shared paths and run log writer for generated and edited scores."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
import json
from pathlib import Path
import re
from typing import Any

from .cache import Cache
from .config import load_config

_CONFIG = load_config()
DEFAULT_RUNS_ROOT = Path(_CONFIG["paths"]["runs_dir"])
_ID_PATTERN = re.compile(_CONFIG["score"]["id_pattern"])


def version_dir(score_id: str, version: int, runs_root: Path = DEFAULT_RUNS_ROOT) -> Path:
    """Build the output path from validated score metadata."""
    minimum_version = _CONFIG["score"]["meta"]["version"]
    if _ID_PATTERN.fullmatch(score_id) is None or type(version) is not int or version < minimum_version:
        raise ValueError("Invalid score ID or version for a run directory")
    return Path(runs_root) / score_id / f"v{version}"


def write_run_log(
    out_dir: Path,
    *,
    score_id: str,
    version: int,
    cache: Cache,
    git_commit: str | None = None,
    planner: Mapping[str, Any] | None = None,
    backends: Mapping[str, Any] | None = None,
    timings_s: Mapping[str, float] | None = None,
    warnings: Sequence[str] = (),
    api_calls: Mapping[str, int] | None = None,
    voice_ids: Sequence[str] = (),
) -> Path:
    """Persist the §5 run log after the pipeline has recorded its cache uses."""
    log = {
        "score_id": score_id,
        "version": version,
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "planner": dict.fromkeys(("model", "temperature", "attempts", "prompt_tokens",
                                  "completion_tokens")) | (planner or {}),
        "backends": dict.fromkeys(("whisper", "trigger", "ambience", "hrtf")) | (backends or {}),
        "cache_keys": cache.used_keys,
        "timings_s": dict.fromkeys(("plan", "resolve", "layout", "render", "features",
                                    "total")) | (timings_s or {}),
        "warnings": list(warnings),
    }
    if api_calls is not None:
        log["api_calls"] = {**api_calls, "total": sum(api_calls.values())}
        log["voice_ids"] = list(voice_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "run_log.json"
    path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
