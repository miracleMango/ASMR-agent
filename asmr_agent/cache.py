"""Cache generated or retrieved WAVs by the inputs that produced them."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha1
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any

from .config import load_config

_DEFAULT_ROOT = Path(load_config()["paths"]["cache_dir"])
_WHISPER_INPUTS = ("text", "voice_id", "speed")
_RESERVED_INPUTS = {"tool", "backend_name", "backend_version", "seed", "created_at"}


def _key_data(
    tool: str, backend_name: str, backend_version: str, inputs: Mapping[str, Any], seed: int
) -> dict[str, Any]:
    if tool == "whisper":
        inputs = {name: inputs[name] for name in _WHISPER_INPUTS}
    if _RESERVED_INPUTS.intersection(inputs):
        raise ValueError("Cache inputs may not redefine cache metadata fields")
    return {"tool": tool, "backend_name": backend_name, "backend_version": backend_version,
            **inputs, "seed": seed}


def _hash(data: Mapping[str, Any]) -> str:
    return sha1(json.dumps(data, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def cache_key(
    tool: str, backend_name: str, backend_version: str, inputs: Mapping[str, Any], seed: int
) -> str:
    """Compute the SHA-1 key from the canonical, sorted JSON input object."""
    return _hash(_key_data(tool, backend_name, backend_version, inputs, seed))


def _publish_once(path: Path, content: bytes) -> None:
    # Publish only after closing the temporary file, without overwriting a winner.
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        if os.name == "nt":
            temporary.rename(path)  # Windows rename fails if the destination exists.
        else:
            path.hardlink_to(temporary)
    except FileExistsError:
        pass
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class CacheEntry:
    key: str
    wav_path: Path
    metadata: dict[str, Any]


class Cache:
    """Open one cache per run, sharing its on-disk root with other runs."""

    def __init__(self, root: Path = _DEFAULT_ROOT) -> None:
        self.root = Path(root)
        self._used_keys: dict[str, None] = {}

    @property
    def used_keys(self) -> list[str]:
        """Keys hit or stored in this run, in first-use order."""
        return list(self._used_keys)

    def _wav_path(self, tool: str, key: str) -> Path:
        if re.fullmatch(r"[a-zA-Z0-9_-]+", tool) is None:
            raise ValueError(f"Invalid cache tool name: {tool!r}")
        if re.fullmatch(r"[a-f0-9]{40}", key) is None:
            raise ValueError(f"Invalid SHA-1 cache key: {key!r}")
        return self.root / tool / f"{key}.wav"

    def get(self, tool: str, key: str) -> CacheEntry | None:
        wav_path = self._wav_path(tool, key)
        if not wav_path.is_file():
            return None
        try:
            metadata = json.loads(wav_path.with_suffix(".json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        self._used_keys[key] = None
        return CacheEntry(key, wav_path, metadata)

    def put(
        self,
        tool: str,
        backend_name: str,
        backend_version: str,
        inputs: Mapping[str, Any],
        seed: int,
        wav: bytes,
    ) -> CacheEntry:
        """Store an encoded WAV. Return the existing entry if the key already exists."""
        data = _key_data(tool, backend_name, backend_version, inputs, seed)
        key = _hash(data)
        existing = self.get(tool, key)
        if existing is not None:
            return existing

        wav_path = self._wav_path(tool, key)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        _publish_once(wav_path, wav)
        # JSON is published last. A retry can recover an interrupted write using
        # the committed WAV's timestamp and the inputs encoded by the key.
        data["created_at"] = datetime.fromtimestamp(wav_path.stat().st_mtime, UTC).isoformat()
        _publish_once(
            wav_path.with_suffix(".json"),
            json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        self._used_keys[key] = None
        return CacheEntry(key, wav_path, data)
