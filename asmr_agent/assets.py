"""Local cache boundary for synthesis, library retrieval and procedural audio."""

from collections.abc import Callable, Collection
from dataclasses import asdict
from functools import cached_property
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf

from .cache import Cache, CacheEntry, cache_key
from .config import load_config
from .render.audio import DTYPE, SAMPLE_RATE, load_mono
from .score.schema import AmbienceMode, AmbienceSource, Event, TriggerSource
from .tools.ambience.resolve import resolve_ambience
from .tools.event_audio import event_samples
from .tools.trigger.retrieve import AssetLibrary, INDEX_FILE, Match

_CONFIG = load_config()
_LIBRARY = _CONFIG["library"]["clap_model"]
_LOCAL_VERSION = _CONFIG["layout"]["cache_version"]


def store_audio(
    cache: Cache, tool: str, backend: str, version: str, inputs: dict, seed: int,
    produce: Callable[[], np.ndarray],
) -> CacheEntry:
    key = cache_key(tool, backend, version, inputs, seed)
    if entry := cache.get(tool, key):
        return entry
    wav = BytesIO()
    # A float WAV preserves all source samples exactly between runs.
    sf.write(wav, produce(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return cache.put(tool, backend, version, inputs, seed, wav.getvalue())


class CachedLibrary(AssetLibrary):
    """Keep ranked IDs separately from the WAVs that the renderer consumes."""

    def __init__(self, base: AssetLibrary, cache: Cache):
        self.base = base
        self.cache = cache
        self.allow_retrieval = False
        self._clips: dict[tuple[str, str], np.ndarray] = {}
        self.tool = "trigger"

    @cached_property
    def version(self) -> str:
        return sha256((self.base.root / INDEX_FILE).read_bytes()).hexdigest()

    @property
    def index(self):
        # The inherited source_siblings reads only this local Parquet index.
        return self.base.index

    def rank(
        self, query: str, *, seed: int, category: str | None = None, kind: str | None = None,
        k: int = _CONFIG["trigger"]["retrieval_count"], excluded_assets: Collection[str] = (),
    ) -> tuple[list[Match], list[str]]:
        inputs = dict(query=query, category=category, kind=kind, k=k,
                      exclude=sorted(set(excluded_assets)))
        key = cache_key(self.tool, _LIBRARY, self.version, inputs, seed)
        root = self.cache.root / self.tool / "rankings"
        path = root / f"{key}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            return [Match(**{**row, "tags": tuple(row["tags"])})
                    for row in result["matches"]], result["warnings"]
        if not self.allow_retrieval:
            raise ValueError("Missing cached clip candidates for layout; resolve the source first.")
        matches, warnings = self.base.rank(query, seed=seed, category=category, kind=kind, k=k,
                                           excluded_assets=excluded_assets)
        root.mkdir(parents=True, exist_ok=True)
        # Publish ranking metadata atomically, including concurrent runs.
        with NamedTemporaryFile(dir=root, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                stream.write(json.dumps(dict(matches=[asdict(match) for match in matches],
                                             warnings=warnings)).encode("utf-8"))
                stream.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        return matches, warnings

    def load(self, clip_id: str) -> np.ndarray:
        identity = (self.tool, clip_id)
        if identity not in self._clips:
            entry = store_audio(self.cache, self.tool, "library", self.version, {"clip_id": clip_id}, 0,
                                lambda: self.base.load(clip_id))
            self._clips[identity] = load_mono(entry.wav_path)
        return self._clips[identity]


def prepared_audio(
    library: CachedLibrary, event: Event, seed: int, produce: Callable[[], np.ndarray],
) -> CacheEntry:
    """Reuse arranged dry audio for an already resolved library event."""
    resolved = event.resolved
    if resolved is None:
        raise ValueError(f"Missing resolved schedule for {event.id}")
    settings = _CONFIG[library.tool]
    version = sha256(json.dumps([_LOCAL_VERSION, library.version, settings], sort_keys=True).encode()).hexdigest()
    inputs = {
        "asset_refs": resolved.asset_refs, "start_s": resolved.start_s, "end_s": resolved.end_s,
        "onsets_s": resolved.onsets_s,
    }
    if isinstance(event.source, TriggerSource):
        inputs.update(variation=event.source.variation, category=event.source.category,
                      rhythm=event.source.rhythm, density_hz=event.source.density_hz)
    return store_audio(library.cache, library.tool, "prepared_library", version, inputs, seed, produce)


def procedural_audio(cache: Cache, event: Event, seed: int, *, exclude: Collection[str] = ()) -> CacheEntry:
    source = event.source
    if not isinstance(source, AmbienceSource) or source.mode != AmbienceMode.PROCEDURAL:
        raise TypeError("Expected procedural ambience")
    inputs = {"procedural_type": source.procedural_type, "samples": event_samples(event.start_s, event.end_s)}
    version = f"{_LOCAL_VERSION}:{sha256(json.dumps(_CONFIG['ambience']['rain'], sort_keys=True).encode()).hexdigest()}"
    key = cache_key("ambience", "procedural", version, inputs, seed)
    if key in exclude:
        raise ValueError("The procedural result was excluded; change the procedural source.")
    return store_audio(cache, "ambience", "procedural", version, inputs, seed,
                       lambda: resolve_ambience(event, seed=seed)[0])
