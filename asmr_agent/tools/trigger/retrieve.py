"""Read the library and rank clips by CLAP cosine similarity."""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from io import BytesIO
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE, load_mono
from .clap import ClapEncoder

_CONFIG = load_config()
_TRIGGER = _CONFIG["trigger"]
INDEX_FIELDS = (
    "clip_id", "category", "tags", "duration_s", "kind", "source_url", "freesound_id",
    "author", "license", "file_path",
)
INDEX_FILE = "index.parquet"
EMBEDDINGS_FILE = "clap_audio.npy"
LICENSES_FILE = "LICENSES.csv"
EMBEDDINGS_DIGEST_FIELD = b"clap_audio_sha256"
LOGGER = logging.getLogger(__name__)
SIBLING_FALLBACK = "No alternative recording source; using an unexcluded sibling."


@dataclass(frozen=True)
class Match:
    clip_id: str
    tags: tuple[str, ...]
    similarity: float
    freesound_id: int | None = None
    kind: str = "oneshot"


class AssetLibrary:
    def __init__(self, root: Path | None = None, *, encode_text: Callable[[str], np.ndarray] | None = None):
        self.root = Path(root or _CONFIG["paths"]["library_dir"]).resolve()
        self._encode_text = encode_text if encode_text is not None else ClapEncoder().text

    @cached_property
    def index(self) -> pd.DataFrame:
        table = pq.read_table(self.root / INDEX_FILE, columns=list(INDEX_FIELDS))
        self._embeddings_digest = (table.schema.metadata or {}).get(EMBEDDINGS_DIGEST_FIELD)
        index = table.to_pandas()
        if index["clip_id"].duplicated().any():
            raise ValueError("Library clip IDs must be unique")
        return index.set_index("clip_id")

    @cached_property
    def _vectors(self) -> np.ndarray:
        index = self.index
        raw = (self.root / EMBEDDINGS_FILE).read_bytes()
        if self._embeddings_digest and sha256(raw).hexdigest().encode() != self._embeddings_digest:
            raise ValueError("The CLAP embeddings do not match the library index. Resume the library build.")
        vectors = np.load(BytesIO(raw), allow_pickle=False).astype(DTYPE, copy=False)
        if vectors.ndim != 2 or len(vectors) != len(index) or not np.isfinite(vectors).all():
            raise ValueError("Expected one finite CLAP vector per library index row")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("The library contains a zero CLAP vector")
        return vectors / norms

    def source_siblings(
        self, clip_id: str, *, kind: str | None = None, category: str | None = None,
        excluded_assets: Collection[str] = (),
    ) -> list[str]:
        frame = self.index
        source_id = frame.at[clip_id, "freesound_id"]
        eligible = (frame.freesound_id == source_id) & ~frame.index.isin(excluded_assets)
        if category is not None:
            eligible &= frame.category == category
        if kind is not None:
            eligible &= frame.kind == kind
        return sorted(frame.index[eligible], key=lambda ref: (ref != clip_id, ref))

    def rank(
        self, query: str, *, seed: int, category: str | None = None, kind: str | None = None,
        k: int = _TRIGGER["retrieval_count"], excluded_assets: Collection[str] = (),
    ) -> tuple[list[Match], list[str]]:
        """Rank by cosine, breaking exact ties using the supplied event sub-seed."""
        if k <= 0:
            raise ValueError("Retrieval k must be positive")
        eligible = ~self.index.index.isin(excluded_assets)
        if kind is not None:
            eligible &= self.index["kind"].to_numpy() == kind
        warnings = []
        if category is not None:
            category_rows = eligible & (self.index["category"].to_numpy() == category)
            if kind in ("phrase", "loop") or category_rows.sum() >= _TRIGGER["min_category_matches"]:
                eligible = category_rows
            elif kind == "oneshot" and category_rows.any():
                eligible = category_rows
                warnings.append(f"Few one-shots in {category!r}; retaining matching recording sources.")
            else:
                warning = f"Too few clips in category {category!r}; searching the full library."
                LOGGER.warning(warning)
                warnings.append(warning)
        if excluded_assets and category is not None:
            rejected = self.index.loc[self.index.index.isin(excluded_assets), "freesound_id"]
            other = eligible & ~self.index.freesound_id.isin(rejected).to_numpy()
            if other.any():
                eligible = other
            elif eligible.any():
                warnings.append(SIBLING_FALLBACK)
        rows = np.flatnonzero(eligible)
        if not rows.size:
            return [], warnings

        vector = np.asarray(self._encode_text(query), dtype=DTYPE)
        if vector.shape != self._vectors.shape[1:] or not np.isfinite(vector).all():
            raise ValueError("Text and library audio CLAP vectors must have matching dimensions and be finite")
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise ValueError("CLAP query vector is zero")
        similarities = self._vectors[rows] @ (vector / norm)
        ties = np.random.default_rng(seed).permutation(len(rows))
        order = np.lexsort((ties, -similarities))[:k]
        matches = []
        for position in order:
            row = rows[position]
            tags = self.index["tags"].iloc[row]
            matches.append(Match(str(self.index.index[row]), tuple(tags), float(similarities[position]),
                                 int(self.index.freesound_id.iloc[row]), str(self.index.kind.iloc[row])))
        return matches, warnings

    def retrieve(
        self, category: str, query: str, k: int = _TRIGGER["retrieval_count"], *, seed: int,
    ) -> list[str]:
        matches, _ = self.rank(query, seed=seed, category=category, k=k)
        return [match.clip_id for match in matches]

    def load(self, clip_id: str) -> np.ndarray:
        path = (self.root / Path(self.index.at[clip_id, "file_path"])).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Library clip {clip_id!r} is outside the library")
        return load_mono(path)


def retrieve(
    category: str, query: str, k: int = _TRIGGER["retrieval_count"], *, seed: int,
    library: AssetLibrary | None = None,
) -> list[str]:
    return (library or AssetLibrary()).retrieve(category, query, k, seed=seed)
