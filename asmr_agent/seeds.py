"""Stable event seeds shared by synthesis, retrieval and layout."""

from hashlib import sha256

from .config import load_config

_CHILD_SEED_HEX_DIGITS = load_config()["random"]["child_seed_hex_digits"]


def derive_seed(seed: int, track_id: str, event_id: str) -> int:
    """Derive an event seed without touching any random number generator."""
    digest = sha256(f"{seed}:{track_id}:{event_id}".encode("utf-8")).hexdigest()
    return int(digest[:_CHILD_SEED_HEX_DIGITS], 16)
