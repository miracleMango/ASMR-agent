"""Whisper synthesis backends."""

import os

from dotenv import load_dotenv

from .base import WhisperBackend


def load_backend() -> WhisperBackend:
    """Select the whisper backend from WHISPER_BACKEND in .env."""
    load_dotenv()
    name = os.getenv("WHISPER_BACKEND", "cosyvoice_http")
    if name == "cosyvoice_http":
        from .cosyvoice_http import CosyVoiceHttpBackend

        return CosyVoiceHttpBackend()
    if name == "fixture":
        from .fixture import FixtureBackend

        return FixtureBackend()
    raise ValueError(f"Unknown WHISPER_BACKEND: {name!r}")


__all__ = ["WhisperBackend", "load_backend"]
