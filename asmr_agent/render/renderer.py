"""Rendering entry point for the binaural renderer."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from asmr_agent.score.schema import Score


def render(score: "Score", out_dir: Path) -> None:
    raise NotImplementedError("The binaural renderer is implemented in T2")
