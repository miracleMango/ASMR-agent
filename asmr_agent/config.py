"""Load the shared pipeline configuration from YAML."""

from pathlib import Path
import sysconfig
from typing import Any

import yaml


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read the repository or installed config, or an explicit config file."""
    if path is None:
        package_parent = Path(__file__).resolve().parent.parent
        shared_config = Path("share") / "asmr-agent" / "config.yaml"
        candidates = (
            package_parent / "config.yaml",  # source checkout
            package_parent / shared_config,  # pip --target
            Path(sysconfig.get_path("data")) / shared_config,  # installed wheel
        )
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError("Could not find the asmr-agent config.yaml")

    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    return config
