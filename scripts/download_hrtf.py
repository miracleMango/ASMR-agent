"""Download the measured SADIE II KU100 48 kHz HRIRs into hrtf/."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from asmr_agent.config import load_config


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download_hrtf() -> Path:
    config = load_config()
    spatial = config["render"]["spatial"]
    path = ROOT / config["paths"]["hrtf_dir"] / spatial["sofa_filename"]
    expected = spatial["sofa_sha256"]
    if path.is_file() and _sha256(path) == expected:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        staged = Path(output.name)
    try:
        with urlopen(spatial["sofa_url"], timeout=spatial["download_timeout_s"]) as response:
            with staged.open("wb") as output:
                copyfileobj(response, output)
        if _sha256(staged) != expected:
            raise ValueError(f"Unexpected SHA-256 for {spatial['sofa_filename']}")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(download_hrtf())
