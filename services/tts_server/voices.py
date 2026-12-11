"""Load reference recordings and their cache version from voices.yaml."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, StringConstraints
from typing import Annotated
import soundfile as sf
import yaml

from asmr_agent.config import load_config

_CONFIG = load_config()
_SETTINGS = _CONFIG["whisper"]["server"]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Voice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref_wav: Path
    ref_text: NonBlank
    description: NonBlank


def load_voices(path: Path) -> tuple[dict[str, Voice], str]:
    """Validate local WAVs and fingerprint their contents and transcripts."""
    with path.open(encoding="utf-8") as stream:
        entries = yaml.safe_load(stream)
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Expected at least one registered voice in {path}")

    voices = {}
    references = {}
    min_duration, max_duration = _SETTINGS["reference_duration_s_range"]
    for voice_id, entry in entries.items():
        if not isinstance(voice_id, str) or not re.fullmatch(_CONFIG["score"]["id_pattern"], voice_id):
            raise ValueError(f"Invalid voice ID: {voice_id!r}")
        voice = Voice.model_validate(entry)
        ref_wav = (path.parent / voice.ref_wav).resolve()
        info = sf.info(ref_wav)
        if info.format not in {"WAV", "WAVEX"} or info.channels != _CONFIG["audio"]["source_channels"]:
            raise ValueError(f"Voice {voice_id!r} requires a mono reference WAV")
        min_rate = _SETTINGS["reference_min_sample_rate"]
        if info.samplerate < min_rate:
            raise ValueError(f"Voice {voice_id!r} requires a reference WAV sampled at {min_rate} Hz or higher")
        if not min_duration <= info.duration <= max_duration:
            raise ValueError(f"Voice {voice_id!r} requires a {min_duration}–{max_duration} second reference WAV")
        with ref_wav.open("rb") as stream:
            wav_hash = file_digest(stream, "sha256").hexdigest()
        references[voice_id] = {"wav_hash": wav_hash, "ref_text": voice.ref_text}
        voices[voice_id] = voice.model_copy(update={"ref_wav": ref_wav})
    return voices, sha256(json.dumps(references, sort_keys=True).encode("utf-8")).hexdigest()
