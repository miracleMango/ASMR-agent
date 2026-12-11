"""Metadata shared by the HTTP service, client and listening comparison."""

from enum import StrEnum


class SynthesisMode(StrEnum):
    ZERO_SHOT = "zero_shot"
    INSTRUCT = "instruct"


MODE_HEADER = "X-TTS-Mode"
VERSION_HEADER = "X-TTS-Version"
TIMING_HEADER = "X-Synthesis-Seconds"
