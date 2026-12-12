"""Synchronous CosyVoice2 client for a loopback SSH port forward."""

from functools import cached_property
from io import BytesIO
from math import isfinite
import os
from time import sleep

from dotenv import load_dotenv
import httpx
import numpy as np
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render.audio import DTYPE
from .http_contract import MODE_HEADER, TIMING_HEADER, VERSION_HEADER, SynthesisMode
from .postprocess import postprocess

_SETTINGS = load_config()["whisper"]


class CosyVoiceHttpBackend:
    name = "cosyvoice_http"

    def __init__(self, *, mode: SynthesisMode | None = None, transport: httpx.BaseTransport | None = None):
        load_dotenv()
        url = os.getenv("TTS_SERVER_URL")
        token = os.getenv("TTS_TOKEN")
        if not url or not token:
            raise ValueError("Set TTS_SERVER_URL and TTS_TOKEN in .env")
        self._url = httpx.URL(url)
        if self._url.scheme != "http" or self._url.host not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("TTS_SERVER_URL must be an HTTP loopback address for the SSH tunnel")
        self._headers = {"Authorization": f"Bearer {token}"}
        if mode is not None:
            self._headers[MODE_HEADER] = mode
        self._transport = transport
        self.request_count = 0

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        delay = _SETTINGS["retry_initial_delay_s"]
        with httpx.Client(
            base_url=self._url, headers=self._headers, timeout=_SETTINGS["timeout_s"],
            transport=self._transport, trust_env=False,
        ) as client:
            for attempt in range(_SETTINGS["retries"] + 1):
                try:
                    self.request_count += 1
                    response = client.request(method, path, **kwargs)
                    response.raise_for_status()
                    return response
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if attempt == _SETTINGS["retries"] or (
                        status != httpx.codes.TOO_MANY_REQUESTS and not httpx.codes.is_server_error(status)
                    ):
                        raise
                except httpx.TransportError:
                    if attempt == _SETTINGS["retries"]:
                        raise
                sleep(delay)
                delay *= 2  # Exponential backoff doubles the delay at each retry.
        raise AssertionError("TTS retry loop did not execute")

    @cached_property
    def _health(self) -> httpx.Response:
        return self._request("GET", "/health")

    def health(self) -> dict:
        """Return status, model name and registered voice IDs for this backend instance."""
        data = self._health.json()
        if data.get("status") != "ok":
            raise RuntimeError("CosyVoice2 health check did not report ok")
        return data

    @property
    def version(self) -> str:
        """Model and registry fingerprint, including the effective synthesis mode."""
        return self._health.headers[VERSION_HEADER]

    def _synthesize(self, text: str, voice_id: str, speed: float, seed: int) -> tuple[np.ndarray, httpx.Headers]:
        response = self._request(
            "POST", "/tts", json={"text": text, "voice_id": voice_id, "speed": speed, "seed": seed},
        )
        if "_health" in self.__dict__ and response.headers.get(VERSION_HEADER) != self.version:
            raise RuntimeError("TTS backend version changed. Create a new backend before synthesizing again.")
        with sf.SoundFile(BytesIO(response.content)) as wav:
            if wav.format not in {"WAV", "WAVEX"}:
                raise ValueError("Expected a WAV response from /tts")
            audio = postprocess(wav.read(dtype=DTYPE.name, always_2d=True), wav.samplerate)
        return audio, response.headers

    def synthesize(self, text: str, voice_id: str, speed: float, seed: int) -> np.ndarray:
        """Return mono 48 kHz float32 audio for the renderer."""
        audio, _ = self._synthesize(text, voice_id, speed, seed)
        return audio

    def synthesize_with_timing(
        self, text: str, voice_id: str, speed: float, seed: int,
    ) -> tuple[np.ndarray, float]:
        """Return audio and server synthesis seconds for the bakeoff."""
        audio, headers = self._synthesize(text, voice_id, speed, seed)
        seconds = float(headers[TIMING_HEADER])
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid server synthesis time")
        return audio, seconds
