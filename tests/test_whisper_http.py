from io import BytesIO
import json

import httpx
import numpy as np
import pytest
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE, WAV_SUBTYPE
from asmr_agent.tools.whisper.cosyvoice_http import CosyVoiceHttpBackend
from asmr_agent.tools.whisper.http_contract import MODE_HEADER, TIMING_HEADER, VERSION_HEADER, SynthesisMode
from scripts import tts_bakeoff

_SETTINGS = load_config()["whisper"]
_VERSION = "offline-model/reference-hash"
_VOICE = "offline"


@pytest.fixture
def wav_body(t3_audio_path):
    return (t3_audio_path / "tap_a.wav").read_bytes()


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("TTS_SERVER_URL", "http://127.0.0.1:50000")
    monkeypatch.setenv("TTS_TOKEN", "offline-token")


def test_http_contract_and_backoff(monkeypatch, wav_body):
    retries = _SETTINGS["retries"]
    calls, waits = [], []
    monkeypatch.setattr("asmr_agent.tools.whisper.cosyvoice_http.sleep", waits.append)

    def handler(request):
        assert request.headers["Authorization"] == "Bearer offline-token"
        assert request.headers[MODE_HEADER] == SynthesisMode.INSTRUCT
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "fixture", "voices": [_VOICE]},
                                  headers={VERSION_HEADER: _VERSION})
        assert request.method == "POST" and request.url.path == "/tts"
        calls.append(json.loads(request.content))
        if len(calls) <= retries:
            return httpx.Response(503)
        return httpx.Response(200, content=wav_body, headers={VERSION_HEADER: _VERSION, TIMING_HEADER: "0.125"})

    backend = CosyVoiceHttpBackend(mode=SynthesisMode.INSTRUCT, transport=httpx.MockTransport(handler))
    assert backend.health()["voices"] == [_VOICE]
    assert backend.version == _VERSION
    audio, seconds = backend.synthesize_with_timing("嘘……", _VOICE, 0.9, 42)
    assert seconds == 0.125
    assert audio.dtype == np.float32 and audio.ndim == 1 and audio.size
    assert calls == [dict(text="嘘……", voice_id=_VOICE, speed=0.9, seed=42)] * (retries + 1)
    assert waits == [_SETTINGS["retry_initial_delay_s"] * 2**attempt for attempt in range(retries)]


def test_does_not_retry_auth_failure(monkeypatch):
    def unexpected_wait(delay):
        pytest.fail(f"Authentication error was retried after {delay}s")

    monkeypatch.setattr("asmr_agent.tools.whisper.cosyvoice_http.sleep", unexpected_wait)
    backend = CosyVoiceHttpBackend(transport=httpx.MockTransport(lambda request: httpx.Response(401)))
    with pytest.raises(httpx.HTTPStatusError):
        backend.health()


def test_rejects_non_loopback_url(monkeypatch):
    monkeypatch.setenv("TTS_SERVER_URL", "https://example.org")
    with pytest.raises(ValueError, match="loopback"):
        CosyVoiceHttpBackend()


def test_bakeoff_exports_all_pairs(tmp_path, monkeypatch, wav_body):
    received = {}

    def handler(request):
        version = f"{_VERSION}/{request.headers[MODE_HEADER]}"
        if request.method == "GET":
            return httpx.Response(200, json={"status": "ok", "model": "fixture", "voices": [_VOICE]},
                                  headers={VERSION_HEADER: version})
        payload = json.loads(request.content)
        received.setdefault(payload["text"], []).append((request.headers[MODE_HEADER], payload))
        return httpx.Response(200, content=wav_body, headers={VERSION_HEADER: version, TIMING_HEADER: "1.125"})

    def offline_backend(mode):
        return CosyVoiceHttpBackend(mode=mode, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(tts_bakeoff, "CosyVoiceHttpBackend", offline_backend)
    monkeypatch.setattr(tts_bakeoff, "which", lambda name: name)
    monkeypatch.setattr(tts_bakeoff, "run", lambda args, check: tts_bakeoff.Path(args[-1]).touch())
    summary = tts_bakeoff.run_bakeoff(_VOICE, tmp_path).read_text(encoding="utf-8")

    assert list(received) == _SETTINGS["bakeoff"]["texts"]
    for pair in received.values():
        (mode_a, payload_a), (mode_b, payload_b) = pair
        assert (mode_a, mode_b) == (SynthesisMode.ZERO_SHOT, SynthesisMode.INSTRUCT)
        assert payload_a == payload_b
    clips = list(tmp_path.glob("*.wav"))
    assert len(clips) == len(list(tmp_path.glob("*.mp3"))) == len(received) * len(SynthesisMode)
    assert summary.count("1.125") == len(clips)
    with sf.SoundFile(BytesIO(clips[0].read_bytes())) as wav:
        assert wav.samplerate == SAMPLE_RATE and wav.channels == 1 and wav.subtype == WAV_SUBTYPE
