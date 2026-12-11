from io import BytesIO
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from asmr_agent.tools.whisper.http_contract import MODE_HEADER, TIMING_HEADER, VERSION_HEADER, SynthesisMode
from services.tts_server.engine import CosyVoiceEngine
from services.tts_server.voices import Voice, load_voices


@pytest.fixture
def registry(tmp_path, t3_audio_path):
    from asmr_agent.render.audio import SAMPLE_RATE, load_mono

    mono = load_mono(t3_audio_path / "room_loop.wav")
    length = SAMPLE_RATE * 12
    path = tmp_path / "ref with spaces.wav"
    sf.write(path, np.resize(mono, length), SAMPLE_RATE)
    registry_path = tmp_path / "voices.yaml"
    registry_path.write_text(yaml.safe_dump({
        "fixture_voice": {"ref_wav": path.name, "ref_text": "这是准确的逐字稿。", "description": "离线音色"},
    }, allow_unicode=True), encoding="utf-8")
    return registry_path


def test_health_and_tts(registry, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from services.tts_server.app import create_app

    monkeypatch.setenv("TTS_TOKEN", "offline-token")
    calls = []

    class StubEngine:
        sample_rate = 24000

        def synthesize(self, text, voice, speed, seed, mode):
            calls.append((text, voice, speed, seed, mode))
            return np.full(self.sample_rate, 0.2, dtype=np.float32)

    app = create_app(StubEngine, voices_path=registry)
    auth = {"Authorization": "Bearer offline-token"}
    payload = {"text": "轻轻地说。", "voice_id": "fixture_voice", "speed": 0.9, "seed": 42}
    with TestClient(app) as client:
        for method, url, body in (("GET", "/health", {}), ("POST", "/tts", {"json": payload})):
            assert client.request(method, url, **body).status_code == 401
            assert client.request(method, url, headers={"Authorization": "Bearer bad"}, **body).status_code == 401
        health = client.get("/health", headers=auth)
        assert health.json() == {"status": "ok", "model": "CosyVoice2-0.5B", "voices": ["fixture_voice"]}
        missing = client.post("/tts", json=dict(payload, voice_id="missing"), headers=auth)
        assert missing.status_code == 404
        assert client.post("/tts", json=dict(payload, speed=0.1), headers=auth).status_code == 422
        base = client.post("/tts", json=payload, headers=auth)
        assert base.status_code == 200 and base.headers[VERSION_HEADER] == health.headers[VERSION_HEADER]
        instruct_headers = {**auth, MODE_HEADER: SynthesisMode.INSTRUCT}
        instruct = client.post("/tts", json=payload, headers=instruct_headers)
        assert instruct.status_code == 200 and instruct.headers["Content-Type"] == "audio/wav"
        assert float(instruct.headers[TIMING_HEADER]) >= 0
        assert instruct.headers[VERSION_HEADER] != base.headers[VERSION_HEADER]
        assert client.get("/health", headers=instruct_headers).headers[VERSION_HEADER] == instruct.headers[VERSION_HEADER]
        with sf.SoundFile(BytesIO(instruct.content)) as wav:
            assert wav.samplerate == 24000 and wav.channels == 1 and wav.subtype == "PCM_24"
    assert [call[-1] for call in calls] == [SynthesisMode.ZERO_SHOT, SynthesisMode.INSTRUCT]
    text, voice, speed, seed, _ = calls[0]
    assert (text, speed, seed) == (payload["text"], payload["speed"], payload["seed"])
    assert voice.ref_wav.is_file() and voice.ref_wav.is_absolute()


def test_registry_version_includes_recording_and_transcript(registry):
    voices, initial = load_voices(registry)
    ref_wav = voices["fixture_voice"].ref_wav
    samples, rate = sf.read(ref_wav)
    sf.write(ref_wav, samples / 2, rate)
    _, changed_audio = load_voices(registry)
    registry.write_text(registry.read_text(encoding="utf-8").replace("准确", "更新"), encoding="utf-8")
    _, changed_text = load_voices(registry)
    assert len({initial, changed_audio, changed_text}) == 3


def test_engine_scopes_seed_to_llm_thread_and_vocoder():
    voice = Voice(ref_wav=Path("unused.wav"), ref_text="准确逐字稿", description="离线音色")
    calls = []
    token_samples = []

    def llm_job():
        token_samples.append(torch.ones(4).multinomial(64, replacement=True).float())

    model = SimpleNamespace(llm_job=llm_job)

    def infer(text, prompt, wav, *, stream, speed):
        calls.append((text, prompt, wav))
        thread = Thread(target=model.llm_job)
        thread.start()
        thread.join()
        waveform = token_samples[-1] + torch.rand(64) + torch.randn_like(torch.empty(64))
        yield {"tts_speech": waveform[None, :]}

    engine = CosyVoiceEngine.__new__(CosyVoiceEngine)
    engine._cosyvoice = SimpleNamespace(model=model, inference_zero_shot=infer, inference_instruct2=infer)
    initial = torch.get_rng_state()
    zero_shot = engine.synthesize("嘘。", voice, 0.9, 42, SynthesisMode.ZERO_SHOT)
    instructed = engine.synthesize("嘘。", voice, 0.9, 42, SynthesisMode.INSTRUCT)
    changed_seed = engine.synthesize("嘘。", voice, 0.9, 74, SynthesisMode.ZERO_SHOT)
    np.testing.assert_array_equal(zero_shot, instructed)
    assert not np.array_equal(zero_shot, changed_seed)
    assert torch.equal(initial, torch.get_rng_state())
    assert model.llm_job is llm_job
    assert calls[0] == ("嘘。", "准确逐字稿", str(voice.ref_wav))
    assert calls[1] == ("嘘。", "用耳语、气声轻轻地说<|endofprompt|>", str(voice.ref_wav))
