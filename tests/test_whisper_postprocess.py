from pathlib import Path

import numpy as np
import pytest

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE, db_to_amplitude
from asmr_agent.tools.whisper.fixture import FixtureBackend
from asmr_agent.tools.whisper.postprocess import postprocess

_SETTINGS = load_config()["whisper"]


def _tone(frequency, seconds, rate=SAMPLE_RATE):
    return np.sin(2 * np.pi * frequency * np.arange(round(rate * seconds)) / rate).astype(np.float32)


def test_resamples_trims_edges_and_normalizes():
    native_rate = 24000
    pad = np.zeros(native_rate // 2, dtype=np.float32)
    voice = 0.3 * _tone(500, 0.4, native_rate)
    signal = np.concatenate((pad, voice, pad))
    stereo = np.column_stack((signal, signal))

    output = postprocess(stereo, native_rate)

    assert output.dtype == np.float32
    assert output.ndim == 1
    assert len(output) / SAMPLE_RATE == pytest.approx(0.4 + 2 * _SETTINGS["trim_padding_s"], abs=0.005)
    active = output[np.abs(output) > np.max(np.abs(output)) * db_to_amplitude(-40)]
    assert np.sqrt(np.mean(active**2)) == pytest.approx(db_to_amplitude(-20), abs=1e-4)


def test_filters_rumble_and_compresses_loud_sibilance():
    low = _tone(25, 0.4)
    mid = _tone(500, 0.4)
    sibilance = _tone(7000, 0.4)
    frequencies = (25, 500, 7000)

    def amplitudes(volume):
        audio = postprocess(volume * (low + mid + sibilance), SAMPLE_RATE)
        settled = audio[len(audio) // 2:]
        fft = np.abs(np.fft.rfft(settled))
        bins = np.fft.rfftfreq(len(settled), 1 / SAMPLE_RATE)
        return [fft[np.argmin(np.abs(bins - frequency))] for frequency in frequencies]

    rumble, mid_loud, sib_loud = amplitudes(0.25)
    _, mid_quiet, sib_quiet = amplitudes(0.01)
    assert rumble / mid_loud < 0.35
    assert sib_quiet / mid_quiet == pytest.approx(1, abs=0.05)
    assert sib_loud / mid_loud < 0.65


def test_silence_and_invalid_waveforms():
    assert not postprocess(np.zeros(480), SAMPLE_RATE).any()
    for invalid in (np.array([]), np.array([np.nan]), np.array([np.inf])):
        with pytest.raises(ValueError):
            postprocess(invalid, SAMPLE_RATE)


def test_fixture_uses_local_wav_and_text_length(t3_audio_path: Path):
    fixture = FixtureBackend(t3_audio_path / "room_loop.wav")
    short = fixture.synthesize("嘘。", "offline", 0.9, 42)
    long = fixture.synthesize("慢一点，听听窗外的雨声。" * 3, "offline", 0.9, 42)
    fast = fixture.synthesize("慢一点，听听窗外的雨声。" * 3, "offline", 1.2, 42)
    assert len(short) < len(fast) < len(long)
    assert long.dtype == np.float32
    assert np.max(np.abs(long)) <= 1
    np.testing.assert_array_equal(short, fixture.synthesize("嘘。", "offline", 0.9, 42))
