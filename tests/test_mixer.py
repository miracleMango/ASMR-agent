from pathlib import Path

import numpy as np
import pyloudnorm
import pytest
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render import render, renderer
from asmr_agent.render.audio import SAMPLE_RATE, WAV_SUBTYPE, db_to_amplitude, normalize_asset
from asmr_agent.render.mixer import apply_ducking, limit_mix, normalize_mix
from asmr_agent.score.schema import DuckingRule, validate_score


def test_render_wav_mix_and_stems(tmp_path, monkeypatch, sofa_path, sweep, pink):
    def stub_encoder(command, *, check):
        assert check
        assert sf.info(Path(command[command.index("-i") + 1])).subtype == WAV_SUBTYPE
        Path(command[-1]).write_bytes(b"offline encoder fixture")

    monkeypatch.setattr(renderer, "run", stub_encoder)
    score = validate_score({
        "meta": {"id": "offline_mix", "prompt": "渲染测试", "duration_s": 20},
        "tracks": [
            {"id": "room", "type": "ambience", "params": {"gain_db": -8}, "events": [{
                "id": "pink", "source": {"query": "pink ambience"}, "start_s": 0, "end_s": 20,
                "spatial": {"distance_m": 2, "azimuth_deg": -90},
                "resolved": {"start_s": 0, "end_s": 20, "duration_s": 20, "asset_refs": ["source_id"]},
            }]},
            {"id": "voice", "type": "whisper", "params": {
                "gain_db": -2, "eq": {"highpass_hz": 80, "lowpass_hz": 12000, "low_shelf_db": 2, "high_shelf_db": -2},
                "reverb_send": 0.1,
            }, "events": [{
                "id": "sweep", "source": {"text": "你好", "voice_id": "fixture"}, "start_s": 1, "end_s": 5,
                "spatial": {"azimuth_deg": -90, "distance_m": 0.5},
                "resolved": {"start_s": 6, "end_s": 10, "duration_s": 4, "asset_refs": ["voice_cache_key"]},
            }]},
            {"id": "taps", "type": "trigger", "events": [{
                "id": "impulses", "source": {"query": "tapping", "category": "tapping", "density_hz": 1},
                "start_s": 12, "end_s": 14, "spatial": {"azimuth_deg": 90, "distance_m": 0.5},
                "resolved": {"start_s": 12, "end_s": 14, "duration_s": 2, "asset_refs": ["clip_id"], "onsets_s": [12.5, 13.5]},
            }]},
        ],
        "mix": {"ducking": [{"target": "room", "by": "voice", "depth_db": 6}], "limiter_db": -1},
    }, voice_registry={"fixture"})

    rate = SAMPLE_RATE // 2
    room_asset = tmp_path / "room.wav"
    sf.write(room_asset, pink(20, rate), rate)
    pulses = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
    pulses[SAMPLE_RATE // 2 :: SAMPLE_RATE] = 1
    assets = {("room", "pink"): room_asset, ("voice", "sweep"): sweep, ("taps", "impulses"): normalize_asset(pulses)}
    out = tmp_path / "render"
    render(score, out, assets, hrtf_path=sofa_path, ffmpeg=tmp_path / "fixture_encoder")

    def read(path):
        assert sf.info(path).subtype == WAV_SUBTYPE
        audio, sample_rate = sf.read(path)
        assert sample_rate == SAMPLE_RATE
        assert audio.shape == (20 * SAMPLE_RATE, 2)
        return audio

    prelimit = read(out / "mix_prelimit.wav")
    result = read(out / "mix.wav")
    stems = {track.id: read(out / "stems" / f"{track.id}.wav") for track in score.tracks}
    difference = np.linalg.norm(sum(stems.values()) - prelimit) / np.linalg.norm(prelimit)
    qa = load_config()["qa"]
    assert difference < db_to_amplitude(qa["stem_difference_max_db"])
    meter = pyloudnorm.Meter(SAMPLE_RATE)
    for audio in (prelimit, result):
        assert meter.integrated_loudness(audio) == pytest.approx(score.meta.target_lufs, abs=qa["loudness_tolerance_lu"])
    assert np.max(np.abs(result)) <= db_to_amplitude(score.mix.limiter_db)
    assert not np.any(stems["voice"][:6 * SAMPLE_RATE])
    assert np.any(stems["voice"][10 * SAMPLE_RATE:11 * SAMPLE_RATE])  # per-track reverb tail
    assert np.any(stems["taps"][12 * SAMPLE_RATE:14 * SAMPLE_RATE])
    assert not np.array_equal(stems["room"][:, 0], stems["room"][:, 1])
    assert (out / "mix.mp3").is_file()


def test_ducking_uses_db_interpolation_and_modifies_target_only():
    seconds = 2
    shape = (seconds * SAMPLE_RATE, 2)
    for level, attenuation in [(-50, 0), (-30, 4), (-15, 8)]:
        key = np.full(shape, db_to_amplitude(level), dtype=np.float32)
        stem = np.full(shape, 0.1, dtype=np.float32)
        target_before = stem.copy()
        stems = {"target": stem, "key": key}
        apply_ducking(stems, [DuckingRule(target="target", by="key", depth_db=8)], SAMPLE_RATE)
        np.testing.assert_array_equal(stems["key"], key)
        assert stem[0, 0] == target_before[0, 0]
        assert stem[-1, 0] / target_before[-1, 0] == pytest.approx(db_to_amplitude(-attenuation))


def test_limiter_passes_subthreshold_audio_with_zero_loudness_drift(sweep):
    audio = np.column_stack((sweep, sweep / 2))
    limited = limit_mix(audio, SAMPLE_RATE, -1)
    np.testing.assert_array_equal(limited, audio)
    meter = pyloudnorm.Meter(SAMPLE_RATE)
    assert meter.integrated_loudness(limited) == meter.integrated_loudness(audio)


def test_limiter_caps_spikes_and_keeps_stereo_link():
    audio = np.full((SAMPLE_RATE, 2), 0.1, dtype=np.float32)
    onset = SAMPLE_RATE // 2
    audio[onset] = [1.2, -0.6]
    ceiling = db_to_amplitude(-1)
    limited = limit_mix(audio, SAMPLE_RATE, -1)
    assert np.max(np.abs(limited)) <= ceiling
    assert limited[onset, 0] == pytest.approx(ceiling)
    assert limited[onset, 1] == pytest.approx(-ceiling / 2)
    assert limited[onset - 1, 0] < audio[onset - 1, 0]
    assert limited[onset + 1, 0] < audio[onset + 1, 0]
    np.testing.assert_array_equal(limited[-1], audio[-1])


def test_over_full_scale_premix_and_stems_use_float(tmp_path, monkeypatch):
    def stub_encoder(command, *, check):
        Path(command[-1]).write_bytes(b"offline encoder fixture")

    monkeypatch.setattr(renderer, "run", stub_encoder)
    a = np.zeros((SAMPLE_RATE, 2), dtype=np.float32)
    b = a.copy()
    a[SAMPLE_RATE // 2] = [0.8, -0.8]
    b[SAMPLE_RATE // 2] = [0.6, -0.6]
    prelimit = a + b
    limiter_db = -1.0
    limited = limit_mix(prelimit, SAMPLE_RATE, limiter_db)
    assert renderer._save_audio(tmp_path, {"a": a, "b": b}, prelimit, limited, SAMPLE_RATE,
                                limiter_db, tmp_path / "fixture_encoder")
    mix_wav = tmp_path / "mix.wav"
    assert sf.info(mix_wav).subtype == WAV_SUBTYPE
    assert np.max(np.abs(sf.read(mix_wav)[0])) <= db_to_amplitude(limiter_db)
    paths = [tmp_path / "mix_prelimit.wav", tmp_path / "stems/a.wav", tmp_path / "stems/b.wav"]
    assert all(sf.info(path).subtype == "FLOAT" for path in paths)
    saved_mix, saved_a, saved_b = [sf.read(path, dtype="float32")[0] for path in paths]
    assert saved_mix.max() > 1.0
    np.testing.assert_array_equal(saved_mix, prelimit)
    np.testing.assert_array_equal(saved_a + saved_b, saved_mix)


def test_loudness_calibrates_after_gated_blocks_change():
    time = np.arange(20 * SAMPLE_RATE) / SAMPLE_RATE
    tone = np.sin(2 * np.pi * 985 * time)
    signal = np.column_stack((tone, tone)).astype(np.float32)
    signal[:2 * SAMPLE_RATE] *= db_to_amplitude(-43)
    signal[2 * SAMPLE_RATE:4 * SAMPLE_RATE] *= db_to_amplitude(-56)
    signal[4 * SAMPLE_RATE:] *= db_to_amplitude(-74)
    meter = pyloudnorm.Meter(SAMPLE_RATE)
    target = -26
    tolerance = load_config()["render"]["mixer"]["loudness_calibration_tolerance_lu"]
    once = signal * db_to_amplitude(target - meter.integrated_loudness(signal))
    assert abs(meter.integrated_loudness(once) - target) > tolerance

    stems = {"a": signal * 0.75, "b": signal * 0.25}
    premix = normalize_mix(stems, SAMPLE_RATE, target)
    assert meter.integrated_loudness(premix) == pytest.approx(target, abs=tolerance)
    np.testing.assert_allclose(premix, stems["a"] + stems["b"], rtol=1e-6, atol=1e-7)
