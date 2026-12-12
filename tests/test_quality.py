import numpy as np
import pyloudnorm
import pytest
import soundfile as sf

from asmr_agent.analysis.qa import _PCM_STEP, _click_count, check_quality
from asmr_agent.render.audio import SAMPLE_RATE, WAV_SUBTYPE, db_to_amplitude
from asmr_agent.score.schema import Resolved, validate_score


def test_click_counts_transients_outside_known_onsets(example_score):
    track = example_score.tracks[-1]
    event = track.events[0]
    event.resolved = Resolved(asset_refs=["clip"], start_s=1, end_s=2, duration_s=1, onsets_s=[1])
    samples = np.zeros((2 * SAMPLE_RATE, 2), dtype=np.float32)
    samples[SAMPLE_RATE] = 0.5
    assert _click_count(samples, track, SAMPLE_RATE) == 0
    samples[SAMPLE_RATE + SAMPLE_RATE // 4] = _PCM_STEP
    assert _click_count(samples, track, SAMPLE_RATE) == 0
    samples[SAMPLE_RATE + SAMPLE_RATE // 2, 0] = 0.5
    assert _click_count(samples, track, SAMPLE_RATE) == 2


def test_limited_loudness_is_a_warning(score_data, voices, tmp_path):
    score_data["meta"]["duration_s"] = 20
    score_data["tracks"] = score_data["tracks"][:1]
    score_data["mix"]["ducking"] = []
    track = score_data["tracks"][0]
    event = track["events"][0]
    event["end_s"] = 20
    event["resolved"] = dict(asset_refs=[], start_s=0, end_s=20, duration_s=20)
    score = validate_score(score_data, voice_registry=voices)
    t = np.arange(20 * SAMPLE_RATE) / SAMPLE_RATE
    tone = np.sin(2 * np.pi * 440 * t)
    prelimit = np.column_stack((tone, tone))
    meter = pyloudnorm.Meter(SAMPLE_RATE)
    prelimit *= db_to_amplitude(score.meta.target_lufs - meter.integrated_loudness(prelimit))
    stems = tmp_path / "stems"
    stems.mkdir()
    sf.write(stems / f"{track['id']}.wav", prelimit, SAMPLE_RATE, subtype=WAV_SUBTYPE)
    sf.write(tmp_path / "mix_prelimit.wav", prelimit, SAMPLE_RATE, subtype=WAV_SUBTYPE)
    sf.write(tmp_path / "mix.wav", prelimit * db_to_amplitude(-2), SAMPLE_RATE, subtype=WAV_SUBTYPE)
    report = check_quality(score, tmp_path)
    assert report["passed"]
    assert report["warnings"]
    loudness = report["checks"]["loudness"]
    assert loudness["prelimit_lufs"] == pytest.approx(score.meta.target_lufs, abs=0.01)
    assert loudness["limiter_delta_lu"] == pytest.approx(-2, abs=0.01)
