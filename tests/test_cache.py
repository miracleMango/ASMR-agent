from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha1
from io import BytesIO
import json
import random
import wave

from asmr_agent.cache import Cache, cache_key
from asmr_agent.config import load_config
from asmr_agent.run_paths import version_dir, write_run_log
from asmr_agent.seeds import derive_seed


def _wav(sample):
    stream = BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(48000)
        wav.writeframes(sample.to_bytes(3, "little", signed=True))
    return stream.getvalue()


def test_whisper_key_matches_spec_and_ignores_render_parameters():
    inputs = {"voice_id": "fixture", "text": "下雨了。", "speed": 0.9}
    data = {"tool": "whisper", "backend_name": "fixture", "backend_version": "v1", "seed": 42, **inputs}
    expected = sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()
    assert cache_key("whisper", "fixture", "v1", inputs, 42) == expected
    assert cache_key("whisper", "fixture", "v1", {
        **inputs, "gain_db": 2, "spatial": {"distance_m": 0.25}, "eq": {"lowpass_hz": 4000},
    }, 42) == expected
    assert cache_key("whisper", "fixture", "v2", inputs, 42) != expected
    assert cache_key("whisper", "fixture", "v1", inputs, 43) != expected


def test_cache_read_write_and_log(tmp_path):
    inputs = {"query": "window rain", "mode": "retrieve"}
    root = tmp_path / "cache"
    cache = Cache(root)
    key = cache_key("ambience", "fixture", "v1", inputs, 42)
    assert cache.get("ambience", key) is None
    assert not cache.used_keys

    original = cache.put("ambience", "fixture", "v1", inputs, 42, _wav(1))
    assert original.wav_path == root / "ambience" / f"{key}.wav"
    assert original.wav_path.read_bytes() == _wav(1)
    saved_meta = json.loads(original.wav_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved_meta == original.metadata
    assert saved_meta["backend_version"] == "v1" and saved_meta["query"] == "window rain"
    assert datetime.fromisoformat(saved_meta["created_at"]).utcoffset() is not None

    second_run = Cache(root)
    assert second_run.get("ambience", key) == original
    assert second_run.put("ambience", "fixture", "v1", inputs, 42, _wav(2)) == original
    assert original.wav_path.read_bytes() == _wav(1)
    assert second_run.used_keys == [key]
    out = version_dir("fixture_score", 2, tmp_path / "runs")
    log = write_run_log(out, score_id="fixture_score", version=2, cache=second_run,
                        backends={"ambience": "fixture"}, timings_s={"resolve": 0.2})
    assert log == out / "run_log.json"
    contents = json.loads(log.read_text(encoding="utf-8"))
    assert contents["cache_keys"] == [key]
    assert contents["backends"]["ambience"] == "fixture"
    assert contents["timings_s"]["resolve"] == 0.2


def test_same_cache_key_concurrent_writes(tmp_path):
    def write(sample):
        return Cache(tmp_path).put("ambience", "fixture", "v1", {"query": "rain"}, 7, _wav(sample))

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(write, (1, 2))
    assert first == second
    assert first.wav_path.read_bytes() in (_wav(1), _wav(2))
    assert sorted(path.suffix for path in (tmp_path / "ambience").iterdir()) == [".json", ".wav"]


def test_cache_recovers_missing_metadata(tmp_path):
    cache = Cache(tmp_path)
    inputs = {"query": "rain"}
    original = cache.put("ambience", "fixture", "v1", inputs, 7, _wav(1))
    original.wav_path.with_suffix(".json").unlink()
    assert cache.get("ambience", original.key) is None
    assert cache.put("ambience", "fixture", "v1", inputs, 7, _wav(2)) == original
    assert original.wav_path.read_bytes() == _wav(1)


def test_seed_matches_spec_without_changing_global_random_state():
    state = random.getstate()
    assert derive_seed(42, "wh_main", "w1") == 0x70A175F5
    assert derive_seed(42, "wh_main", "w1") != derive_seed(42, "wh_main", "w2")
    assert random.getstate() == state


def test_explicit_config_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("audio:\n  sample_rate: 48000\n", encoding="utf-8")
    assert load_config(path) == {"audio": {"sample_rate": 48000}}
