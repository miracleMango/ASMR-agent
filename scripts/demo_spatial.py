"""Render a 20-second headphone demo using the local SADIE II KU100 measurements."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render import render
from asmr_agent.render.audio import SAMPLE_RATE, WAV_SUBTYPE, normalize_asset
from asmr_agent.run_paths import version_dir
from asmr_agent.score.schema import validate_score
from asmr_agent.seeds import derive_seed


def demo(out_dir: Path | None = None, ffmpeg: Path | None = None) -> Path:
    config = load_config()
    settings = config["render"]["demo"]
    score_id = "demo_spatial"
    track_id, event_id = "brush", "sweep"
    duration = settings["duration_s"]
    end = duration - settings["end_padding_s"]
    side = settings["side_azimuth_deg"]
    far, near = settings["far_distance_m"], settings["near_distance_m"]
    asset_name = "brush_mono.wav"
    score = validate_score({
        "meta": {"id": score_id, "prompt": "轻柔的刷擦声从左耳经正前方绕到右耳，同时由远及近。", "duration_s": duration},
        "tracks": [{
            "id": track_id,
            "type": "trigger",
            "events": [{
                "id": event_id,
                "source": {"category": "brushing", "query": "soft brushing", "density_hz": settings["modulation_hz"]},
                "start_s": 0,
                "end_s": end,
                "fade_in_s": settings["fade_in_s"],
                "fade_out_s": settings["fade_out_s"],
                "spatial": {"azimuth_deg": -side, "distance_m": far, "motion": [
                    {"t": end / 2, "az": 0, "dist": (far + near) / 2},
                    {"t": end, "az": side, "dist": near},
                ]},
                "resolved": {"asset_refs": [asset_name], "start_s": 0, "end_s": end, "duration_s": end},
            }],
        }],
    }, voice_registry=())

    samples = round(end * SAMPLE_RATE)
    rng = np.random.default_rng(derive_seed(score.meta.seed, track_id, event_id))
    fft = np.fft.rfft(rng.standard_normal(samples))
    fft[0] = 0
    fft[1:] /= np.sqrt(np.fft.rfftfreq(samples, d=1 / SAMPLE_RATE)[1:])
    pink = np.fft.irfft(fft, n=samples)
    phase = 2 * np.pi * settings["modulation_hz"] * np.arange(samples) / SAMPLE_RATE
    modulation = 1 - settings["modulation_depth"] * (1 - np.cos(phase)) / 2
    mono = normalize_asset(pink * modulation)

    if out_dir is None:
        out_dir = version_dir(score_id, score.meta.version, ROOT / config["paths"]["runs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_path = out_dir / asset_name
    sf.write(asset_path, mono, SAMPLE_RATE, subtype=WAV_SUBTYPE)
    render(score, out_dir, {(track_id, event_id): asset_path}, ffmpeg=ffmpeg)
    (out_dir / "score.json").write_text(score.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return (out_dir / "mix.wav").resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args()
    print(demo(args.out, args.ffmpeg))
