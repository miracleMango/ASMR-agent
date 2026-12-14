"""Offline 20 s binaural comparison. Measurements use the persisted PCM mixes.

For discrete sounds compare the two attack windows across each gap. For a
texture compare the flanks of each actual overlap. The reference level is
their pooled RMS. Dips are positive dB losses at the midpoint (one analysis
frame, silence floored to one PCM step). Tail roughness is the RMS of
successive linear RMS differences, normalized by whole-file RMS.
"""

from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from asmr_agent.analysis.qa import check_quality
from asmr_agent.config import load_config
from asmr_agent.render.audio import DB_PER_DECADE, DTYPE, SAMPLE_RATE as SR, WAV_SUBTYPE
from asmr_agent.render.renderer import render
from asmr_agent.score.schema import Event, Resolved, Score, Track
from asmr_agent.seeds import derive_seed
from asmr_agent.tools.event_audio import fit_sample_range
from asmr_agent.tools.trigger.arrange import _onsets, resolve_trigger
from asmr_agent.tools.trigger.boundaries import samples
from asmr_agent.tools.trigger.clap import ClapEncoder
from asmr_agent.tools.trigger.retrieve import AssetLibrary
from asmr_agent.tools.trigger.texture import descriptors

CONFIG = load_config()
DEMO = CONFIG["trigger"]["ab_demo"]
TEXTURE = CONFIG["trigger"]["texture"]
OUT = ROOT / CONFIG["paths"]["runs_dir"] / "t3_v2_ab_demo"
PCM_STEP = 1 / (1 << (int(WAV_SUBTYPE.removeprefix("PCM_")) - 1))


def legacy(event, library, seed):
    timing, selection = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(selection)
    onsets = _onsets(event, event.source, np.random.default_rng(timing))
    matches, warnings = library.rank(event.source.query, category=event.source.category,
                                     kind="oneshot", seed=seed, k=len(library.index))
    # Take the best match per recording first, then rotate across the top sources.
    sources = {}
    for match in matches:
        sources.setdefault(match.freesound_id, []).append(match.clip_id)
    pool = list(sources)[:CONFIG["trigger"]["retrieval_count"]]
    audio = np.zeros(samples(event.end_s), dtype=DTYPE)
    previous = None
    refs = []
    for onset in onsets:
        choices = [sid for sid in pool if sid != previous] or pool
        previous = rng.choice(choices)
        ref = str(rng.choice(sources[previous]))
        refs.append(ref)
        start = samples(onset)
        length = min(samples(DEMO["legacy_clip_s"]), len(audio) - start)
        hit = library.load(ref)[:length].copy()
        fade = min(len(hit), samples(DEMO["legacy_fade_s"]))
        hit[-fade:] *= np.linspace(1, 0, fade, dtype=DTYPE)
        audio[start:start + len(hit)] += hit
    resolved = Resolved(start_s=0, end_s=event.end_s, duration_s=event.end_s,
                        onsets_s=onsets, asset_refs=refs, warnings=warnings)
    fit_sample_range(audio, resolved)
    return audio, resolved


def boundaries(resolved, joins):
    width = samples(DEMO["boundary_window_s"])
    if resolved.onsets_s is None:
        for join in joins:
            yield join.start - width, join.start + join.length, join.start + join.length // 2
    else:
        starts = list(map(samples, resolved.onsets_s))
        for left, right in zip(starts, starts[1:]):
            yield left, right, (left + right) // 2


def _rms(audio, axis=None):
    return np.sqrt(np.mean(np.square(audio, dtype=np.float64), axis=axis))


def measure(wav, resolved, joins, library, qa):
    stereo, rate = sf.read(wav, dtype=DTYPE.name, always_2d=True)
    if rate != SR or stereo.shape != (samples(DEMO["duration_s"]), CONFIG["audio"]["output_channels"]):
        raise ValueError(f"Invalid output format in {wav}")
    width = samples(DEMO["boundary_window_s"])
    frame = samples(TEXTURE["frame_s"])
    jumps, dips = [], []

    def spectrum(segment):
        return np.mean([descriptors(ear)[:, :TEXTURE["num_log_bands"]].mean(axis=0)
                        for ear in segment.T], axis=0)

    for left, right, center in boundaries(resolved, joins):
        if left < 0 or right + width > len(stereo):
            continue
        a, b = stereo[left:left + width], stereo[right:right + width]
        jumps.append(np.linalg.norm(spectrum(a) - spectrum(b)))
        ref = _rms(np.concatenate((a, b)))
        middle = _rms(stereo[center - frame // 2:center + frame // 2])
        dips.append(max(0, DB_PER_DECADE * np.log10(max(PCM_STEP, ref) / max(PCM_STEP, middle))))
    hop = samples(DEMO["tail_hop_s"])
    tail = _rms(stereo[-width:].reshape(-1, hop, stereo.shape[1]), axis=(1, 2))
    ids = sorted(set(map(int, library.index.loc[resolved.asset_refs, "freesound_id"])))
    return dict(unique_sources=len(ids), source_ids=ids, boundaries=len(jumps),
                seam_spec_jump=float(np.mean(jumps)) if jumps else None,
                seam_rms_dip_db=float(np.mean(dips)) if dips else None,
                tail_roughness=float(_rms(np.diff(tail)) / _rms(stereo)),
                clicks=sum(qa["checks"]["clicks"]["by_track"].values()), qa_passed=qa["passed"],
                wav=wav.name, asset_refs=list(dict.fromkeys(resolved.asset_refs)))


def scene(category, query, library, version):
    modern = version == "v2"
    duration = DEMO["duration_s"]
    event = Event(id=category, start_s=0, end_s=duration,
                  source=dict(category=category, query=query, density_hz=DEMO["density_hz"],
                              variation=DEMO["variation"]),
                  spatial=dict(azimuth_deg=DEMO["azimuth_deg"], distance_m=DEMO["distance_m"]),
                  fade_in_s=DEMO["fade_in_s"] if modern else CONFIG["library"]["slicing"]["edge_fade_in_s"],
                  fade_out_s=DEMO["fade_out_s"] if modern else DEMO["legacy_fade_s"])
    track = Track(id="trigger", type="trigger", events=[event],
                  params=dict(reverb_send=DEMO["reverb_send"] if modern else 0))
    score = Score(meta=dict(id=category, prompt=query, duration_s=duration), tracks=[track])
    seed = derive_seed(score.meta.seed, track.id, event.id)
    joins = []
    if modern:
        audio, event.resolved = resolve_trigger(event, seed=seed, library=library, seams=joins)
    else:
        audio, event.resolved = legacy(event, library, seed)
    suffix = "v2_seamless" if modern else "v1_legacy"
    wav = OUT / f"{category}_{suffix}.wav"
    with TemporaryDirectory(dir=OUT) as temporary:
        stage = Path(temporary)
        render(score, stage, {(track.id, event.id): audio}, ffmpeg=Path(sys.executable).with_name("ffmpeg.exe"))
        qa = check_quality(score, stage)
        (stage / "mix.wav").replace(wav)
    return measure(wav, event.resolved, joins, library, qa)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CONFIG["library"]["clap_cpu_threads"])
    library = AssetLibrary(ROOT / CONFIG["paths"]["library_dir"], encode_text=ClapEncoder(offline=True).text)
    metrics = {}
    print("category version unique_sources seam_spec_jump seam_rms_dip_db tail_roughness clicks")
    for category, query in DEMO["queries"].items():
        metrics[category] = {}
        for version in ("v1", "v2"):
            result = scene(category, query, library, version)
            metrics[category][version] = result
            print(category, version, *(result[key] for key in (
                "unique_sources", "seam_spec_jump", "seam_rms_dip_db", "tail_roughness", "clicks"
            )), flush=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(any(not case["v2"]["qa_passed"] for case in metrics.values()))


if __name__ == "__main__":
    raise SystemExit(main())
