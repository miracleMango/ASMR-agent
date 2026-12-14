"""Render a resolved score with one caller-provided mono asset per event."""

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.score.schema import Event, Score, Track, TrackType
from . import mixer
from .audio import CHANNELS, DTYPE, LEFT, RIGHT, WAV_SUBTYPE, db_to_amplitude, fade_edges, load_mono
from .distance import DistanceFilter
from .spatial import BLOCK_SAMPLES, HRTF, block_positions, render_motion, render_static

_CONFIG = load_config()
_SAMPLE_RANGE = _CONFIG["audio"]["sample_range"]


def _event_signal(asset: Path | np.ndarray, event: Event, samples: int, sample_rate: int) -> np.ndarray:
    if isinstance(asset, np.ndarray):
        source = np.asarray(asset, dtype=DTYPE)
        if source.ndim != 1 or not np.isfinite(source).all():
            raise ValueError(f"Event {event.id!r} requires a finite, 1-D mono array")
        if np.any((source < _SAMPLE_RANGE[0]) | (source > _SAMPLE_RANGE[1])):
            raise ValueError(f"Event {event.id!r} input array exceeds full scale")
    else:
        source = load_mono(Path(asset), sample_rate)

    # Independent timestamp rounding or resampling can differ by one sample.
    if abs(len(source) - samples) > 1:
        raise ValueError(f"Event {event.id!r} asset has {len(source)} samples, expected {samples}")
    mono = np.empty(samples, dtype=DTYPE)
    count = min(samples, len(source))
    mono[:count] = source[:count] * db_to_amplitude(event.gain_db)
    mono[count:] = 0
    fade_in = min(samples, round(event.fade_in_s * sample_rate))
    fade_out = min(samples, round(event.fade_out_s * sample_rate))
    fade_edges(mono, fade_in, fade_out)
    return mono


def _render_ambience(mono: np.ndarray, event: Event, sample_rate: int) -> np.ndarray:
    # Ambience ignores direction and receives only distance gain and air absorption.
    distance = DistanceFilter(sample_rate, nearfield=False)
    if event.spatial.motion:
        positions = block_positions(event.spatial, len(mono), sample_rate)
        for start, meters in zip(range(0, len(mono), BLOCK_SAMPLES), positions[:, 2], strict=True):
            block = mono[start:start + BLOCK_SAMPLES]
            block[:] = distance.process(block, meters)
    else:
        mono = distance.process(mono, event.spatial.distance_m)
    delay = round(sample_rate * _CONFIG["ambience"]["decorrelation_delay_s"])
    stereo = np.zeros((len(mono) + delay, CHANNELS), dtype=DTYPE)
    stereo[:len(mono), LEFT] = mono
    stereo[delay:, RIGHT] = mono
    return stereo


def _save_audio(
    out_dir: Path,
    stems: Mapping[str, np.ndarray],
    mix_prelimit: np.ndarray,
    mix: np.ndarray,
    sample_rate: int,
    limiter_db: float,
    ffmpeg: Path | None,
) -> bool:
    executable = str(ffmpeg) if ffmpeg is not None else which("ffmpeg")
    if executable is None:
        raise FileNotFoundError("FFmpeg is required for mix.mp3. Install FFmpeg or pass its executable path.")

    # Round the saved ceiling inward to the PCM grid, including on negative peaks.
    full_scale = 1 << (int(WAV_SUBTYPE.removeprefix("PCM_")) - 1)
    pcm_ceiling = np.floor(db_to_amplitude(limiter_db) * full_scale) / full_scale
    low, high = _SAMPLE_RANGE
    if not np.isfinite(mix).all() or mix.min() < low or mix.max() > high:
        raise ValueError(f"mix.wav cannot be written as {WAV_SUBTYPE} without clipping or invalid samples")
    audio_files = {
        Path("mix.wav"): np.clip(mix, -pcm_ceiling, pcm_ceiling),
        Path("mix_prelimit.wav"): mix_prelimit,
        **{Path("stems") / f"{track_id}.wav": audio for track_id, audio in stems.items()},
    }
    use_float = False
    for name, audio in audio_files.items():
        if name != Path("mix.wav"):
            if not np.isfinite(audio).all():
                raise ValueError(f"{name} contains non-finite audio")
            use_float |= bool(audio.min() < low or audio.max() > high)

    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as staging, ThreadPoolExecutor(max_workers=1) as encoder:
        staged = Path(staging)
        sf.write(staged / "mix.wav", audio_files.pop(Path("mix.wav")), sample_rate, subtype=WAV_SUBTYPE)
        mp3 = encoder.submit(run, [
            executable, "-v", "error", "-nostdin", "-i", str(staged / "mix.wav"),
            "-q:a", str(_CONFIG["render"]["mixer"]["mp3_quality"]), str(staged / "mix.mp3"),
        ], check=True)
        for name, audio in audio_files.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            subtype = "FLOAT" if use_float else WAV_SUBTYPE
            sf.write(path, audio, sample_rate, subtype=subtype)
        mp3.result()
        for name in (Path("mix.wav"), *audio_files, Path("mix.mp3")):
            destination = out_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staged / name).replace(destination)
    return use_float


def render(
    score: Score,
    out_dir: Path,
    event_audio: Mapping[tuple[str, str], Path | np.ndarray] | None = None,
    *,
    hrtf_path: Path | None = None,
    ffmpeg: Path | None = None,
    warnings: list[str] | None = None,
    track_cache: Callable[[Track, Callable[[], np.ndarray]], np.ndarray] | None = None,
) -> None:
    """Write mixes and stems for prearranged assets keyed by (track_id, event_id).

    Arrays are mono at the score sample rate. All sources have already undergone
    the §2 asset normalization and any arrangement. Only resolved timestamps
    are used here. asset_refs and onsets_s remain score metadata.
    """
    if event_audio is None:
        raise NotImplementedError("Rendering requires the caller to provide arranged mono assets in event_audio")
    sample_rate = score.meta.sample_rate
    total = round(score.meta.duration_s * sample_rate)
    hrtf = None

    def render_track(track: Track) -> np.ndarray:
        nonlocal hrtf
        if track.type != TrackType.AMBIENCE and hrtf is None:
            hrtf = HRTF(hrtf_path, sample_rate)
        buffer = np.zeros((total, CHANNELS), dtype=DTYPE)
        for event in track.events:
            key = (track.id, event.id)
            resolved = event.resolved
            if resolved is None:
                raise ValueError(f"Missing resolved timing for event {key}")
            if key not in event_audio:
                raise ValueError(f"Missing arranged mono asset for event {key}")
            start = round(resolved.start_s * sample_rate)
            end = round(resolved.end_s * sample_rate)
            samples = end - start
            if abs(round(resolved.duration_s * sample_rate) - samples) > 1:
                raise ValueError(f"Inconsistent resolved duration for event {key}")
            if not samples:
                continue
            mono = _event_signal(event_audio[key], event, samples, sample_rate)
            spatial = event.spatial
            if track.type == TrackType.AMBIENCE:
                rendered = _render_ambience(mono, event, sample_rate)
            elif spatial.motion:
                rendered = render_motion(mono, hrtf, sample_rate, block_positions(spatial, samples, sample_rate))
            else:
                rendered = render_static(
                    mono, hrtf, sample_rate, spatial.azimuth_deg, spatial.elevation_deg, spatial.distance_m,
                )
            # Keep the HRIR and stereo-delay tails past the event within the score buffer.
            count = min(len(rendered), total - start)
            buffer[start:start + count] += rendered[:count]
        return mixer.process_track(buffer, track.params, sample_rate)

    stems = {}
    for track in score.tracks:
        if track_cache is None:
            stems[track.id] = render_track(track)
        else:
            stems[track.id] = track_cache(track, lambda current=track: render_track(current))

    mixer.apply_ducking(stems, score.mix.ducking or [], sample_rate)
    mix_prelimit = mixer.normalize_mix(stems, sample_rate, score.meta.target_lufs)
    mix = mixer.limit_mix(mix_prelimit, sample_rate, score.mix.limiter_db)
    use_float = _save_audio(Path(out_dir), stems, mix_prelimit, mix, sample_rate, score.mix.limiter_db, ffmpeg)
    if use_float and warnings is not None:
        warnings.append("Wrote mix_prelimit.wav and all stems as FLOAT to preserve samples beyond full scale.")
