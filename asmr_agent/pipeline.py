"""Integrate planning, cached material resolution, layout and versioned rendering."""

from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
from shutil import which
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import soundfile as sf

from .analysis.features import load_librosa_features, write_features
from .analysis.qa import check_quality
from .assets import CachedLibrary, prepared_audio, procedural_audio, store_audio
from .cache import Cache, CacheEntry, cache_key
from .config import load_config
from .planner import Planner
from .render.renderer import render as render_audio
from .run_paths import DEFAULT_RUNS_ROOT, version_dir, write_run_log
from .score.edit_ops import EditResult, EventRef
from .score.layout import WhisperAsset, layout_whispers
from .score.schema import (
    AmbienceMode, AmbienceSource, Event, Resolved, Score, TrackType, TriggerSource, WhisperSource,
    validate_score,
)
from .seeds import derive_seed
from .tools.ambience.resolve import resolve_ambience
from .tools.trigger.arrange import rank_trigger, resolve_trigger
from .tools.trigger.retrieve import AssetLibrary
from .tools.whisper import WhisperBackend, load_backend

_CONFIG = load_config()
_META = _CONFIG["score"]["meta"]
STAGES = ("plan", "resolve", "layout", "render", "features", "qa", "total")


def _git_commit() -> str | None:
    git = which("git")
    if git is not None:
        result = run([git, "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent,
                     capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return result.stdout.strip()
    return None


def whisper_voices(backend: WhisperBackend) -> set[str]:
    health = getattr(backend, "health", None)
    return set(health()["voices"] if health else _CONFIG["planner"]["fallback_voice_ids"])


class Pipeline:
    """One run-local cache and one lazy TTS backend for a generated version."""

    def __init__(
        self, *, runs_root: Path = DEFAULT_RUNS_ROOT, cache: Cache | None = None,
        library: AssetLibrary | None = None, backend_factory: Callable[[], WhisperBackend] = load_backend,
        hrtf_path: Path | None = None, ffmpeg: Path | None = None,
    ) -> None:
        self.runs_root = Path(runs_root)
        self.cache = cache if cache is not None else Cache()
        self.library = CachedLibrary(library if library is not None else AssetLibrary(), self.cache)
        self._backend_factory = backend_factory
        self._hrtf_path = hrtf_path
        venv_ffmpeg = Path(sys.executable).with_name("ffmpeg.exe")
        self._ffmpeg = ffmpeg if ffmpeg is not None else (venv_ffmpeg if venv_ffmpeg.is_file() else None)
        self.warnings: list[str] = []
        self.backends: dict = {}

    @cached_property
    def backend(self) -> WhisperBackend:
        return self._backend_factory()

    def read_score(self, path: Path, *, allow_new_voices: bool = False) -> tuple[Score, set[str]]:
        """Validate a score using configured and previously used registered voices."""
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        log = path.parent / "run_log.json"
        voices = set(_CONFIG["planner"]["fallback_voice_ids"])
        if log.is_file():
            voices.update(json.loads(log.read_text(encoding="utf-8")).get("voice_ids", ()))
        # A standalone resolved score can be replayed using its cached voice metadata.
        for track in document.get("tracks", ()):
            for event in track.get("events", ()):
                if track.get("type") == TrackType.WHISPER and event.get("resolved"):
                    for key in event["resolved"]["asset_refs"]:
                        entry = self.cache.get("whisper", key)
                        if entry is not None:
                            voices.add(entry.metadata["voice_id"])
        if allow_new_voices and any(
            event.get("source", {}).get("voice_id") not in voices
            for track in document.get("tracks", ()) if track.get("type") == TrackType.WHISPER
            for event in track.get("events", ())
        ):
            voices.update(whisper_voices(self.backend))
        return validate_score(document, voice_registry=voices), voices

    def _whisper(self, source: WhisperSource, seed: int, exclude: Collection[str]) -> CacheEntry:
        backend = self.backend
        if source.voice_id not in whisper_voices(backend):
            raise ValueError(f"Voice {source.voice_id!r} is not registered on {backend.name}")
        inputs = source.model_dump()
        version = backend.version
        key = cache_key("whisper", backend.name, version, inputs, seed)
        if key in exclude:
            raise ValueError("The only whisper result was excluded; change its text, voice or speed.")
        return store_audio(self.cache, "whisper", backend.name, version, inputs, seed,
                           lambda: backend.synthesize(source.text, source.voice_id, source.speed, seed))

    def _previous_whisper(self, ref: EventRef, resolved: Resolved) -> CacheEntry:
        if len(resolved.asset_refs) == 1:
            entry = self.cache.get("whisper", resolved.asset_refs[0])
            if entry is not None:
                return entry
        raise FileNotFoundError(f"Missing cached whisper for {ref}; resolve its source before rendering.")

    def generate(
        self, prompt: str, duration_s: float = _META["duration_s"], seed: int = _META["seed"],
        *, score_id: str | None = None,
        planner_factory: Callable[..., Planner] = Planner,
    ) -> Path:
        start = perf_counter()
        voices = whisper_voices(self.backend)
        planner = planner_factory(voice_registry=voices, runs_root=self.runs_root)
        score = planner.plan(prompt, duration_s, seed, score_id=score_id)
        destination = version_dir(score.meta.id, score.meta.version, self.runs_root)
        planner_log = json.loads((destination / "run_log.json").read_text(encoding="utf-8"))
        self.warnings.extend(planner_log["warnings"])
        self.render(score, destination, voice_registry=voices, started=start, planner_log=planner_log["planner"])
        return destination

    def render(
        self, score: Score, out_dir: Path, *, voice_registry: Collection[str],
        edit: EditResult | None = None, started: float | None = None, planner_log: dict | None = None,
    ) -> None:
        start = perf_counter() if started is None else started
        timings = dict.fromkeys(STAGES, 0.0)
        timings["plan"] = perf_counter() - start if planner_log is not None else 0.0
        try:
            self._render(score.model_copy(deep=True), out_dir, voice_registry, edit, start, timings, planner_log)
        except Exception as error:
            timings["total"] = perf_counter() - start
            if planner_log is not None:
                self.warnings.append(f"{type(error).__name__}: {error}")
                self._log(out_dir, score, voice_registry, timings, planner_log)
            raise

    def _log(
        self, out_dir: Path, score: Score, voice_registry: Collection[str],
        timings: dict[str, float], planner_log: dict | None,
    ) -> None:
        api_calls = {"planner": (planner_log or {}).get("attempts", 0),
                     "tts": getattr(self.__dict__.get("backend"), "request_count", 0)}
        write_run_log(
            out_dir, score_id=score.meta.id, version=score.meta.version, cache=self.cache,
            git_commit=_git_commit(), planner=planner_log, backends=self.backends, timings_s=timings,
            warnings=self.warnings, api_calls=api_calls, voice_ids=sorted(voice_registry),
        )

    def _render(
        self, score: Score, out_dir: Path, voice_registry: Collection[str], edit: EditResult | None,
        start: float, timings: dict[str, float], planner_log: dict | None,
    ) -> None:
        events = {(track.id, event.id): event for track in score.tracks for event in track.events}
        if edit is None:
            resolve_refs = {ref for ref, event in events.items() if event.resolved is None}
            layout_refs = resolve_refs.copy()
            previous = {}
            excludes = {}
            # A partially resolved hand-edited score can shift later whispers.
            for track in score.tracks:
                if track.type != TrackType.WHISPER:
                    continue
                affected = [event.start_s for event in track.events if (track.id, event.id) in resolve_refs]
                if affected:
                    first = min(affected)
                    for event in track.events:
                        if event.start_s >= first and event.resolved is not None:
                            ref = (track.id, event.id)
                            layout_refs.add(ref)
                            previous[ref] = event.resolved
        else:
            resolve_refs = set(edit.resolve_events) if edit.needs_resolve else set()
            layout_refs = set(edit.layout_events) if edit.needs_layout else set()
            previous = edit.previous_resolved
            excludes = edit.excluded_assets
        seeds = {ref: derive_seed(score.meta.seed, *ref) for ref in events}
        whispers = {}
        arranged = {}
        clips = {}

        if resolve_refs:
            phase = perf_counter()
            self.library.allow_retrieval = True
            try:
                for ref, event in sorted(events.items(), key=lambda item: (item[0][0], item[1].start_s)):
                    if ref not in resolve_refs:
                        continue
                    seed = seeds[ref]
                    excluded = excludes.get(ref, ())
                    source = event.source
                    if isinstance(source, WhisperSource):
                        prior = previous.get(ref)
                        if prior is not None and any(key in excluded for key in prior.asset_refs):
                            raise ValueError("The only whisper result was excluded; change its text, voice or speed.")
                        whispers[ref] = self._whisper(source, seed, excluded)
                    elif isinstance(source, TriggerSource):
                        self.library.tool = "trigger"
                        rank_trigger(source, self.library, seed, excluded)
                    elif source.mode == AmbienceMode.RETRIEVE:
                        self.library.tool = "ambience"
                        matches, warnings = self.library.rank(
                            source.query, kind="loop", k=1, seed=seed, excluded_assets=excluded,
                        )
                        self.warnings.extend(warnings)
                        if not matches:
                            raise LookupError(f"No ambience loop available for {ref}")
                        clips[ref] = matches[0].clip_id
                    else:
                        arranged[ref] = procedural_audio(self.cache, event, seed, exclude=excluded).wav_path
            finally:
                self.library.allow_retrieval = False
            timings["resolve"] = perf_counter() - phase

        if layout_refs:
            phase = perf_counter()
            whisper_layout = {}
            for ref, event in events.items():
                if ref not in layout_refs:
                    continue
                seed = seeds[ref]
                prior = previous.get(ref) if ref not in resolve_refs else None
                source = event.source
                if isinstance(source, WhisperSource):
                    entry = whispers.get(ref)
                    if entry is None:
                        if prior is None:
                            raise ValueError(f"Missing prior whisper resolution for {ref}")
                        entry = self._previous_whisper(ref, prior)
                    whisper_layout[ref] = WhisperAsset(entry.key, sf.info(entry.wav_path).duration)
                elif isinstance(source, TriggerSource):
                    self.library.tool = "trigger"
                    arranged[ref], event.resolved = resolve_trigger(
                        event, seed=seed, library=self.library, previous_resolved=prior,
                        excluded_assets=excludes.get(ref, ()),
                    )
                else:
                    refs = prior.asset_refs if prior is not None else []
                    if ref in clips:
                        refs = [clips[ref]]
                    event.resolved = Resolved(asset_refs=refs, start_s=event.start_s, end_s=event.end_s,
                                              duration_s=event.end_s - event.start_s,
                                              warnings=prior.warnings if prior is not None else [])
            score, warnings = layout_whispers(score, whisper_layout, whisper_layout.keys(),
                                               voice_registry=voice_registry)
            self.warnings.extend(warnings)
            timings["layout"] = perf_counter() - phase

        phase = perf_counter()
        for track in score.tracks:
            for event in track.events:
                ref = (track.id, event.id)
                resolved = event.resolved
                if resolved is None:
                    raise ValueError(f"Missing resolved timing for {ref}; resolve before rendering")
                if track.type == TrackType.WHISPER:
                    entry = self._previous_whisper(ref, resolved)
                    self.backends.setdefault("whisper", {})
                    self.backends["whisper"][entry.metadata["backend_name"]] = entry.metadata["backend_version"]
                    arranged[ref] = entry.wav_path
                elif track.type == TrackType.TRIGGER:
                    self.backends["trigger"] = _CONFIG["library"]["clap_model"]
                    self.library.tool = "trigger"

                    def trigger_waveform():
                        if ref in arranged:
                            return arranged[ref]
                        audio, event.resolved = resolve_trigger(event, seed=seeds[ref], library=self.library)
                        return audio

                    arranged[ref] = prepared_audio(self.library, event, seeds[ref], trigger_waveform).wav_path
                else:
                    source = event.source
                    assert isinstance(source, AmbienceSource)
                    self.backends.setdefault("ambience", set()).add(source.mode.value)
                    if ref not in arranged:
                        self.library.tool = "ambience"
                        timed = event.model_copy(update={"start_s": resolved.start_s, "end_s": resolved.end_s})
                        if source.mode == AmbienceMode.PROCEDURAL:
                            arranged[ref] = procedural_audio(self.cache, timed, seeds[ref]).wav_path
                        else:
                            if not resolved.asset_refs:
                                raise ValueError(f"Missing cached ambience clip for {ref}")
                            def ambience_waveform():
                                audio, event.resolved = resolve_ambience(
                                    timed, seed=seeds[ref], library=self.library, previous_resolved=resolved,
                                )
                                return audio

                            arranged[ref] = prepared_audio(self.library, event, seeds[ref], ambience_waveform).wav_path
                self.warnings.extend(f"{ref[0]}/{ref[1]}: {warning}" for warning in event.resolved.warnings)

        if "ambience" in self.backends:
            self.backends["ambience"] = sorted(self.backends["ambience"])
        self.backends["hrtf"] = (self._hrtf_path.name if self._hrtf_path else _CONFIG["render"]["spatial"]["hrtf"]
                                 ) if any(t.type != TrackType.AMBIENCE for t in score.tracks) else None
        out_dir.mkdir(parents=True, exist_ok=True)
        # Everything after the track insert chain depends on other tracks.
        # Cache lossless, pre-ducking stems and always re-run the complete mix.
        sofa = self._hrtf_path or (Path(__file__).resolve().parents[1] / _CONFIG["paths"]["hrtf_dir"]
                                   / _CONFIG["render"]["spatial"]["sofa_filename"])
        sofa_hash = None

        def cached_track(track, produce):
            nonlocal sofa_hash
            if track.type != TrackType.AMBIENCE and sofa_hash is None:
                sofa_hash = sha256(sofa.read_bytes()).hexdigest()
            inputs = dict(track=track.model_dump(mode="json"), duration_s=score.meta.duration_s,
                          audio=_CONFIG["audio"], render=_CONFIG["render"],
                          sofa=None if track.type == TrackType.AMBIENCE else sofa_hash,
                          assets=[arranged[track.id, event.id].stem for event in track.events])
            entry = store_audio(self.cache, "stem", "pre_ducking", _CONFIG["layout"]["cache_version"],
                                inputs, score.meta.seed, produce)
            return sf.read(entry.wav_path, dtype=_CONFIG["audio"]["dtype"], always_2d=True)[0]

        with TemporaryDirectory(dir=out_dir) as tmp, ThreadPoolExecutor(max_workers=1) as worker:
            stage = Path(tmp)
            feature_imports = worker.submit(load_librosa_features)
            try:
                render_audio(score, stage, arranged, hrtf_path=self._hrtf_path, ffmpeg=self._ffmpeg,
                             warnings=self.warnings, track_cache=cached_track)
            finally:
                timings["render"] = perf_counter() - phase
            (stage / "score.json").write_text(score.model_dump_json(indent=2) + "\n", encoding="utf-8")
            # Both analyses read immutable WAVs. Their elapsed times overlap.
            def analyze_quality():
                started = perf_counter()
                report = check_quality(score, stage)
                return report["warnings"], perf_counter() - started

            qa = worker.submit(analyze_quality)
            phase = perf_counter()
            feature_imports.result()
            write_features(score, stage)
            timings["features"] = perf_counter() - phase
            warnings, timings["qa"] = qa.result()
            self.warnings.extend(warnings)
            timings["total"] = perf_counter() - start
            self._log(stage, score, voice_registry, timings, planner_log)
            for artifact in stage.rglob("*"):
                if artifact.is_file() and artifact.name != "run_log.json":
                    destination = out_dir / artifact.relative_to(stage)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    artifact.replace(destination)
            (stage / "run_log.json").replace(out_dir / "run_log.json")
