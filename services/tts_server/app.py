"""Loopback-only FastAPI entry point for the registered CosyVoice2 voices."""

from collections.abc import Callable
from contextlib import asynccontextmanager
from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Protocol

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.tools.whisper.http_contract import MODE_HEADER, TIMING_HEADER, VERSION_HEADER, SynthesisMode
from .voices import NonBlank, Voice, load_voices

_HERE = Path(__file__).resolve().parent
_CONFIG = load_config()
_SETTINGS = _CONFIG["whisper"]["server"]
_MIN_SPEED, _MAX_SPEED = _CONFIG["score"]["whisper"]["speed_range"]
_CHILD_SEED_LIMIT = 16 ** _CONFIG["random"]["child_seed_hex_digits"]
_DEFAULT_MODE = SynthesisMode(_SETTINGS["default_mode"])
_BEARER = HTTPBearer(auto_error=False)


class TtsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: NonBlank
    voice_id: NonBlank
    speed: float = Field(ge=_MIN_SPEED, le=_MAX_SPEED)
    seed: int = Field(strict=True, ge=0, lt=_CHILD_SEED_LIMIT)


class Engine(Protocol):
    sample_rate: int

    def synthesize(self, text: str, voice: Voice, speed: float, seed: int, mode: SynthesisMode) -> np.ndarray: ...


def _load_engine() -> Engine:
    from .engine import CosyVoiceEngine

    return CosyVoiceEngine(_HERE / _SETTINGS["upstream_path"], _HERE / _SETTINGS["model_path"])


def create_app(
    engine_loader: Callable[[], Engine] = _load_engine, *, voices_path: Path | None = None,
) -> FastAPI:
    """Load the registry and inference model once per server process."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(_HERE.parents[1] / ".env")
        token = os.getenv("TTS_TOKEN")
        if not token:
            raise RuntimeError("Set TTS_TOKEN in the server checkout's .env before launching")
        app.state.token = token.encode("utf-8")
        app.state.voices, app.state.registry_hash = load_voices(voices_path or _HERE / _SETTINGS["voices_path"])
        app.state.engine = engine_loader()
        app.state.inference_lock = Lock()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def verify_token(
        request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_BEARER)],
    ) -> None:
        if credentials is None or not compare_digest(credentials.credentials.encode("utf-8"), request.app.state.token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def version(request: Request, mode: SynthesisMode) -> str:
        parts = [_SETTINGS["upstream_revision"], request.app.state.registry_hash, mode]
        if mode == SynthesisMode.INSTRUCT:
            parts.append(_SETTINGS["instruction"])
        digest = sha256("\n".join(parts).encode("utf-8")).hexdigest()
        return f'{_SETTINGS["model"]}/{_SETTINGS["model_revision"]}/{digest}'

    @app.get("/health", dependencies=[Depends(verify_token)])
    def health(
        request: Request, response: Response, mode: Annotated[SynthesisMode, Header(alias=MODE_HEADER)] = _DEFAULT_MODE,
    ) -> dict:
        response.headers[VERSION_HEADER] = version(request, mode)
        return {"status": "ok", "model": _SETTINGS["model"], "voices": sorted(request.app.state.voices)}

    @app.post("/tts", dependencies=[Depends(verify_token)])
    def tts(
        payload: TtsRequest, request: Request, mode: Annotated[SynthesisMode, Header(alias=MODE_HEADER)] = _DEFAULT_MODE,
    ) -> Response:
        state = request.app.state
        voice = state.voices.get(payload.voice_id)
        if voice is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Voice is not registered")
        with state.inference_lock:
            started = perf_counter()
            audio = state.engine.synthesize(payload.text, voice, payload.speed, payload.seed, mode)
            seconds = perf_counter() - started
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise RuntimeError("CosyVoice2 produced invalid audio")
        with BytesIO() as wav:
            sf.write(wav, audio, state.engine.sample_rate, format="WAV", subtype=_CONFIG["audio"]["wav_subtype"])
            return Response(wav.getvalue(), media_type="audio/wav", headers={
                VERSION_HEADER: version(request, mode), TIMING_HEADER: str(seconds),
            })

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=_SETTINGS["port"], workers=1)
