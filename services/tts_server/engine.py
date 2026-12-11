"""Adapter for the pinned CosyVoice2 non-streaming inference path."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from asmr_agent.config import load_config
from asmr_agent.seeds import derive_seed
from asmr_agent.tools.whisper.http_contract import SynthesisMode
from .voices import Voice

_SETTINGS = load_config()["whisper"]["server"]
_END_OF_PROMPT = "<|endofprompt|>"


class _SeededInference(TorchFunctionMode):
    """Route CosyVoice2 sampling and vocoder noise to request-local generators."""

    def __init__(self, seed: int):
        self._seed = seed
        self._generators: dict[torch.device, torch.Generator] = {}

    def _generator(self, device) -> torch.Generator:
        device = torch.device(device)
        if device not in self._generators:
            self._generators[device] = torch.Generator(device=device).manual_seed(self._seed)
        return self._generators[device]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func in (torch.rand, torch.randn):
            kwargs.setdefault("generator", self._generator(kwargs.get("device") or torch.get_default_device()))
        elif func in (torch.multinomial, torch.Tensor.multinomial, torch.Tensor.uniform_, torch.Tensor.normal_):
            source = args[0] if args else kwargs["input"]
            kwargs.setdefault("generator", self._generator(source.device))
        elif func is torch.randn_like:
            # torch.randn_like has no generator argument in the pinned PyTorch.
            output = torch.empty_like(*args, **kwargs)
            return output.normal_(generator=self._generator(output.device))
        return func(*args, **kwargs)


class CosyVoiceEngine:
    def __init__(self, upstream_dir: Path, model_dir: Path):
        if not upstream_dir.is_dir() or not model_dir.is_dir():
            raise FileNotFoundError("Install the pinned CosyVoice source and model as described in the server README")
        if not torch.cuda.is_available():
            raise RuntimeError("CosyVoice2 requires a working CUDA device on this server")
        sys.path[:0] = [str(upstream_dir), str(upstream_dir / "third_party" / "Matcha-TTS")]
        from cosyvoice.cli.cosyvoice import CosyVoice2

        self._cosyvoice = CosyVoice2(str(model_dir))
        self.sample_rate = self._cosyvoice.sample_rate

    def synthesize(self, text: str, voice: Voice, speed: float, seed: int, mode: SynthesisMode) -> np.ndarray:
        if mode == SynthesisMode.INSTRUCT:
            prompt = _SETTINGS["instruction"] + _END_OF_PROMPT
            infer = self._cosyvoice.inference_instruct2
        else:
            prompt = voice.ref_text
            infer = self._cosyvoice.inference_zero_shot

        model = self._cosyvoice.model
        original_llm_job = model.llm_job

        def llm_job(*args, **kwargs):
            # Torch modes are thread-local. CosyVoice starts a thread per text chunk.
            with llm_rng:
                return original_llm_job(*args, **kwargs)

        llm_rng = _SeededInference(derive_seed(seed, "cosyvoice2", "llm"))
        model.llm_job = llm_job  # The HTTP service holds the inference lock.
        try:
            with _SeededInference(derive_seed(seed, "cosyvoice2", "vocoder")):
                chunks = [
                    frame["tts_speech"].detach().cpu().numpy().reshape(-1)
                    for frame in infer(text, prompt, str(voice.ref_wav), stream=False, speed=speed)
                ]
        finally:
            model.llm_job = original_llm_job
        if not chunks:
            raise RuntimeError("CosyVoice2 returned no speech")
        return np.concatenate(chunks).astype(np.float32, copy=False)
