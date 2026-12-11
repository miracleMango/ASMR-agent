"""Synthesize the paired T4 listening set through the SSH tunnel."""

import argparse
import json
from pathlib import Path
import re
from shutil import copyfile, which
from subprocess import run
from tempfile import TemporaryDirectory

import soundfile as sf

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE, WAV_SUBTYPE
from asmr_agent.seeds import derive_seed
from asmr_agent.tools.whisper.cosyvoice_http import CosyVoiceHttpBackend
from asmr_agent.tools.whisper.http_contract import SynthesisMode

_CONFIG = load_config()
_SETTINGS = _CONFIG["whisper"]["bakeoff"]
_ROOT = Path(__file__).resolve().parent.parent
_MODE_LABELS = {
    SynthesisMode.ZERO_SHOT: "零样本克隆",
    SynthesisMode.INSTRUCT: "零样本克隆 + 指令",
}


def run_bakeoff(voice_id: str, output_dir: Path) -> Path:
    if not re.fullmatch(_CONFIG["score"]["id_pattern"], voice_id):
        raise ValueError(f"Invalid voice ID: {voice_id!r}")
    backends = {mode: CosyVoiceHttpBackend(mode=mode) for mode in SynthesisMode}
    for backend in backends.values():
        if voice_id not in backend.health()["voices"]:
            raise ValueError(f"Voice {voice_id!r} is not registered")

    ffmpeg = which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("Install FFmpeg and make its executable available on PATH")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_name = f"summary_{voice_id}.md"
    root_seed = _CONFIG["score"]["meta"]["seed"]
    speed = _CONFIG["score"]["whisper"]["speed"]
    rows = [
        "# CosyVoice2 耳语试听对比",
        "",
        f"语速为 {speed}。同一句的两种方式使用同一个子种子。耗时为服务端推理时间。",
        "",
        "| 方式 | 音色 | 文件名 | 时长（秒） | 耗时（秒） |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    with TemporaryDirectory(dir=output_dir) as temp:
        staging = Path(temp)
        for index, text in enumerate(_SETTINGS["texts"], start=1):
            seed = derive_seed(root_seed, "tts_bakeoff", str(index))
            for mode, backend in backends.items():
                wav = staging / f"{voice_id}_{mode}_{index:02}.wav"
                mp3 = wav.with_suffix(".mp3")
                audio, seconds = backend.synthesize_with_timing(text, voice_id, speed, seed)
                sf.write(wav, audio, SAMPLE_RATE, subtype=WAV_SUBTYPE)
                run([
                    ffmpeg, "-v", "error", "-nostdin", "-i", str(wav),
                    "-q:a", str(_CONFIG["render"]["mixer"]["mp3_quality"]), str(mp3),
                ], check=True)
                rows.append(
                    f"| {_MODE_LABELS[mode]} | {voice_id} | [{wav.name}]({wav.name}) · [MP3]({mp3.name}) "
                    f"| {len(audio) / SAMPLE_RATE:.3f} | {seconds:.3f} |"
                )
        rows.extend(["", "## 句子", ""])
        rows.extend(f"{index}. {text}" for index, text in enumerate(_SETTINGS["texts"], start=1))
        for file in staging.iterdir():
            copyfile(file, output_dir / file.name)

    summary_path = output_dir / summary_name
    summary_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--health", action="store_true", help="Check the service and list registered voices")
    action.add_argument("--voice", metavar="VOICE_ID", help="Synthesize all five sentences in both modes")
    args = parser.parse_args()
    if args.health:
        print(json.dumps(CosyVoiceHttpBackend().health(), ensure_ascii=False))
        return
    output_dir = _ROOT / _CONFIG["paths"]["runs_dir"] / _SETTINGS["output_dir"]
    summary = run_bakeoff(args.voice, output_dir)
    print(summary.read_text(encoding="utf-8"))
    print(summary)


if __name__ == "__main__":
    main()
