"""Generate and repair a score using DeepSeek JSON mode."""

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.resources import files
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, ConflictError, InternalServerError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from asmr_agent.cache import Cache
from asmr_agent.config import load_config
from asmr_agent.run_paths import DEFAULT_RUNS_ROOT, version_dir, write_run_log
from asmr_agent.score import Score, export_json_schema, validate_score
from asmr_agent.score.schema import Meta, TriggerCategory

from .lint import lint_score

_CONFIG = load_config()
_PLANNER = _CONFIG["planner"]
_META = _CONFIG["score"]["meta"]
_PROMPTS = files(__package__).joinpath("prompts")


@dataclass
class PlannerContext:
    user_profile: str = ""
    strategy_rules: list[str] = field(default_factory=list)


class PlannerError(RuntimeError):
    def __init__(self, reason: str, attempts_dir: Path):
        super().__init__(f"{reason}\n原始输出目录：{attempts_dir}")
        self.attempts_dir = attempts_dir


def _messages(
    meta: Meta, voices: tuple[str, ...], context: PlannerContext | None
) -> list[ChatCompletionMessageParam]:
    lint = _PLANNER["lint"]
    min_dist, max_dist = lint["whisper_distance_m_range"]
    guide = _PROMPTS.joinpath("asmr_guidelines.md").read_text(encoding="utf-8")
    if context and context.strategy_rules:
        guide += "\n\n实验策略规则\n" + "\n".join(context.strategy_rules)
    if context and context.user_profile:
        guide += "\n\n用户偏好\n" + context.user_profile

    schema = json.dumps(export_json_schema(for_planner=True), ensure_ascii=False)
    example = json.loads(_PROMPTS.joinpath("score_example.json").read_text(encoding="utf-8"))
    for track in example["tracks"]:
        if track["type"] == "whisper":
            for event in track["events"]:
                event["source"]["voice_id"] = voices[0]

    system = (
        "你是中文双耳 ASMR 乐谱规划器。只输出一个 json 对象，不要代码围栏或说明。"
        "从请求中原样写入 meta 的 id、prompt、duration_s、seed、version 和 language。\n\n"
        "乐谱字段说明（自动导出的 JSON Schema）\n"
        f"{schema}\n"
        "所有事件起止时间是绝对秒数，同一耳语或触发音音轨的事件不能重叠。"
        "运动关键帧 t 相对事件起点且不得超出事件；方位角负值朝左，正值朝右。"
        "每个 source 须与所在音轨类型匹配，任何事件都不能输出 resolved。\n\n"
        f"{guide}\n\n"
        f"请按每秒最多 {lint['whisper_max_chars_per_second']:g} 个非空白字符（含标点）给耳语安排时间。"
        f"耳语距离须在 {min_dist:g}–{max_dist:g} m，同时活跃的触发音轨最多 {lint['max_active_trigger_tracks']} 条。"
        f"环境距离宜至少 {lint['ambience_min_distance_m']:g} m，开头 {lint['ambience_only_intro_s']:g} 秒只安排环境音，"
        f"耳语总时长宜不超过 {lint['whisper_max_duration_ratio']:.0%}。\n\n"
        f"可用音色：{json.dumps(voices, ensure_ascii=False)}\n"
        f"触发音分类：{json.dumps([category.value for category in TriggerCategory], ensure_ascii=False)}\n\n"
        f"完整 json 示例（时长和内容以实际请求为准）：\n{json.dumps(example, ensure_ascii=False)}"
    )
    request = meta.model_dump_json(include={"id", "prompt", "duration_s", "seed", "version", "language"})
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def _deepseek_client() -> OpenAI:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("请在 .env 中配置 DEEPSEEK_API_KEY。")
    return OpenAI(
        api_key=key,
        base_url=os.getenv("DEEPSEEK_BASE_URL") or _PLANNER["base_url"],
        timeout=_PLANNER["timeout_s"],
        # 整个重试预算由规划器管理，每次请求对应一个原始输出文件。
        max_retries=0,
    )


class Planner:
    def __init__(
        self,
        *,
        client: OpenAI | None = None,
        voice_registry: Iterable[str] | None = None,
        runs_root: Path = DEFAULT_RUNS_ROOT,
    ) -> None:
        if client is None:
            load_dotenv()
        self._client = client
        self._model = os.getenv("DEEPSEEK_MODEL") or _PLANNER["model"]
        voices = _PLANNER["fallback_voice_ids"] if voice_registry is None else voice_registry
        self._voices = tuple(sorted(set(voices)))
        if not self._voices:
            raise ValueError("规划器需要至少一个已注册的音色。")
        self._runs_root = Path(runs_root)

    def plan(
        self,
        prompt: str,
        duration_s: float = _META["duration_s"],
        seed: int = _META["seed"],
        context: PlannerContext | None = None,
        *,
        score_id: str | None = None,
    ) -> Score:
        started_at = perf_counter()
        # 提前分配 ID，使没有有效乐谱的尝试也能写入对应 run 目录。
        meta = Meta(id=score_id if score_id is not None else f"plan_{uuid4().hex}",
                    prompt=prompt, duration_s=duration_s, seed=seed)
        out_dir = version_dir(meta.id, meta.version, self._runs_root)
        attempts_dir = out_dir.parent / "planner_attempts"
        initial_messages = _messages(meta, self._voices, context)
        messages = initial_messages
        temperature = _PLANNER["temperature"]
        attempts = 0
        prompt_tokens = completion_tokens = 0
        usage_complete = True
        warnings: list[str] = []
        score: Score | None = None
        reason = ""

        client_context = _deepseek_client() if self._client is None else nullcontext(self._client)
        with client_context as client:
            attempts_dir.mkdir(parents=True)
            for attempts in range(1, _PLANNER["max_attempts"] + 1):
                raw_path = attempts_dir / f"attempt_{attempts:02d}.txt"
                try:
                    # SDK 的公开 post 接口保留鉴权和错误处理。此路径不加载聊天流式解析器。
                    response = client.post(
                        "/chat/completions",
                        cast_to=ChatCompletion,
                        body={
                            "model": self._model,
                            "temperature": temperature,
                            "max_tokens": _PLANNER["max_tokens"],
                            "response_format": {"type": "json_object"},
                            "messages": messages,
                        },
                    )
                except APIError as exc:
                    raw_path.write_bytes(b"")
                    usage_complete = False
                    reason = type(exc).__name__
                    status = getattr(exc, "status_code", None)
                    if status is not None:
                        reason += f" (HTTP {status})"
                    if not isinstance(exc, (APIConnectionError, RateLimitError, ConflictError, InternalServerError)):
                        break
                    continue

                if response.usage is None:
                    usage_complete = False
                else:
                    prompt_tokens += response.usage.prompt_tokens
                    completion_tokens += response.usage.completion_tokens

                choice = response.choices[0] if response.choices else None
                raw = (choice.message.content or "") if choice else ""
                raw_path.write_bytes(raw.encode("utf-8"))
                try:
                    if not raw.strip():
                        raise ValueError("返回内容为空，请重新输出完整的 json 乐谱。")
                    if choice.finish_reason == "length":
                        raise ValueError("返回内容达到 token 上限，请压缩事件描述并输出完整的 json 乐谱。")
                    document = json.loads(raw)
                    if not isinstance(document, dict):
                        raise ValueError("乐谱 json 的顶层必须是对象。")
                    candidate = validate_score(document, voice_registry=self._voices, allow_resolved=False)
                    for name in ("id", "prompt", "seed", "duration_s", "version", "language"):
                        if getattr(candidate.meta, name) != getattr(meta, name):
                            raise ValueError(f"meta.{name} 与初始请求不一致，请原样复制该值。")
                    issues = lint_score(candidate)
                    errors = [str(issue) for issue in issues if issue.severity == "error"]
                    if errors:
                        raise ValueError("领域规则错误\n" + "\n".join(errors))
                except ValueError as exc:
                    # 修复提示保留上次原文和校验错误，始终重发原始请求以保留目标。
                    reason = str(exc)
                    messages = list(initial_messages)
                    if raw.strip():
                        messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": f"请修正以下错误并重发完整 json：\n{reason}"})
                    continue

                warnings = [str(issue) for issue in issues if issue.severity == "warning"]
                score = candidate
                break

        write_run_log(
            out_dir,
            score_id=meta.id,
            version=meta.version,
            cache=Cache(),
            planner={"model": self._model, "temperature": temperature, "attempts": attempts,
                     "prompt_tokens": prompt_tokens if usage_complete else None,
                     "completion_tokens": completion_tokens if usage_complete else None},
            timings_s={"plan": perf_counter() - started_at},
            warnings=warnings if score is not None else [reason],
            api_calls={"planner": attempts},
            voice_ids=self._voices,
        )
        if score is None:
            raise PlannerError(f"规划在 {attempts} 次尝试后失败。{reason}", attempts_dir)
        return score


def plan(
    prompt: str,
    duration_s: float = _META["duration_s"],
    seed: int = _META["seed"],
    context: PlannerContext | None = None,
) -> Score:
    return Planner().plan(prompt, duration_s, seed, context)
