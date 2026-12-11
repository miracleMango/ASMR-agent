# ASMRAgent 生成流程：开发交接规格书 v2

> **读者**：负责写代码的 agent，以及项目负责人。
> **用法**：本文是唯一的权威规格。凡是本文写明的，照做；凡是标注了 **【Agent 自定】** 的，由实现者决定，并在代码注释和 `DECISIONS.md` 里记录；凡是标注了 **【需人工确认】** 的，不要自行假设，先停下来询问。
> **范围**：只做"提示词 → 分轨双耳 ASMR 音频 + 乐谱 + 声学特征"。反馈界面、反馈定位、记忆模块**不在本阶段**（见第 12 节），但本阶段的接口必须为它们预留好。

---

## 0. 项目背景（给实现者的一段话）

我们在做一个会根据人类反馈自我演化的 ASMR 生成 agent，目标会议是 ACM MM。论文后续需要做到：用户在时间轴上框选"第 30–35 秒刺耳"，系统能定位到**是哪条音轨、哪个参数**导致的，并修改乐谱后重新渲染。所以本阶段有三个硬性要求：

1. 所有可调的量都是乐谱里的**显式字段**；
2. 每条音轨**单独输出分轨**，并且所有分轨相加等于总混音（限幅之前）；
3. **只改参数的重新渲染**要快，不能重新调用 API。

---

## 1. 已确定的决策

| 项目 | 决定 |
|---|---|
| 主实验语言 | **中文耳语** |
| 规划器 LLM | **DeepSeek**，通过 OpenAI 兼容 SDK 调用，模型名可在配置里修改（默认 `deepseek-chat`） |
| 耳语合成主方案 | **租用的 GPU 服务器上部署 CosyVoice2-0.5B**，用**耳语参考音频做零样本克隆**，以 HTTP 服务的形式提供（见 4.2） |
| 耳语参考音频 | 实验室成员录制的中文耳语干声，每段 10–20 秒，附逐字稿；录制人需签署同意书 **【需人工确认：由谁录制】** |
| 触发音 / 环境音 | Freesound 素材库检索 + 程序化生成；**本阶段不做模型生成** |
| HRTF | **SADIE II 数据库中的 KU100 人工头，48 kHz SOFA 文件**；备选 MIT KEMAR |
| 本机环境 | Windows、Python 3.11、无 GPU；需要安装 ffmpeg（`winget install ffmpeg`） |
| 运行方式 | 本机负责规划调用、检索、渲染、特征提取；GPU 服务器只负责 TTS |

> [!NOTE]
> DeepASMR（arXiv 2601.15596）的代码和数据集已经开源，但据检索结果，**作者没有放出预训练权重**，它本身是基于 CosyVoice2-0.5B 训练的。所以先用 CosyVoice2 加耳语参考音频；如果效果不够，第二阶段再考虑用 DeepASMR 的脚本和数据做微调。数据集的协议是否允许使用 **【需人工确认】**。

---

## 2. 全局约定（所有模块必须一致）

| 项目 | 约定 |
|---|---|
| 采样率 | 内部统一 **48000 Hz**，`float32`，范围 [-1, 1]。所有外部音频在加载时立即重采样（`soxr` 或 `librosa.resample`，质量设为 high） |
| 声道 | 素材统一为单声道；分轨和总混音为双声道 `(n_samples, 2)`，第 0 列是左耳 |
| 输出格式 | WAV，**24 bit PCM**；另存一份 mp3 方便试听（需要 ffmpeg） |
| 时间单位 | 秒（float）。乐谱中的时间都是**绝对时间**，只有 `motion` 关键帧的 `t` 是**相对于事件开始**的时间 |
| 方位角 | `azimuth_deg ∈ [-180, 180]`，**0 为正前方，负值为左，正值为右**，−90 是左耳正侧，+90 是右耳正侧 |
| 仰角 | `elevation_deg ∈ [-45, 90]`，正值为上方 |
| 距离 | `distance_m ∈ [0.05, 10]` |
| SOFA 坐标换算 | SOFA 文件里方位角是**逆时针为正**（+90 = 左），范围 0–360。换算：`sofa_az = (-azimuth_deg) % 360`。**必须写单元测试**：−90 时左声道能量明显大于右声道 |
| 增益 | 一律用 dB。线性值换算：`10 ** (db / 20)` |
| 素材响度归一化 | **所有素材在入库或生成后，按"有效部分的 RMS"归一化到 −20 dBFS**（有效部分指高于峰值 −40 dB 的帧）。这样 `gain_db` 才有统一的含义 |
| 随机种子 | 子种子 = `int(sha256(f"{meta.seed}:{track_id}:{event_id}").hexdigest()[:8], 16)`；所有随机行为（检索抽样、触发时间、扰动）都只用子种子，**禁止使用全局随机状态** |
| 文本语言 | 耳语文本 `text` 用**中文**；触发音和环境音的检索词 `query` **必须是英文**（CLAP 只支持英文） |

### 2.1 单个事件的增益链（按顺序）

```
素材（已归一化到 −20 dBFS RMS）
 → 事件 gain_db
 → 淡入 / 淡出
 → 距离增益 g_dist
 → 近场处理 / 空气吸收（滤波）
 → HRTF 双耳化
 → 叠加到音轨缓冲区
 → 音轨均衡 eq
 → 音轨 gain_db
 → 音轨混响（per-track）
 = 分轨（stem）
```

---

## 3. ASMR 乐谱规格

用 **pydantic v2** 实现，文件 `asmr_agent/score/schema.py`。本节是各模块之间的**接口契约**，冻结之后修改需要更新本文。

### 3.1 字段定义

**Score**

| 字段 | 类型 | 必填 | 默认值 | 约束 |
|---|---|---|---|---|
| `schema_version` | str | 否 | `"1.0"` | 缺省自动补默认，序列化时始终输出 |
| `meta` | Meta | 是 | | |
| `tracks` | list[Track] | 是 | | 1–12 条；`id` 唯一 |
| `mix` | Mix | 否 | 见下 | |

**Meta**

| 字段 | 类型 | 必填 | 默认值 | 约束 |
|---|---|---|---|---|
| `id` | str | 是 | | `^[a-z0-9_]+$` |
| `version` | int | 否 | 1 | 缺省补默认，每次编辑加一 |
| `prompt` | str | 是 | | 用户原始输入 |
| `seed` | int | 否 | 42 | 缺省补默认，序列化时始终输出 |
| `duration_s` | float | 否 | 120 | [20, 600]，缺省补默认，序列化时始终输出 |
| `sample_rate` | int | 否 | 48000 | 只允许 48000 |
| `target_lufs` | float | 否 | -26 | [-35, -16] |
| `language` | str | 否 | `"zh"` | |

**Track**

| 字段 | 类型 | 必填 | 默认值 | 约束 |
|---|---|---|---|---|
| `id` | str | 是 | | `^[a-z0-9_]+$`，全局唯一 |
| `type` | enum | 是 | | `whisper` / `trigger` / `ambience` |
| `label` | str | 否 | `""` | 方便人看的中文描述 |
| `params.gain_db` | float | 否 | 0 | [-40, 6] |
| `params.eq.highpass_hz` | float \| null | 否 | null | [20, 1000] |
| `params.eq.lowpass_hz` | float \| null | 否 | null | [2000, 20000] |
| `params.eq.high_shelf_db` | float | 否 | 0 | [-12, 6]，转折频率固定为 6 kHz |
| `params.eq.low_shelf_db` | float | 否 | 0 | [-12, 6]，转折频率固定为 200 Hz |
| `params.reverb_send` | float | 否 | 0 | [0, 1] |
| `events` | list[Event] | 是 | | 至少 1 个；`id` 在本条音轨内唯一 |

**Event**

| 字段 | 类型 | 必填 | 默认值 | 约束 |
|---|---|---|---|---|
| `id` | str | 是 | | |
| `start_s` | float | 是 | | ≥ 0 |
| `end_s` | float | 是 | | > start_s，≤ meta.duration_s。对耳语来说是**预期结束时间**，实际以排布结果为准（见 3.3） |
| `source` | 按音轨类型三选一 | 是 | | 见下 |
| `spatial.azimuth_deg` | float | 否 | 0 | |
| `spatial.elevation_deg` | float | 否 | 0 | |
| `spatial.distance_m` | float | 否 | 1.0 | |
| `spatial.motion` | list[Keyframe] | 否 | [] | 按 `t` 升序 |
| `gain_db` | float | 否 | 0 | [-30, 6] |
| `fade_in_s` / `fade_out_s` | float | 否 | 0.02 | ≥ 0.005（防咔哒声），且两者之和不超过事件时长 |
| `resolved` | Resolved \| null | 否 | null | **由系统回填，LLM 不得生成** |

**Keyframe**：`t`（必填，相对事件开始的秒数），`az` / `el` / `dist`（都可选，缺省时沿用上一个关键帧的值；第一个关键帧缺省时用 `spatial` 中的值）。

**Source（三种）**

| 音轨类型 | 字段 |
|---|---|
| whisper | `text`（str，中文，必填）、`voice_id`（str，必填，必须是已注册的音色）、`speed`（float，默认 0.9，范围 [0.7, 1.2]） |
| trigger | `category`（enum，见 4.3 的分类表）、`query`（str，英文）、`density_hz`（float，每秒平均触发次数，范围 (0, 4]）、`rhythm`（enum：`regular` / `jittered` / `clustered`，默认 `jittered`）、`variation`（float，[0, 1]，默认 0.5，控制音高和增益的随机扰动幅度） |
| ambience | `query`（str，英文，即使在 `procedural` 模式下也必填）、`mode`（enum：`retrieve` / `procedural`，默认 `retrieve`）、`procedural_type`（enum：`pink` / `brown` / `rain`，仅当 mode 为 procedural 时使用且必填） |

**Resolved（系统回填）**：`asset_refs`（list[str]，缓存键或素材 ID）、`start_s`、`end_s`、`duration_s`、`onsets_s`（仅触发音事件，记录每次触发的绝对时间）、`warnings`（list[str]）。

**Mix**

| 字段 | 默认值 | 说明 |
|---|---|---|
| `ducking` | null | `{target: track_id, by: track_id, depth_db: [0, 12]}` 的列表，可以有多条 |
| `limiter_db` | -1.0 | 范围 [-3, 0] |

### 3.2 跨字段校验（在 pydantic 的 `model_validator` 中实现）

- 所有 `id` 合法且唯一；`ducking` 引用的 `track_id` 必须存在；
- 事件时间在 `[0, meta.duration_s]` 内；
- **同一条耳语音轨里，事件不重叠**（按 `start_s`/`end_s` 检查；排布之后按 `resolved` 再检查一次）；
- 同一条触发音音轨内的事件不重叠；
- `source` 的类型和音轨类型匹配；
- `voice_id` 在音色注册表里存在（校验时传入注册表）；
- **语言字符校验**：`query` 必须至少含一个 ASCII 字母 `[A-Za-z]` 且不含汉字（`[\u4e00-\u9fff]`）；耳语 `text` 必须非空，且当 `meta.language == "zh"` 时至少含一个汉字。

### 3.3 排布阶段（Layout，素材解析之后、渲染之前）

耳语的实际时长只有合成后才知道，所以要单独一步：

1. 每条耳语音轨内，按 `start_s` 排序，依次合成，得到实际时长 `D`；
2. `resolved.start_s = max(start_s, 上一事件的 resolved.end_s + 0.3)`；`resolved.end_s = resolved.start_s + D`；
3. 如果最后一个事件超出 `meta.duration_s`：可以把总时长延长到原来的 1.2 倍以内，并更新 `meta.duration_s`；再超出的话，丢弃末尾的事件，并写入 `warnings`；
4. 触发音事件：`resolved.start_s/end_s` 等于原值，在事件区间内生成 `onsets_s`（见 4.3）；
5. 环境音事件：`resolved` 等于原值。

**渲染器只读 `resolved` 里的时间。** 修改 `start_s`、`text`、`voice_id` 时要重新排布；只改增益、均衡、空间参数时**不要**重新排布。

---

## 4. 模块规格

### 4.1 规划器 `planner/`

- **接口**：`plan(prompt: str, duration_s: float = 120, seed: int = 42, context: PlannerContext | None = None) -> Score`
  - `PlannerContext` 本阶段为空，为下一阶段预留 `user_profile: str` 和 `strategy_rules: list[str]` 两个字段，拼接到系统提示词中。
- **DeepSeek 的特殊情况**（必须处理）：
  - DeepSeek 只支持 `response_format={"type": "json_object"}`，**不支持严格的 JSON Schema 约束**，所以字段正确性只能靠提示词和本地校验；
  - 提示词里必须出现单词 "json"，并给出**一个完整的乐谱示例**；
  - `max_tokens` 设大一些（建议 8000），否则 JSON 可能被截断；
  - 官方文档提到偶尔会返回空内容，要按失败处理并重试。
- **提示词结构**：
  1. 角色说明 + 输出要求（只输出 json）；
  2. **乐谱字段说明**（由 pydantic 模型自动导出的 JSON Schema，加上中文注释）；
  3. **ASMR 领域知识**：文件 `planner/prompts/asmr_guidelines.md`，下一阶段的策略规则会追加到这里；
  4. 可用的 `voice_id` 列表和触发音分类表（运行时注入）；
  5. 一个完整示例；
  6. 用户提示词和目标时长。
- **生成 → 校验 → 修复的循环**（最多 3 次）：
  1. 解析 JSON；失败就重试；
  2. pydantic 校验；失败就把错误信息原文回传给 LLM，要求修正；
  3. **领域规则检查**（见下表），把不通过的规则回传给 LLM；
  4. 3 次都失败：抛出异常，并把每次的原始输出保存到 `runs/<id>/planner_attempts/`。
- **温度**：0.7（保证多样性）。温度和模型名都要写进 `run_log.json`。

**领域规则检查**（`planner/lint.py`，阈值写在配置里）：

| 规则 | 阈值 | 级别 |
|---|---|---|
| 耳语文本长度和时间槽匹配 | 字数 ≤ 3.5 字/秒 × (end_s − start_s) | 错误 |
| 耳语距离 | [0.05, 0.6] m | 错误 |
| 环境音距离 | ≥ 1.5 m | 警告 |
| 同时活跃的触发音音轨数 | ≤ 2 | 错误 |
| 触发音密度 | ≤ 4 Hz | 错误（schema 已限制） |
| 开头 3 秒 | 只能有环境音 | 警告 |
| 至少一条环境音音轨 | 除非提示词明确要求"纯净、无背景" | 警告 |
| 耳语总时长占比 | 不超过总时长的 60% | 警告 |

错误必须修复；警告只记录，不阻断流程。

- **`asmr_guidelines.md` 的初稿**：由实现者根据下面的要点写成，**之后由项目负责人审阅** **【需人工确认】**。
  - 触发音分类和典型用法（见 4.3）；
  - 空间：耳语 0.1–0.3 m、方位 ±60–90°；可以左右交替；环境音 2–5 m；
  - 结构：环境音淡入 → 耳语引入 → 触发音段落轮换 → 结尾逐渐稀疏、淡出；
  - 避免：多个高频触发音同时出现、触发音与耳语长时间重叠、音量突变；
  - 中文耳语文本的风格：短句、多停顿（用"……"）、温柔、第二人称。

### 4.2 耳语合成 `tools/whisper/`

**统一接口**（`base.py`）：

```python
class WhisperBackend(Protocol):
    name: str            # 例如 "cosyvoice2_zeroshot"
    version: str         # 模型版本 + 参考音频的哈希
    def synthesize(self, text: str, voice_id: str, speed: float, seed: int) -> np.ndarray: ...
    # 返回单声道、48 kHz、float32；已经过后处理和响度归一化
```

**实现 1：CosyVoice2 HTTP 服务（主方案）**

- 服务端（`services/tts_server/`，部署在租用的 GPU 上，单独的 `requirements.txt` 和 README）：
  - FastAPI 服务，启动时加载 CosyVoice2-0.5B 和音色注册表；
  - `GET /health` → `{"status": "ok", "model": "...", "voices": [...]}`
  - `POST /tts`，请求体 `{text, voice_id, speed, seed}` → 返回 WAV（模型原生采样率即可，由客户端重采样）
  - 用请求头 `Authorization: Bearer <TTS_TOKEN>` 做鉴权；
  - 音色注册表 `voices.yaml`：`voice_id → {ref_wav, ref_text, description}`；
  - 使用 CosyVoice2 的**零样本克隆模式**，参考音频就是耳语干声；可以另外试试在指令里加"用耳语、气声轻轻地说"，效果好的话作为可选项 **【Agent 自定，在 DECISIONS.md 记录对比结论】**。
- 客户端（`cosyvoice_http.py`）：
  - 超时 60 秒，失败重试 3 次（指数退避）；
  - 推荐通过 **SSH 端口转发**连接服务器，不要把端口暴露到公网；
  - 服务地址和 token 从 `.env` 读取。

**实现 2：测试桩 `fixture.py`**

- 返回 `tests/fixtures/` 里的一段固定音频（按文本长度截取或循环）。用于离线测试和 CI，**不需要做 LPC 耳语化**。

**实现 3：商业 API（可选，本阶段不强制）**

- 候选包括火山引擎（豆包语音）、阿里云百炼的 CosyVoice、MiniMax 等。只有当 CosyVoice2 的效果不达标时才接入，并且要先由人试听比较 **【需人工确认】**。

**后处理**（所有实现都要做，`postprocess.py`）：

1. 重采样到 48 kHz；
2. 去掉首尾静音（阈值为峰值 −45 dB），首尾各保留 50 ms；
3. 高通 80 Hz；
4. 去齿音：对 5–9 kHz 频段做动态压缩（pedalboard 实现即可）**【Agent 自定参数】**；
5. 按第 2 节的规则做响度归一化。

### 4.3 触发音 `tools/trigger/`

**触发音分类表**（`category` 的枚举值，也要注入给规划器）：

`tapping`（敲击）、`scratching`（刮擦）、`page_turn`（翻页）、`brushing`（刷子 / 刷麦）、`scissors`（剪刀）、`crinkling`（塑料或纸揉捏）、`liquid`（水声）、`wood`（木头）、`keyboard`（键盘）、`ear_cleaning`（掏耳朵）、`mouth_sounds`（口腔音）、`hair`（梳头 / 头发）、`fabric`（布料摩擦）、`other`。

**素材库构建**（`scripts/build_library.py`）：

1. 用 Freesound API（需要 `FREESOUND_API_KEY`）按每个分类预设 3–5 个英文检索词；
2. **协议过滤**：优先 CC0；允许 CC-BY（必须记录署名）；**排除 NC 和 Sampling+**；
3. 先下载 **HQ 预览音频**（只需要 API token）。原始文件需要 OAuth2 授权，本阶段不做，在 `DECISIONS.md` 里注明；
4. 处理：转单声道 → 48 kHz → 按起音切分成 0.2–3 秒的单次触发片段（长段落的素材也可以整段保留，标记 `kind=loop`）→ 按第 2 节规则归一化；
5. 每个分类保留 10–30 个片段，总数约 300–500 个；
6. 索引文件 `library/index.parquet`，字段：`clip_id, category, tags, duration_s, kind(oneshot|loop), source_url, freesound_id, author, license, file_path`；
7. 协议信息同时写入 `library/LICENSES.csv`；
8. CLAP 嵌入：用 transformers 的 `ClapModel`（`laion/clap-htsat-unfused`，CPU 即可），保存为 `library/clap_audio.npy`，行号和 `index.parquet` 对齐。

**检索**（`retrieve.py`）：`retrieve(category, query, k=8, seed) -> list[clip_id]`

- 先按 `category` 过滤；结果少于 3 个时退回到全库检索，并写入警告；
- 用查询文本的 CLAP 文本嵌入计算余弦相似度，取前 k 个。

**排布**（`arrange.py`）：在事件区间 `[start, end]` 内生成触发时间点

| rhythm | 生成规则 |
|---|---|
| `regular` | 间隔固定为 `1/density_hz` |
| `jittered` | 间隔为 `(1/density_hz) × U(0.7, 1.3)` |
| `clustered` | 每簇 2–4 次触发，簇内间隔 U(0.15, 0.4) 秒；簇的出现频率为 `density_hz / 3` |

- 每次触发从检索结果前 k 个中按子种子抽取一个片段，**避免连续两次用同一个片段**；
- 扰动：音高 ±`1 × variation` 个半音（用重采样实现即可），增益 ±`2 × variation` dB；
- 如果片段会超出事件结束时间，就截断并加 20 ms 淡出；
- 把触发时间写入 `resolved.onsets_s`，用到的片段写入 `resolved.asset_refs`。

### 4.4 环境音 `tools/ambience/`

- `retrieve` 模式：从素材库中 `kind=loop` 的素材里检索；循环时用 2 秒的等功率交叉淡化，保证无缝衔接；
- `procedural` 模式：
  - `pink` / `brown`：标准的有色噪声生成；
  - `rain`：粉红噪声加随机的短促滴答声，再做带通处理 **【Agent 自定具体算法】**；
- **环境音不做 HRTF 处理**：先复制成两个声道，再对其中一个声道做去相关（例如 20 ms 以内的随机全通滤波或微小延迟），形成宽立体声。距离只影响增益和空气吸收；方位参数对环境音无效，在代码中注明。

### 4.5 空间渲染 `render/spatial.py` 与 `render/distance.py`

**HRTF 加载**：`scripts/download_hrtf.py` 下载 SADIE II KU100 48 kHz 的 SOFA 文件到 `hrtf/`；用 `sofar` 读取；构建方位查找表（用笛卡尔坐标的 KD 树找最近的测量点）。

**静态声源**：最近测量点的 HRIR 对，分别和单声道信号卷积（`scipy.signal.oaconvolve`），得到左右耳信号。

**运动声源**：

- 按 1024 个采样点分块（约 21 ms）；
- 每块根据关键帧做线性插值，算出当前的方位角、仰角、距离（**方位角按最短路径插值**，例如从 170° 到 −170° 应该只转 20°）；
- HRIR 发生变化的块：分别用旧 HRIR 和新 HRIR 渲染该块，再做线性交叉淡化；
- 卷积使用重叠相加法，保留卷积尾部，不能截断。

**距离模型**（`distance.py`，公式固定，参数放配置文件）：

| 效果 | 公式 |
|---|---|
| 距离增益 | `g_dist_db = clip(-20·log10(d / 0.5), -20, +6)`，参考距离为 0.5 m |
| 近场低频提升（d < 0.3 m 时） | 200 Hz 低频搁架滤波，增益 `= clip(6·(0.3−d)/0.25, 0, 6)` dB |
| 近场双耳声级差加强（d < 0.3 m 时） | 对侧耳额外衰减 `= 6·abs(sin(az))·clip((0.3−d)/0.25, 0, 1)` dB |
| 空气吸收 | 低通截止频率 `= clip(20000 / (1 + 0.2·d), 4000, 20000)` Hz |

运动声源的距离逐块更新；滤波器参数逐块切换时，要保留滤波器状态，以避免咔哒声 **【Agent 自定实现方式】**。

### 4.6 混音 `render/mixer.py` 与 `render/renderer.py`

**渲染顺序**：

1. 对每条音轨的每个事件，按 2.1 节的增益链处理，叠加到这条音轨的双声道缓冲区；
2. 对音轨缓冲区依次应用：均衡（pedalboard 的 HighpassFilter / LowpassFilter / HighShelfFilter / LowShelfFilter）→ 音轨增益 → 混响（pedalboard 的 Reverb，`room_size=0.15, damping=0.5`，干声保留，湿声比例等于 `reverb_send`）。**每条音轨单独做混响**，这样混响声属于各自的分轨；
3. **闪避**：对 `ducking` 中的每一条规则，计算 `by` 音轨的包络（起音 50 ms、释放 400 ms），在包络高于 −40 dBFS 时，按比例把 `target` 音轨最多压低 `depth_db`，**直接修改 target 的分轨**；
4. `mix_prelimit = 所有分轨之和`；
5. 响度归一化：用 `pyloudnorm` 测量 `mix_prelimit` 的整体响度，算出增益 G 使其等于 `target_lufs`，**把 G 同时乘到 `mix_prelimit` 和每一条分轨上**；
6. 限幅：pedalboard 的 Limiter，阈值为 `limiter_db`，只作用于总混音，输出 `mix.wav`；
7. 保存 `mix_prelimit.wav` 和 `stems/<track_id>.wav`。

**一致性要求**：`sum(stems)` 与 `mix_prelimit` 之差的能量要低于 −60 dB（相对于混音能量）。

### 4.7 特征提取 `analysis/features.py`

在**分轨（经过增益 G 之后）和 `mix_prelimit`** 上计算，帧长 100 ms、帧移 50 ms，左右声道先取平均（双耳声级差除外）。

| 特征名 | 定义 |
|---|---|
| `rms_db` | 帧 RMS，单位 dBFS |
| `spectral_centroid_hz` | librosa 实现 |
| `hf_ratio` | 3 kHz 以上能量占总能量的比例 |
| `onset_rate` | 以当前帧为中心、1 秒窗口内的起音次数（librosa 起音检测） |
| `ild_db` | 左右声道 RMS 之差（左减右） |
| `active` | 1 或 0：帧 RMS 大于 −60 dBFS **且**大于同一帧混音 RMS 减 30 dB |
| `sharpness_acum` | **可选**，用 mosqito 计算，默认关闭（太慢），用配置开关打开 |

**输出**：`features.parquet`，长表格式，列为 `t_s, track_id, feature, value`；总混音的 `track_id` 记为 `__mix__`。另外从乐谱中导出**参数时间线** `param_timeline.parquet`，列为 `t_s, track_id, event_id, azimuth_deg, distance_m, gain_db_total`（按同样的帧移采样）。下一阶段的归因模块会直接查这两张表。

### 4.8 缓存 `cache.py`

- 缓存键：`sha1(json.dumps({tool, backend_name, backend_version, 关键输入, seed}, sort_keys=True))`；
- 耳语缓存键的关键输入只有 `text, voice_id, speed`；**空间、增益、均衡都不进入缓存键**；
- 存储位置：`cache/<tool>/<key>.wav`，以及同名的 `.json` 元数据文件（内容包括输入参数、生成时间、后端信息）；
- API 输出本身不确定，**可复现性靠缓存保证**；每次运行都把用到的缓存键记录到 `run_log.json` 里。

### 4.9 编辑操作 `score/edit_ops.py`

**路径语法**：

- 音轨参数：`<track_id>.params.<字段>[.<子字段>]`，例如 `wh_main.params.eq.lowpass_hz`
- 事件字段：`<track_id>.events[<event_id>].<字段>[.<子字段>]`，例如 `tr_page.events[t1].spatial.distance_m`
- 混音：`mix.ducking[0].depth_db`

**操作集**（返回独立的 `needs_resolve` 与 `needs_layout` 双标志；凡任一标志为真时清空受影响事件的 `resolved`，并由 `EditResult` 携带 `resolve_events`、`layout_events`、`previous_resolved`、`excluded_assets`）：

| 操作 | 参数 | `needs_resolve` / `needs_layout` |
|---|---|---|
| `set_param` | `path, value` | 仅 `needs_layout=True`：`start_s`、`end_s`、`density_hz`、`rhythm`；两者皆 `True`：`text`、`voice_id`、`speed`、`query`、`category`、`mode`、`procedural_type`（支持对整个 `source` 原子替换以切换 `mode`/`procedural_type`）；其他渲染参数两者皆 `False` |
| `replace_asset` | `event_path, exclude: list[asset_ref]` | 两者皆 `True`（只针对该事件） |
| `move_event` | `event_path, start_s` | 保持原时长并同步移动 `end_s`；仅 `needs_layout=True` |
| `delete_event` | `event_path` | 仅 `needs_layout=True` |
| `add_event` | `track_id, event` | 两者皆 `True` |
| `add_track` / `delete_track` | `track` / `track_id` | 两者皆 `True`（`delete_track` 时事件列表为空，T6 按 `resolve_events`/`layout_events` 决定范围） |

**每次编辑**：深拷贝乐谱 → 应用操作 → 重新校验（不合法就拒绝并返回错误）→ `version + 1` → 渲染到 `runs/<id>/v<version>/` → 在 `runs/<id>/edits.jsonl` 追加一行：

```json
{"from_version": 1, "to_version": 2, "op": "set_param",
 "args": {"path": "tr_page.events[t1].spatial.distance_m", "value": 1.0},
 "actor": "user|agent|script", "reason": "", "timestamp": "ISO8601"}
```

`actor` 和 `reason` 是给下一阶段的自我演化模块用的，本阶段由命令行传入。

---

## 5. 输出目录规格

```
runs/<score_id>/
├── edits.jsonl
├── planner_attempts/        规划器每次尝试的原始输出（含失败的）
└── v<N>/
    ├── score.json           含 resolved 字段
    ├── mix.wav              最终混音（限幅之后）
    ├── mix.mp3
    ├── mix_prelimit.wav
    ├── stems/<track_id>.wav
    ├── features.parquet
    ├── param_timeline.parquet
    ├── qa_report.json       第 7 节的自动检查结果
    └── run_log.json
```

**run_log.json 字段**：`score_id, version, created_at, git_commit, planner{model, temperature, attempts, prompt_tokens, completion_tokens}, backends{whisper, trigger, ambience, hrtf}, cache_keys[], timings_s{plan, resolve, layout, render, features, total}, warnings[]`。

---

## 6. 命令行

用 `typer` 实现，入口为 `python -m asmr_agent`。

| 命令 | 作用 |
|---|---|
| `generate "<提示词>" [--duration 120] [--seed 42] [--id xxx]` | 完整流程：规划 → 解析 → 排布 → 渲染 → 特征 → 质量检查 |
| `render <score.json> [--out DIR]` | 跳过规划器，直接渲染手写或修改过的乐谱 |
| `edit <run_dir> --op set_param --path ... --value ... [--actor user --reason ...]` | 应用编辑操作并重新渲染 |
| `batch prompts_testset/test_prompts.yaml` | 批量生成，并汇总耗时和质量检查结果到 `runs/_batch_<时间>/summary.csv` |
| `build-library` | 构建素材库 |
| `qa <run_dir/vN>` | 单独运行质量检查 |
| `voices` | 列出 TTS 服务上已注册的音色 |

---

## 7. 质量检查与验收标准

### 7.1 自动质量检查（`qa_report.json`，每次渲染都运行）

| 检查项 | 通过标准 |
|---|---|
| 不含 NaN 或 Inf | 必须 |
| 峰值 | `mix.wav` 的采样峰值 ≤ `limiter_db` + 0.1 dB |
| 整体响度 | 与 `target_lufs` 相差不超过 ±0.5 LU |
| 分轨一致性 | `sum(stems)` 与 `mix_prelimit` 之差低于 −60 dB |
| 咔哒声检测 | 在每条分轨上，相邻采样点差值的绝对值超过该分轨局部 RMS 的 20 倍、且该采样点不在起音附近的个数为 0 **【Agent 可调整阈值，需记录】** |
| 时长 | 与 `meta.duration_s` 相差不超过 0.05 秒 |
| 方位单元测试 | 见第 2 节的 SOFA 换算测试 |

### 7.2 本阶段验收标准

1. `generate` 跑通测试集中的 **20 条提示词**，全部通过自动质量检查；
2. 单条 120 秒的音频，**冷启动（没有缓存）不超过 3 分钟**，其中 TTS 的耗时取决于 GPU；
3. 用 `edit` 修改增益、距离、均衡后重新渲染，**不超过 10 秒**（120 秒音频，命中缓存时）；
4. 同一份 `score.json` 在命中缓存时渲染两次，`mix.wav` **逐采样完全一致**；
5. 人工试听抽查 5 条：方位感正确（左边的声音在左边），耳语有贴耳感，没有明显的咔哒声或爆音 **【需人工确认】**。

### 7.3 单元测试（至少包括）

`test_schema.py`（合法和非法乐谱各若干）、`test_edit_ops.py`、`test_spatial.py`（方位换算、能量方向、运动声源无咔哒声）、`test_distance.py`、`test_mixer.py`（分轨一致性、响度）、`test_layout.py`（耳语超时后顺延、截断）、`test_determinism.py`。全部测试使用 TTS 测试桩，**不依赖网络**。

---

## 8. 测试提示词集 `prompts_testset/test_prompts.yaml`

格式：`- {id: str, prompt: str, duration_s: int, category: str}`。共 20 条，全部是中文：

| 类别 | 数量 | 示例 |
|---|---|---|
| 环境类 | 4 | 雨夜窗边；壁炉旁看书；海边夜晚；安静的图书馆 |
| 耳语主导 | 4 | 哄睡；陪你学习；轻声读一首诗；正念呼吸引导 |
| 触发音主导 | 6 | 敲击木头；刷麦克风；翻书；剪头发；揉塑料袋；剥橘子 |
| 角色扮演 | 3 | 理发店；掏耳朵；化妆 |
| 空间运动 | 3 | 声音绕着头转圈；左右交替；由远及近 |

**【Agent 自定】**具体文本，写完后由项目负责人审阅。

---

## 9. 配置

**`.env`**（提供 `.env.example`，不要提交真实的密钥）：

```
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
TTS_SERVER_URL=http://127.0.0.1:50000
TTS_TOKEN=
FREESOUND_API_KEY=
WHISPER_BACKEND=cosyvoice_http   # 或 fixture
```

**`config.yaml`**：领域规则阈值、距离模型参数、混响参数、特征提取参数、默认 `target_lufs` 等。**代码中不允许出现魔法数字**，全部从这里读取。

**依赖**（`pyproject.toml`）：`pydantic>=2`、`numpy`、`scipy`、`soundfile`、`soxr`、`librosa`、`pedalboard`、`pyloudnorm`、`sofar`、`transformers`、`torch`（CPU 版即可）、`pandas`、`pyarrow`、`typer`、`python-dotenv`、`openai`、`httpx`、`pyyaml`、`pytest`；`mosqito` 为可选依赖。TTS 服务端的依赖单独写在 `services/tts_server/requirements.txt` 中。

---

## 10. 任务拆分与依赖关系

```mermaid
flowchart LR
    T1["T1 骨架、乐谱规格、编辑操作、缓存"] --> T2["T2 渲染核心：HRTF、距离、混音"]
    T1 --> T3["T3 素材库、检索、排布、环境音"]
    T1 --> T5["T5 规划器与领域规则检查"]
    T4["T4 TTS 服务端与客户端"] --> T6
    T2 --> T6["T6 排布阶段、特征、质量检查、命令行、批量运行"]
    T3 --> T6
    T5 --> T6
```

| 任务 | 内容 | 可以并行吗 | 完成标志 |
|---|---|---|---|
| **T1** | 项目骨架、第 3 节的乐谱规格、编辑操作、缓存、配置加载 | **必须最先完成**，冻结接口 | `test_schema.py`、`test_edit_ops.py` 通过 |
| **T2** | 4.5 + 4.6 | T1 完成后，与 T3 / T4 / T5 并行 | 用手写乐谱加测试音渲染出双耳音频，相关单元测试通过 |
| **T3** | 4.3 + 4.4 | 同上 | 素材库建好，检索结果合理 |
| **T4** | 4.2 | **完全独立**，可以最先开始 | `/health` 正常；用参考音色合成 5 句中文耳语 |
| **T5** | 4.1 | T1 完成后并行 | 20 条提示词都能输出合法的乐谱 |
| **T6** | 3.3 + 4.7 + 第 5–7 节 | 最后集成 | 达到 7.2 的全部验收标准 |

> [!IMPORTANT]
> 给多个 agent 分工时：**每个 agent 都要读完整份规格书**，而不仅仅是自己负责的章节；对第 3 节的任何修改都必须先同步给所有 agent。

---

## 11. 开工前需要人来准备的事项

| 事项 | 负责人 | 说明 |
|---|---|---|
| DeepSeek API Key | 你 | |
| Freesound API Key | 你 | 在 freesound.org 注册后申请 |
| 租用 GPU | 你 | CosyVoice2-0.5B 推理对显存要求不高，16–24 GB 的卡绰绰有余；建议选能用 SSH 的平台 |
| 录制 2–3 段耳语参考音频 | 你 / 实验室成员 | 安静环境，每段 10–20 秒，附逐字稿，签署同意书；可以准备一男一女两种音色 |
| 确认 DeepASMR 的权重和数据协议 | 你 | 决定是否在第二阶段用它 |
| 审阅 `asmr_guidelines.md` 和测试提示词 | 你 | 在 T5 完成后 |

---

## 12. 本阶段不做的事（防止过度开发）

- 反馈界面、任何网页前端；
- 反馈定位、用户记忆、策略库；
- 用模型生成触发音（Stable Audio Open 等）；
- 任何模型训练或微调；
- 商业 TTS 接入（除非人工确认需要）；
- 超过 10 分钟的长音频；
- 形成性研究所需的弹幕和评论采集：**这项工作独立进行**，并且需要先确认目标平台的服务条款和伦理要求，不属于这份规格书的范围。

---

## 附录 A：完整的乐谱示例

```json
{
  "schema_version": "1.0",
  "meta": {"id": "rain_night_001", "version": 1, "prompt": "雨夜，左耳轻声耳语哄睡，偶尔有翻书声",
           "seed": 42, "duration_s": 120, "sample_rate": 48000, "target_lufs": -26, "language": "zh"},
  "tracks": [
    {"id": "amb_rain", "type": "ambience", "label": "窗外雨声",
     "params": {"gain_db": -10, "eq": {"lowpass_hz": 9000}, "reverb_send": 0.0},
     "events": [{"id": "a1", "start_s": 0, "end_s": 120,
                 "source": {"query": "gentle rain on window", "mode": "retrieve"},
                 "spatial": {"distance_m": 3.0}, "fade_in_s": 4, "fade_out_s": 6}]},
    {"id": "wh_main", "type": "whisper", "label": "左耳耳语",
     "params": {"gain_db": 0, "eq": {"highpass_hz": 80, "high_shelf_db": -2}, "reverb_send": 0.05},
     "events": [
       {"id": "w1", "start_s": 6, "end_s": 16,
        "source": {"text": "今天辛苦啦……闭上眼睛，听听窗外的雨声。", "voice_id": "female_soft_01", "speed": 0.85},
        "spatial": {"azimuth_deg": -80, "distance_m": 0.15}},
       {"id": "w2", "start_s": 50, "end_s": 62,
        "source": {"text": "慢慢地吸气……再慢慢地呼气……", "voice_id": "female_soft_01", "speed": 0.8},
        "spatial": {"azimuth_deg": -60, "distance_m": 0.12}}]},
    {"id": "tr_page", "type": "trigger", "label": "翻书声",
     "params": {"gain_db": -6, "eq": {"lowpass_hz": 10000}},
     "events": [{"id": "t1", "start_s": 22, "end_s": 40,
                 "source": {"category": "page_turn", "query": "slow paper page turning",
                            "density_hz": 0.3, "rhythm": "jittered", "variation": 0.4},
                 "spatial": {"azimuth_deg": 30, "distance_m": 0.5,
                             "motion": [{"t": 0, "az": 30}, {"t": 18, "az": 70, "dist": 0.35}]}}]}
  ],
  "mix": {"ducking": [{"target": "amb_rain", "by": "wh_main", "depth_db": 4}], "limiter_db": -1.0}
}
```
