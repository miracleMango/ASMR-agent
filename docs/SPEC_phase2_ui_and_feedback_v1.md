# ASMRAgent 第二阶段（顺序 A）：产品级前端与时间定位反馈闭环规格书 v1

> **读者**：负责开发第二阶段前后端的代码 agent，以及项目负责人。
> **前提**：第一阶段生成流水线（T1–T6）已完成并冻结；本阶段**严禁破坏**第一阶段的 `asmr_agent/score/schema.py`、`edit_ops.py`、`Pipeline` 接口与已有 164+ 项单元测试。
> **目标**：先做出**手机端与电脑端均可戴耳机丝滑使用**的产品级 Web 前端 + FastAPI 后端 + 基于 `features.parquet` / `param_timeline.parquet` 的初版规则归因闭环（4–5 秒出 `v2` 并支持同时间点 A/B 切换），同时内建 ACM MM 用户研究与双盲试听模式，并为后续的 LLM 归因、双层记忆和验证门控预留干净接口。

---

## 0. 核心设计原则

1. **产品级听感体验 + 科研级实验工具合一**：
   - 平时打开就是一款极简、助眠、丝滑的个性化 ASMR 播放器与共创工作台；
   - 带上实验 URL 参数（如 `?mode=global_only`、`?mode=placebo`、`?mode=blind_ab`）即可直接作为 ACM MM 真人用户研究与线上盲听平台。
2. **双端原生级交互（手机 + 电脑）**：
   - 手机端竖屏单手可用（大触控目标 ≥ 44×44 px，底部悬浮播控，解决手机端手指难精准拖波形的问题）；
   - 电脑端宽屏工作台（波形时间轴 + 实时联动双耳声场雷达 + 演化时间线与参数对比）。
3. **双主题可切换（默认深夜助眠暗色微光风）**：
   - **深夜助眠暗色微光（`midnight`，默认）**：低眩光深炭靛底（`#0B0F1A` / `#131A2B`）、柔光呼吸感波形、温润琥珀/雾蓝点缀，关灯戴耳机听不刺眼；
   - **极简声学实验室浅色（`lab`）**：纯白/浅灰底（`#F8FAFC` / `#FFFFFF`）、高对比度细线与柔和学术配色，**一键切换后可直接高清截图放进论文 Figure 2**。
4. **现代 Web 工程规范**：
   - 前端实现时请优先遵循 **Modern Web Guidance**（使用原生 `color-scheme` 与 CSS 变量切换主题、原生 `<dialog>` 或 Popover 实现轻弹层、CSS Container Queries 做组件自适应、`prefers-reduced-motion` 降级动效、Media Session API 支持手机锁屏播控）。

---

## 1. 技术栈与目录结构

| 层 | 选型 | 说明 |
|---|---|---|
| 后端服务 | **FastAPI + Uvicorn**（复用现有 Python 3.11 环境） | 直接调用 `asmr_agent.pipeline.Pipeline` 与 `apply_edit` / `render_edit` |
| 前端框架 | **React 18 + TypeScript + Vite + Tailwind CSS** | 组件化清晰、生态成熟、打包后可由 FastAPI 静态托管（单端口启动，手机局域网直连） |
| 波形与框选 | **Wavesurfer.js v7 + Regions Plugin** | 成熟丝滑，支持缩放、拖拽框选、触摸交互、区域高亮与点击跳转 |
| 音频播放 | HTML5 `<audio>` / Web Audio API + Media Session API | **重点**：支持 `v1 / v2` 同一播放进度无缝切换；兼容 iOS Safari / Android Chrome / 桌面浏览器 |
| 3D 声场雷达 | **Canvas 2D / SVG 轻量化动效**（60fps） | 读取后端返回的 `param_timeline` 采样数据，按当前 `currentTime` 实时渲染各音轨光点（方位角 + 距离 + 活跃光晕），零重型 WebGL 依赖 |

**新增目录结构**：
```
014-asmr-agent/
├── asmr_agent/
│   ├── feedback/
│   │   ├── __init__.py
│   │   ├── schema.py          # 反馈、会话、归因、实验遥测的 Pydantic 模型
│   │   ├── store.py           # runs/<id>/feedback.jsonl 与 telemetry.jsonl 读写
│   │   └── attribution.py     # 初版规则归因器（接口预留给后续 LLM 归因 + 记忆）
│   └── web/
│       ├── __init__.py
│       ├── app.py             # FastAPI 应用（API + 托管 frontend/dist 静态文件）
│       └── blind_ab.py        # 双盲 A/B 试听任务管理与 CSV 导出
├── frontend/                  # Vite + React + TS 前端工程
│   ├── src/
│   │   ├── components/        # WaveformEditor, SpatialRadar, FeedbackDrawer, VersionToggle, ThemeToggle, BlindABView
│   │   ├── api/               # 强类型 API 客户端
│   │   ├── hooks/             # 音频同步、手势、遥测采集
│   │   └── styles/            # midnight / lab 双主题 tokens
│   └── package.json
└── tests/
    ├── test_feedback_schema.py
    ├── test_attribution_rules.py
    └── test_web_api.py
```

---

## 2. 感知标签词表（配置驱动，无缝对接形成性研究）

所有前端展示的一键感知标签**禁止硬编码在前端**，统一放在 `config.yaml` 的 `feedback.tags` 中，由 `GET /api/config` 下发。形成性研究（见 `SPEC_formative_study_v1.md`）完成后，只需更新 `config.yaml` 即可自动生效。

**初版默认词表**（写入 `config.yaml`）：

| `id` | 中文标签 | 极性 | 典型声学线索（供规则归因参考） |
|---|---|---|---|
| `harsh` | 刺耳 / 太尖 | negative | `hf_ratio` 高、`spectral_centroid_hz` 高 |
| `too_loud` | 太响 / 突兀 | negative | `rms_db` 偏高或相对邻域突增 |
| `too_close` | 太近 / 有压迫感 | negative | `distance_m < 0.35` 或 `abs(ild_db)` 过大 |
| `too_dense` | 太密 / 太乱 | negative | `onset_rate` 偏高或同时多条触发轨活跃 |
| `dislike_sound` | 不喜欢这个声音 | negative | 触发/环境素材替换候选（`replace_asset`） |
| `unnatural_space` | 空间感怪 / 飘忽 | negative | 方位跳变或单侧偏置过久 |
| `soothing` | 舒服 / 放松 | positive | 记录为正向锚点（后续验证门控的保护样本） |
| `tingles` | 有酥麻感 | positive | 记录为强正向锚点 |
| `great_space` | 空间感很好 | positive | 记录为正向空间锚点 |

---

## 3. 反馈数据结构与遥测日志（`asmr_agent/feedback/schema.py`）

### 3.1 单条反馈 `FeedbackItem`
```python
class FeedbackItem(BaseModel):
    feedback_id: str                  # uuid4 hex
    score_id: str
    version: int
    mode: Literal["full", "global_only", "placebo"]
    participant_id: str | None = None # 实验匿名编号，如 P01
    # 时间定位字段（global_only 模式下可为 None）
    t_start: float | None = None      # >= 0
    t_end: float | None = None        # > t_start
    tags: list[str] = []              # 来自 config.yaml 的 tag id
    polarity: Literal["negative", "positive", "mixed"]
    comment: str = ""                 # 可选自由文本
    overall_rating: int | None = None # 1–7 点整体舒适度（可选）
    created_at: str                   # ISO8601 UTC
```

### 3.2 交互遥测 `TelemetryEvent`（为未来路线 A 攒真实数据）
记录到 `runs/<score_id>/telemetry.jsonl`，不阻塞主流程：
- `event_type`: `play` / `pause` / `seek` / `region_select` / `quick_mark` / `tag_click` / `submit_feedback` / `version_switch` / `ab_vote`
- `t_audio_s`（音频内时间戳）、`wall_ms`（页面内相对毫秒，用于计算**反馈延迟**）、`version`、`participant_id`、`payload`（精简 JSON）。

### 3.3 归因与演化结果 `AttributionPlan`
```python
class ProposedEdit(BaseModel):
    op: str                           # 与 score/edit_ops.py 完全一致
    args: dict[str, Any]
    target_track_id: str | None = None
    target_event_id: str | None = None
    confidence: float                 # [0, 1]
    rationale: str                    # 面向用户的简短中文解释，如“0:30–0:35 翻书轨高频占比偏高，将低通降至 7500 Hz”

class AttributionPlan(BaseModel):
    feedback_id: str
    engine: str                       # "rule_v1"（后续扩展 "llm_v1" / "hybrid_v1"）
    edits: list[ProposedEdit]
    summary: str                      # 展示在前端演化卡片上的总说明
```

---

## 4. 初版规则归因器（`asmr_agent/feedback/attribution.py`）

本阶段（顺序 A）先实现**确定性、可解释、零 LLM 延迟**的 `RuleAttributor`，确保前端提交反馈后 **5 秒内出 `v2`**；同时定义统一协议 `Attributor(Protocol)`，后续无缝替换或叠加 LLM 归因与双层记忆。

**归因逻辑（当收到负向时间定位反馈 `[t_start, t_end]` 时）**：
1. 读取 `v<N>/features.parquet` 与 `v<N>/param_timeline.parquet` 在 `[t_start, t_end]` 内的切片；
2. 找出该时段内 `active == 1` 的音轨（排除 `__mix__`），按该时段平均 `rms_db` 排序，取主贡献音轨与对应事件（从 `param_timeline` 匹配 `event_id`）；
3. 按用户所选 `tags` 映射为安全、有界（严格在 `schema.py` 范围内）的编辑动作（参数步长放 `config.yaml`）：
   - `harsh` → 优先选该时段 `hf_ratio` 最高的活跃音轨：若 `lowpass_hz` 未设则设为 `8000` Hz，否则降低 `20%`（不低于 `3000` Hz）；同时 `high_shelf_db` 降 `2 dB`；
   - `too_loud` → 选 `rms_db` 最高的活跃事件：`gain_db` 降 `3 dB`；
   - `too_close` → 选 `distance_m` 最小的活跃事件：`distance_m` 乘 `1.6`（不超过音轨合理上限，耳语上限 `0.6 m`）；
   - `too_dense` → 若活跃轨为 `trigger`，将对应事件 `source.density_hz` 乘 `0.7`（不低于 `0.15 Hz`）；
   - `dislike_sound` → 若为 `trigger` 或 `retrieve` 模式 `ambience`，发起 `replace_asset` 排除当前 `asset_refs`；
   - `unnatural_space` → 降低运动幅度或将方位角向 `±60°` 柔和拉回；
4. 若仅有正向标签（`soothing / tingles / great_space`）：不修改乐谱（`edits=[]`），记入 `feedback.jsonl` 作为正向偏好锚点，前端提示“已记住你的偏好，将应用到后续生成”；
5. **假更新对照组（`mode == "placebo"`）**：走完全相同的 UI 等待动画（可配置模拟 2.5 秒延迟），但**不修改音频**（或复用同一音频副本为 `v<N+1>`），记录真实状态为 `placebo_noop` 到 `edits.jsonl` 与日志（UI 对被试不可见）。

---

## 5. FastAPI 后端接口（`asmr_agent/web/app.py`）

监听 `0.0.0.0:8000`（支持局域网手机通过电脑 IP 访问，如 `http://192.168.x.x:8000`；同时打印局域网访问地址，方便手机扫码/直连）。

| 接口 | 方法 | 作用 |
|---|---|---|
| `/api/config` | GET | 返回感知标签词表、可用主题、实验模式说明、当前 TTS 后端名 |
| `/api/runs` | GET | 列出 `runs/` 下已完成的音频列表（含 prompt、最新版本、时长、创建时间），方便直接选已有音频体验 |
| `/api/generate` | POST | `{prompt, duration_s, seed}` → 异步任务（返回 `job_id`），避免 HTTP 超时 |
| `/api/jobs/{job_id}` | GET | 轮询生成/演化任务状态（`queued / planning / rendering / done / error` + 进度阶段文案 + 结果 `score_id, version`） |
| `/api/runs/{score_id}/versions/{version}` | GET | 返回该版本元数据：`score`、可用音轨列表、精简后的 `param_timeline`（每 100 ms 一帧，供 3D 雷达渲染）、音频 URL、历史 `feedback` 与 `edits` |
| `/api/runs/{score_id}/versions/{version}/audio/{name}` | GET | 流式返回 `mix.mp3` / `mix.wav` / `stems/{track_id}.wav`（**必须支持 HTTP `Range` 请求**，否则 Safari/iOS 无法拖动进度条！） |
| `/api/runs/{score_id}/versions/{version}/feedback` | POST | 提交 `FeedbackItem` → 写入 `feedback.jsonl` → 触发归因与 `render_edit`（异步返回 `job_id`；若为纯正向反馈则同步返回） |
| `/api/telemetry` | POST | 批量上报交互遥测事件 |
| `/api/blind_ab/sessions` | POST / GET | 创建或获取双盲 A/B 试听任务（后端随机映射 A/B，前端绝不暴露版本号与条件名） |
| `/api/blind_ab/vote` | POST | 提交盲听选择（A 更好 / B 更好 / 差不多 + 可选理由），支持 `GET /api/blind_ab/export.csv` 导出 |

> [!IMPORTANT]
> **音频流必须支持 HTTP `Range`（206 Partial Content）**：iOS Safari 和部分安卓浏览器如果收不到 `Accept-Ranges: bytes` 会拒绝拖动音频进度条。FastAPI 的 `FileResponse` 原生支持 `Range`，直接使用即可，并写单元测试验证 `Range: bytes=0-1023` 返回 `206`。

---

## 6. 产品级前端交互与视觉规格（`frontend/`）

### 6.1 页面布局（响应式断点：`md = 768px`）

**电脑端（`≥ 768px`）：双栏沉浸工作台**
- **顶栏（极简 56px）**：品牌标识 `ASMRAgent`、新建提示词按钮 / 历史作品下拉、**主题切换按钮（深夜微光 🌙 / 浅色实验 ☀️）**、当前版本切换胶囊（`v1` · `v2` · `v3`，点击可在**同一播放时间点无缝切换**）。
- **主画布左栏（~64% 宽）**：
  - **多轨时间轴 + 主波形卡片**：Wavesurfer.js 渲染主波形；鼠标拖拽即可框选 `[t0, t1]`（已标注的负向段标柔珊瑚红、正向段标鼠尾草绿）；波形下方附一条紧凑的**活跃音轨色带**（紫=耳语、琥珀=触发音、青=环境音），让用户直观看到哪个时间点有哪些声音。
  - **快捷播放控制条**：播放/暂停、±5s 步进、循环选中片段（**Loop Selection**，方便反复细听那 5 秒是否刺耳）、音量滑块、**“一键对比上一版”**开关。
- **主画布右栏（~36% 宽）**：
  - **实时双耳 3D 声场雷达（核心视觉亮点）**：一个精致的同心圆声场图，中心是戴耳机头部轮廓；播放时根据 `param_timeline` 实时显示耳语/触发音光点在左耳、右耳、头后绕行的位置与呼吸光晕（距离越近光点越大越暖）。
  - **演化历史与归因说明抽屉**（`mode=full` 默认可折叠展开；实验对照组模式下隐藏）：展示上一轮“你标了 0:30–0:35 刺耳 → 系统定位到 `tr_page` 高频偏高 → 已将低通降至 7500 Hz”的透明卡片。

**手机端（`< 768px`）：单手助眠优先布局**
- **顶部紧凑栏**：标题 + 历史切换 + 主题切换 + 版本切换（`v1 / v2`）。
- **上半屏**：**双耳声场雷达**（可折叠）+ **可横向滑动的波形时间轴**（显示已有标记点）。
- **底部拇指热区（固定吸底，照顾安全区 `env(safe-area-inset-bottom)`）**：
  - 核心操作按钮：**“标记刚才 5 秒”**（默认框选 `[max(0, currentTime - 5), currentTime]`，并自动弹出底部半屏抽屉，用户可在抽屉里微调起止 ±1s、点一键感知标签、可选打字、提交）；
  - 播放/暂停、±5s、A/B 切换按钮。
- **底部抽屉（Bottom Sheet）**：一键感知标签采用大圆角胶囊按钮（多选，带触感微动画），上方显示 1–7 星/圆点整体舒适度评分，底部大按钮“提交并演化音频”。

### 6.2 论文实验模式（URL 参数控制）
- `?mode=full`（默认）：完整功能。
- `?mode=global_only`：隐藏波形框选与“标记刚才 5 秒”按钮，仅保留底部“整体舒适度 1–7 分 + 可选文字反馈 + 提交演化”（对应 RQ2 粗粒度基线）。
- `?mode=placebo`：界面与 `full` 完全一致，但提交给后端的 `mode` 为 `placebo`。
- `?mode=blind_ab&session=<id>&pid=<P01>`：进入极简**双盲 A/B 试听页**，只显示“音频 A”和“音频 B”两个大卡片（支持同一时间点来回切换对比）+ 三个选择按钮（A 更舒服 / B 更舒服 / 差不多）+ 进度条（如 `3 / 10`）。
- 可附加 `&pid=P01&hide_debug=1` 隐藏归因细节与新建提示词按钮，直接交给被试使用。

### 6.3 视觉规范（双主题 Tokens）
| Token | `midnight`（默认：深夜助眠暗色微光） | `lab`（浅色声学实验室 / 论文截图） |
|---|---|---|
| 页面背景 | `#0B0F1A`（带极淡径向靛蓝微光） | `#F8FAFC` |
| 卡片底色 | `rgba(19, 26, 43, 0.82)` + 轻微毛玻璃 | `#FFFFFF` + 1px `#E2E8F0` 边框 |
| 主文字 / 次文字 | `#F1F5F9` / `#94A3B8` | `#0F172A` / `#64748B` |
| 耳语 / 触发 / 环境色 | `#818CF8` / `#FBBF24` / `#2DD4BF` | `#4F46E5` / `#D97706` / `#0D9488` |
| 负向 / 正向反馈高亮 | `#FB7185` / `#34D399` | `#E11D48` / `#059669` |

---

## 7. 任务拆分与验收标准

| 任务 | 范围 | 依赖 | 验收标准 |
|---|---|---|---|
| **P2-1** | `asmr_agent/feedback/`（schema、store、初版 `RuleAttributor`）+ `asmr_agent/web/`（FastAPI 全部接口、Range 音频流、异步任务队列、双盲 A/B 导出）+ `config.yaml` 标签与规则参数 | T6（已完成） | `pytest` 覆盖 schema、每种标签的规则归因、Range 206 响应、提交反馈后异步生成 `v2`、假更新不改音频、盲听导出 CSV；**已有 164+ 项测试全部保持通过** |
| **P2-2** | `frontend/`（React + Vite + TS + Tailwind + Wavesurfer.js + 实时 3D 声场雷达 + 双主题 + 手机/电脑自适应 + 4 种实验模式）+ FastAPI 托管静态产物 | P2-1 | `npm run build` 零报错；桌面浏览器（1440px）与手机视口（390px）均无横向溢出；真实跑通“打开已有音频 → 框选/一键标记 5 秒 → 点‘刺耳’ → 5 秒内出 `v2` → 同时间点无缝切换 `v1/v2` → 切换浅色主题”全链路 |

**后续任务（本轮先不做，留好接口）**：
- **P2-3**：LLM 反馈归因器（替换/增强 `RuleAttributor`）+ RQ1 故障注入归因准确率实验；
- **P2-4**：双层自我演化（用户偏好记忆 + 跨用户策略库 + 历史正向锚点验证门控）+ 模拟用户大规模消融实验。
