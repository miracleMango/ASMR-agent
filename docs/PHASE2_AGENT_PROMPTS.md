# 第二阶段与形成性研究：代码 Agent 提示词模板

> 使用方法：每个任务新开一个上下文干净的 agent 会话，先粘贴“通用开头”，再粘贴对应任务。
> 推荐并行方式：**F1（形成性研究）** 完全独立，可随时并行；**P2-1（后端 API 与规则归因）** 完成后再启动 **P2-2（产品级前端）**。

---

## 通用开头（P2-1 / P2-2 粘贴）

```
你是本项目的全栈开发工程师。第一阶段生成流水线（T1–T6）已完成并冻结。

【必读】开始写代码前，请完整阅读 docs/SPEC_phase2_ui_and_feedback_v1.md 与根目录的 DECISIONS.md。

【工作规则】
1. 严禁修改第一阶段冻结的 asmr_agent/score/schema.py、edit_ops.py 及破坏已有 164+ 项单元测试。
2. 规格书写明的严格照做；不清楚的地方先问我；自主决定记录进 DECISIONS.md。
3. 所有感知标签、规则归因步长、端口等参数放进 config.yaml，禁止魔法数字。
4. 运行环境：Windows + PowerShell，Python 3.11。路径用 pathlib，密钥从 .env 读取。

【完成时请汇报】
- 完成内容与对应章节
- 新增/修改文件列表
- 测试命令与结果摘要
- 写入 DECISIONS.md 的决定
- 需要我人工验收的操作步骤
```

---

## P2-1：反馈数据契约、初版规则归因器与 FastAPI 后端

```
你负责 P2-1（对应 docs/SPEC_phase2_ui_and_feedback_v1.md 第 2–5 节）。

【具体要求】
1. 在 config.yaml 中加入 feedback.tags（第 2 节初版词表）与规则归因参数（低通步长、增益步长、距离倍率等）。
2. 实现 asmr_agent/feedback/schema.py（FeedbackItem、TelemetryEvent、AttributionPlan）与 store.py（读写 runs/<id>/feedback.jsonl 与 telemetry.jsonl）。
3. 实现 asmr_agent/feedback/attribution.py：定义统一 Attributor Protocol（为后续 LLM 归因与双层记忆预留接口），并实现初版 RuleAttributor，读取 v<N>/features.parquet 与 param_timeline.parquet，将负向时间定位反馈映射为合法、有界的 edit_ops 动作；正向反馈记录为偏好锚点不改音频；placebo 模式走完整记录但音频不变。
4. 实现 asmr_agent/web/app.py 与 blind_ab.py：实现第 5 节全部 API，包括异步任务队列（生成/演化不阻塞 HTTP）、支持 HTTP Range (206) 的音频流接口、精简版 param_timeline 下发（100 ms 步长供 3D 雷达使用）、以及双盲 A/B 会话与 CSV 导出；若 frontend/dist 存在则由 FastAPI 托管为根路径静态站点。
5. 启动服务时在终端同时打印本机地址（http://127.0.0.1:8000）与局域网 IP 地址，方便手机连同一 Wi-Fi 直接访问。

【完成标准】
- tests/test_feedback_schema.py、tests/test_attribution_rules.py、tests/test_web_api.py 全部通过（不依赖真实外部 API）。
- 验证 Range: bytes=0-1023 请求返回 206 Partial Content。
- 验证提交一条“刺耳”反馈后能真实驱动 render_edit 在 10 秒内产出 v2，且 placebo 模式音频与 v1 一致。
- 已有第一阶段测试全部保持通过。
```

---

## P2-2：产品级响应式前端（手机 + 电脑双端 + 3D 雷达 + 双主题）

```
你负责 P2-2（对应 docs/SPEC_phase2_ui_and_feedback_v1.md 第 0、1、6 节）。P2-1 后端 API 已完成，请先查看 asmr_agent/web/app.py 确认实际路由与字段。

【核心质量要求：以真实产品标准打造】
- 这不是粗糙的科研 Demo，而是手机和电脑端都要能戴耳机丝滑体验的现代产品，同时浅色主题要能直接高清截图放进 ACM MM 论文。
- 请在实现弹层、主题切换、响应式布局、动效前遵循现代 Web 最佳实践（如 color-scheme + CSS 变量双主题、原生 dialog/popover、prefers-reduced-motion、Media Session API）。

【具体要求】
1. 在 frontend/ 初始化 React + TypeScript + Vite + Tailwind CSS + Wavesurfer.js v7（含 Regions 插件）。
2. 实现双主题一键切换：默认深夜助眠暗色微光风（midnight），一键切换极简声学实验室浅色风（lab），持久化到 localStorage。
3. 桌面端（>=768px）双栏工作台：左侧 Wavesurfer 波形（拖拽框选 [t0, t1]、高亮已有正负向标注、选中段循环 Loop、下方附活跃音轨色带）+ 右侧实时同步的 3D 双耳声场雷达（按播放进度从 param_timeline 实时渲染耳语/触发/环境光点与距离光晕）+ 可折叠的归因演化说明卡。
4. 手机端（<768px）单手助眠布局：底部吸底拇指热区提供“标记刚才 5 秒”一键按钮，弹出底部抽屉（Bottom Sheet）微调起止时间、大按钮多选感知标签（从 /api/config 动态加载）、1–7 分舒适度与可选文字，提交后展示丝滑演化进度。
5. 实现版本无缝切换（v1 / v2 / v3 保持当前播放进度秒切 A/B 试听）。
6. 完整支持 4 种 URL 实验模式：full、global_only（隐藏时间框选与快捷标记）、placebo、blind_ab（双盲 A/B 试听页），并静默上报交互遥测到 /api/telemetry。
7. 配置 Vite build 输出到 frontend/dist，确保 FastAPI 单端口启动即可同时提供 API 与前端页面。

【完成标准】
- npm run build 零 TypeScript 和打包报错。
- 在 1440px 桌面视口与 390px 手机视口下验证布局无横向溢出、无按钮遮挡、暗色/浅色主题对比度清晰。
- 给出启动命令与手机局域网访问步骤，方便我戴耳机实测。
```

---

## F1：形成性研究（独立 Agent，随时可并行启动）

```
你是一个独立的研究助手，负责完成 ASMRAgent 论文的形成性研究（Formative Study）。

【必读】请完整阅读 docs/SPEC_formative_study_v1.md。

【工作规则】
1. 严格遵守第 1 节的合规与伦理边界：仅采集公开数据，优先使用 YouTube Data API v3；入库前立刻剥离所有用户名、用户 ID 等 PII；不绕过任何登录、反爬或验证码。
2. 所有脚本与输出放在 research/formative/；原始数据目录 research/formative/data/ 加入 .gitignore。
3. 聚类编码可调用 .env 中的 DEEPSEEK_API_KEY。

【需要我提供】YOUTUBE_API_KEY（写入 .env）。如果我暂时没有 YouTube API Key，请先问我如何获取或是否有本地已导出的公开评论样本。

【完成标准】
- 完成 research/formative/ 下的采集脚本、分析脚本、coding_sample_100.csv、report.md 和 proposed_tags.yaml。
- 在汇报中直接贴出：总评论数、听感反馈占比、时间戳反馈占比、以及聚出的感知标签分布表，供我审核后更新进 config.yaml。
```
