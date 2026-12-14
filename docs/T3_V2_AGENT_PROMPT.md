# 代码 Agent 交接提示词：T3-v2（触发音无缝缝合、同源一致性与自然尾音升级）

请在一个干净上下文中完成 **T3-v2** 开发与验收。

## 任务目标
解决当前触发音合成的三大听感问题：
1. 相邻触发音跨不同 Freesound 录音源轮换导致的“东拼西凑 / 换话筒换房间”感；
2. 刷麦、刮擦、揉纸、掏耳等连续纹理被切成 ~0.25 s 碎片稀疏撒点导致的断续感；
3. 切片与事件尾部硬切 + 20 ms 线性淡出导致的“戛然而止 / 底噪跌零”感。

## 必读文档与代码（开工前先完整阅读）
1. **主规格书（严格逐条实现）**：`docs/SPEC_trigger_seamless_v2.md`
2. 冻结契约（**只读，严禁修改**）：`asmr_agent/score/schema.py`、`asmr_agent/score/edit_ops.py`
3. 现有相关实现与测试：
   - `config.yaml`
   - `scripts/build_library.py`
   - `asmr_agent/tools/trigger/retrieve.py`
   - `asmr_agent/tools/trigger/arrange.py`
   - `asmr_agent/assets.py`
   - `asmr_agent/render/renderer.py`
   - `asmr_agent/render/mixer.py`
   - `asmr_agent/analysis/qa.py`
   - `asmr_agent/planner/prompts/asmr_guidelines.md`
   - `tests/conftest.py`、`tests/test_arrange.py`、`tests/test_build_library.py`

## 严格红线
1. **不得修改** `asmr_agent/score/schema.py`、`asmr_agent/score/edit_ops.py` 和 `INDEX_FIELDS` 的 10 列结构。
2. **不得修改** `schema.py` 中 `reverb_send` 默认值（保持 `0.0`，避免破坏现有混音与确定性测试）。
3. 本机已缓存 147 条原始 CC0 Freesound HQ 预览在 `library/.build/previews/`，**不要发起任何 Freesound 在线请求**，务必通过新实现的 `--rebuild-from-cache` 完成离线重建。
4. 使用项目虚拟环境 `.\.venv\Scripts\python.exe` 运行测试与脚本；**不要执行 `git commit` 或 `git push`**，交由架构师验收后再提交。
5. 如果实现过程中发现任何规格歧义或与现有测试存在不可调和的冲突，先停下来明确列出选项向我确认，不要擅自绕开断言。

## 执行顺序建议
1. 更新 `config.yaml`（新增 `trigger.texture_categories`、`trigger.texture`、`library.slicing` 扩展参数、`render.mixer.reverb` 贴耳预设、`layout.cache_version: '2'`）。
2. 升级 `scripts/build_library.py`（自然尾音 `oneshot` 切分 + `phrase` 提取 + `--rebuild-from-cache` + `--local-dir` + 4 列统计表）。
3. 升级 `asmr_agent/tools/trigger/retrieve.py` 与 `asmr_agent/assets.py`（`Match` 附带 `freesound_id`/`kind`、`source_siblings()`、`prepared_audio` 缓存键补齐）。
4. 新增 `asmr_agent/tools/trigger/texture.py`（对数频带 + log-RMS + 平坦度特征、多帧 Optimal-Seam 搜索、±5 ms 微相位互相关对齐、Equal-Power $\sin/\cos$ OLA、密度呼吸调制、$\cos^2$ 自然首尾淡入释音）。
5. 升级 `asmr_agent/tools/trigger/arrange.py`（按 `texture_categories` 分流；离散冲击型实现同源锁定、拟人化力度起伏 + 轻重低通音色联动、末尾保护带与 150 ms $\cos^2$ 释音）。
6. 升级 `asmr_agent/render/renderer.py`（`_event_signal` 改为半余弦淡入 + $\cos^2$ 淡出）与 `asmr_agent/planner/prompts/asmr_guidelines.md`。
7. 编写并通过 `tests/test_texture_stitch.py`、`tests/test_same_source_cohesion.py` 以及全量 `pytest`。
8. 运行 `.\.venv\Scripts\python.exe scripts/build_library.py --rebuild-from-cache` 重建真实素材库，并编写运行 `scripts/demo_seamless_ab.py` 生成 4 场景 AB 对比音频与量化报告（`runs/t3_v2_ab_demo/`），再跑 3 条 `test_prompts.yaml` 端到端回归（含 1 次温编辑）。
9. 追加 `DECISIONS.md` 中的 T3-v2 决策记录。

## 完成后请汇报
1. 修改/新增文件清单；
2. 全量 `pytest` 结果（总通过数、更新的旧断言说明）；
3. `--rebuild-from-cache` 后 14 类的 `oneshot / phrase / loop` 统计表；
4. `runs/t3_v2_ab_demo/metrics.json` 关键指标对比（v1 vs v2：独立源数、边界频谱跳变、接缝 RMS 跌落、click 数）及可试听 WAV 路径；
5. 3 条端到端回归的 QA 通过情况与温编辑耗时。
