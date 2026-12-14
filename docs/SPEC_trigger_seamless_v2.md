# T3-v2 工程规格书：触发音无缝缝合、同源一致性与自然尾音释音升级

> **版本**：v2.0（对应现有 T3 触发音模块与 T2 渲染边缘淡出升级）  
> **目标**：在不破坏任何冻结契约（`schema.py` / `edit_ops.py`）和 4~5 秒温重渲染性能的前提下，根治当前触发音的三大听感缺陷：
> 1. **跨源拼接感（“东一下西一下”）**：相邻触发音强行跨 Freesound 录音源轮换导致话筒/房间/材质跳变；
> 2. **边界生硬与连续纹理碎片化**：将刷麦、刮擦、揉纸、掏耳等连续纹理切成 ~0.25 s 碎片稀疏撒点；
> 3. **尾部“戛然而止”与底噪门限抽吸感**：硬截断切片 + 5 ms/20 ms 线性淡出 + 缺少自然释音曲线与房间粘合。
>
> **学术声学依据**：
> - **Lu, Wenyin & Zhang (IEEE TSAP 2004)** — *Audio Textures*: 基于频谱特征相似度的最优切点（Optimal Seam）搜索；
> - **Hoskinson & Pai (ICMC 2001)** — *Natural Grains*: 在能量谷底/声学变化最小点落刀；
> - **Schwarz et al. (DAFx 2011 / 2016)** — *Corpus-Based Concatenative Synthesis (CBCS)*: 同源/边界描述符约束 + 等功率互补窗重叠相加（Equal-Power OLA）；
> - **Bregman (1990)** — *Auditory Scene Analysis*: 维持声源与录制声学环境一致以保持听觉流连续性。

---

## 0. 冻结契约与不可破坏不变量（硬约束）

1. **严禁修改冻结契约**：不得修改 `asmr_agent/score/schema.py` 与 `asmr_agent/score/edit_ops.py` 的数据结构和校验规则。
2. **保持 `index.parquet` 列契约**：`INDEX_FIELDS` 仍为完全相同的 10 列（`clip_id, category, tags, duration_s, kind, source_url, freesound_id, author, license, file_path`）。`kind` 列允许取值由 `{"oneshot", "loop"}` 扩展为 `{"oneshot", "phrase", "loop"}`。
3. **100% 离线可复现与零新增 API 消耗**：
   - 本次升级必须能通过 `python scripts/build_library.py --rebuild-from-cache` 直接复用本地已缓存的 147 条 CC0 Freesound 原始 HQ 预览文件（`library/.build/previews/`），**不发起任何 Freesound 网络请求**。
   - 相同 `score` + 相同 `seed` 必须逐采样确定性复现（bit-exact deterministic）。
   - 温参数编辑（不改 `source`）必须继续满足 `api_calls.total == 0` 且 120 s 音频重渲染耗时 `< 10 s`。
4. **QA 门禁不降级**：`qa_report.json` 中 `finite`、`peak`、`loudness`（±0.5 LU）、`stem_consistency`（< -60 dB）、`clicks`（**0 clicks**）、`duration`（±0.05 s）必须全量通过。
5. **反馈归因与 `replace_asset` 闭环兼容**：
   - `dislike_sound` 触发 `replace_asset`（传入 `exclude: sorted(set(event.resolved.asset_refs))`）时，必须能顺滑切换到**下一个最匹配的录音源**（而不是卡死或重复命中同一源）。
   - `too_dense` 触发 `density_hz *= 0.7` 时，无论离散冲击模式还是连续纹理模式，均必须产生**可听且可量化**的密度/活跃度下降。

---

## 1. 声音发声机理分流（Impulse vs. Continuous Texture）

在 `config.yaml` 的 `trigger:` 节中新增配置项：

```yaml
trigger:
  retrieval_count: 8
  min_category_matches: 3
  # 连续纹理类：采用 Optimal-Seam 连续缝合，不再离散撒点
  texture_categories:
    - brushing
    - scratching
    - crinkling
    - ear_cleaning
    - fabric
    - hair
    - liquid
  # 离散冲击类（其余类别）：tapping, wood, keyboard, page_turn, scissors, mouth_sounds, other
  jitter_interval_multiplier_range: [0.7, 1.3]
  cluster_onsets_range: [2, 4]
  cluster_interval_s_range: [0.15, 0.4]
  cluster_density_divisor: 3
  pitch_variation_semitones: 1
  gain_variation_db: 2
  trim_fade_out_s: 0.15            # 升级：由 0.02s 线性改为 0.15s cos^2 释音
  min_tail_guard_s: 0.12           # 事件末尾保护带：避免在结束前 120ms 新起半截残音
  same_source_min_siblings: 2      # 同源变体 >=2 时严格锁定单一录音源
  velocity_phrase_db: 1.5          # 冲击型拟人化力度呼吸起伏幅度（乘以 variation）
  velocity_tone_lpf_hz_range: [6500, 18000]  # 轻敲略暖、重敲略亮的轻微音色联动
  texture:
    crossfade_s: 0.35              # 等功率交叉淡化窗口
    min_jump_distance_s: 1.5       # 同片段内部跳接最小距离，防止梳状滤波/循环感
    frame_s: 0.04                  # 特征分析窗 40 ms
    hop_s: 0.02                    # 特征分析帧移 20 ms
    num_log_bands: 16              # 80 Hz - 16 kHz 对数频带包络
    rms_valley_weight: 0.25        # 优先在能量相对柔和处缝合
    top_k_seams: 3                 # 从 Top-3 最低代价缝合点中按 seed 确定性采样
    phase_align_max_lag_s: 0.005   # ±5 ms 微相位互相关对齐，防止低频抵消
    pitch_variation_semitones: 0.35
    gain_variation_db: 1.0
    fade_in_s: 0.25
    fade_out_s: 0.45
    modulation_floor_db: -10.0     # 呼吸调制谷底（绝不跌到死寂 -inf）
    modulation_depth_range: [0.2, 0.75]
```

> **重要**：所有新增参数均放在 `config.yaml` 中，遵循项目“零魔法常数”约定。同时将 `layout.cache_version` 由 `'1'` 升级为 `'2'`，自动失效旧版碎片缓存。

---

## 2. 素材库离线升级与本地自录入口（`scripts/build_library.py` & `asmr_agent/tools/trigger/retrieve.py`）

### 2.1 新增连续长段提取（`kind = "phrase"`）
在 `config.yaml` 的 `library.slicing:` 中补充配置：
```yaml
  slicing:
    max_clips_per_source: 6        # 由 3 提高到 6，保证同源变体充足
    max_phrases_per_source: 2
    phrase_duration_s_range: [4.0, 15.0]
    phrase_edge_fade_s: 0.03
    onset_hop_samples: 480
    pre_roll_s: 0.025
    edge_fade_in_s: 0.005          # 保留 5 ms 快速起音淡入（保 ASMR 脆感）
    edge_fade_out_s_range: [0.05, 0.15]   # 升级：50–150 ms 自适应 cos^2 自然释音
    edge_fade_out_ratio: 0.18
    tail_decay_db_below_peak: 40.0
    valley_search_s: 0.12
    zero_cross_search_s: 0.005
    min_loop_duration_s: 4
```
同时适度放宽 `library:` 统计区间以容纳新增的 `phrase` 与更多同源 `oneshot`：
- `clips_per_category_range: [10, 90]`
- `approximate_clip_count_range: [300, 1200]`
- `target_clips_per_category: 36`（仅用于在线构建上限；`--rebuild-from-cache` 对所有已缓存源提取 `oneshot` + `phrase` + 保留 `loop`）

**`phrase` 提取规则**（针对每一条**非 `loop`** 且总长 `>= phrase_duration_s_range[0]` 的原始单声道音频）：
1. 找到活跃区间（`|mono| > peak * -40 dB`），裁去首尾纯静音。
2. 若有效长度 `>= 4.0 s`，最多切出 `max_phrases_per_source`（2）段不重叠的 `phrase`（每段 `[4.0 s, 15.0 s]`）：
   - 切点在目标边界 `±0.25 s` 内搜索 **50 ms 滑动 RMS 能量谷底**，再在 `±5 ms` 内对齐到**最近过零点**。
   - 施加 `phrase_edge_fade_s`（30 ms）半余弦淡入淡出：
     $$w_{\text{in}}(t) = \frac{1 - \cos(\pi t)}{2}, \quad w_{\text{out}}(t) = \cos^2\!\left(\frac{\pi t}{2}\right)$$
   - 用 `normalize_asset` 归一化到 `-20 dBFS` 活跃 RMS。
   - `clip_id` 命名：`{category}_{sound_id}_phrase_{ordinal}`。

### 2.2 `oneshot` 自然尾音切分（治“单段素材源头戛然而止”）
升级 `scripts/build_library.py` 中的 `_slices`：
1. 保持 `librosa.onset.onset_detect(..., backtrack=True)` 找起音，向前回退 `pre_roll_s`（25 ms），并在 `±zero_cross_search_s`（±5 ms）内对齐起音过零点。
2. **自然尾音截断（替代死切 `next_start`）**：
   - 在 `[start + min_len, min(next_start, start + max_len)]` 区间内：
     - 先计算 20 ms 滑动 RMS；
     - 若起音峰值之后存在 RMS 跌破 `peak_rms - tail_decay_db_below_peak`（-40 dB）的位置，取该位置 + `30 ms` 缓冲作为自然尾音终点；
     - 否则在 `min(next_start, start + max_len)` 向前 `valley_search_s`（120 ms）窗口内找 **局部最小 RMS 谷底**；
   - 将终点对齐到 `±5 ms` 内最近过零点。
3. **非对称 $\cos^2$ 包络（替代 5 ms 线性硬切）**：
   - 开头：`edge_fade_in_s`（5 ms）半余弦淡入，保持清脆瞬态；
   - 结尾：`tail_fade = clip(edge_fade_out_ratio * len(clip), 50 ms, 150 ms)`（且不超过 `len(clip) // 2`），使用 $\cos^2(\frac{\pi u}{2})$ 曲线自然收尾，彻底消灭每段录音底噪跌零时的“门限咔嗒/截断感”。

### 2.3 新增 CLI 离线重建模式：`--rebuild-from-cache`
- 命令：`python scripts/build_library.py --rebuild-from-cache [--library-dir library]`
- 行为：
  - 不需要 `FREESOUND_API_KEY`，**零网络请求**；
  - 从现有 `library/index.parquet` 与 `library/LICENSES.csv` 按 `(category, freesound_id)` 聚合原始元数据（`title, author, source_url, license, tags`）；
  - 在 `library/.build/previews/` 查找 `{freesound_id}.ogg` 或 `{freesound_id}.mp3`；
  - 重新运行升级后的 `_slices`（产出自然尾音 `oneshot` + 连续 `phrase`，原 `loop` 完整保留），清理该源旧的无引用 WAV 或通过原子替换更新 `index.parquet`、`clap_audio.npy`、`LICENSES.csv`；
  - 复用 `library/.build/embeddings/` 的 SHA-256 缓存，仅对新生成/变更的 WAV 计算 CPU CLAP 向量；
  - 更新 `print_stats` 表格，输出 `One-shots | Phrases | Loops | Total` 四列。

### 2.4 新增本地自录素材入库模式：`--local-dir <path>`
- 命令：`python scripts/build_library.py --local-dir <path> [--library-dir library]`
- 目录约定：`<path>/<category>/*.wav|flac|ogg`（`<category>` 必须是合法 `TriggerCategory`，文件名中的英文词自动解析为 `tags`，若同目录存在可选 `tags.yaml` 可覆盖标签）。
- 行为：
  - 分配确定性负整数 `freesound_id`（例如 `-int(sha256(rel_path)[:7], 16) - 1`，确保与正整数 Freesound ID 永不冲突）；
  - 元数据：`author="self"`、`license="https://creativecommons.org/publicdomain/zero/1.0/"`、`source_url=f"local://{rel_path}"`；
  - 走完全相同的 `_slices`（产 `phrase` + `oneshot`）与 CLAP 编码，**增量合并**进当前库并原子发布，同样无需 `FREESOUND_API_KEY`。

### 2.5 `AssetLibrary` 与 `CachedLibrary` 同源检索接口（`retrieve.py` & `assets.py`）
1. `Match` dataclass 新增带默认值的字段（向后兼容所有旧单测）：
   ```python
   @dataclass(frozen=True)
   class Match:
       clip_id: str
       tags: tuple[str, ...]
       similarity: float
       freesound_id: int | None = None
       kind: str = "oneshot"
   ```
   `AssetLibrary.rank` 填充真实的 `freesound_id`（`int`）与 `kind`（`str`）。`CachedLibrary.rank` 序列化与反序列化这两个字段（兼容旧缓存 JSON 中缺失时的默认值）。
2. 在 `AssetLibrary` 和 `CachedLibrary` 上新增方法：
   ```python
   def source_siblings(
       self,
       clip_id: str,
       *,
       kind: str | None = None,
       category: str | None = None,
       excluded_assets: Collection[str] = (),
   ) -> list[str]:
   ```
   - 返回与 `clip_id` 具有相同 `freesound_id`（且若指定 `category`/`kind` 则匹配，排除 `excluded_assets`）的所有 `clip_id`，按确定性顺序（`clip_id` 排序，主 `clip_id` 优先排第一）返回。
   - **关键**：`CachedLibrary.source_siblings` 直接查 `self.base.index`（纯本地 Parquet 索引读取，**绝不触发 CLAP 推理**），确保温编辑与离线回放零 API/模型开销。
3. 在 `assets.py` 的 `prepared_audio` 中：
   - 对 `TriggerSource` 额外将 `category`、`rhythm`、`density_hz` 纳入 `inputs` 哈希（避免未来修改参数但 `onsets_s` 为 `None` 时错误命中旧缓存）。

---

## 3. 连续纹理最优缝合引擎（新增 `asmr_agent/tools/trigger/texture.py`）

针对 `source.category in trigger.texture_categories` 的触发音事件，实现 **Descriptor-Matched Optimal-Seam Equal-Power OLA Stitching**：

### 3.1 候选源选择（100% 同源）
1. 先调用 `library.rank(source.query, seed=seed, category=source.category, kind="phrase", excluded_assets=excluded_assets)`；
2. 若无结果，尝试 `kind="loop"`（同 `category`）；
3. 若仍无结果（例如单测 mock 库只有 `oneshot`），**优雅降级**到第 4 节的离散冲击模式（并可记录一条 info/warning 供诊断，不抛异常）。
4. 选中 Top-1 `match`，通过 `library.source_siblings(match.clip_id, kind=match.kind, category=source.category, excluded_assets=excluded_assets)` 获取同一录音源的 `phrase` 集合作为拼接池（通常 1–2 段 4–15 s 连续录音）。

### 3.2 声学帧特征提取（纯 NumPy + SciPy，零重依赖）
对候选池中每段音频计算帧序列 $F \in \mathbb{R}^{N \times (B+2)}$（窗长 `frame_s = 40 ms`，帧移 `hop_s = 20 ms`，Hann 窗 STFT）：
- $B = 16$ 维 **对数频率带 log-magnitude 包络**（在 `[80 Hz, 16000 Hz]` 之间对数均匀分带，描述频谱音色与亮度）；
- 1 维 **帧 log-RMS 能量**（描述瞬时响度）；
- 1 维 **频谱平坦度（Spectral Flatness）**（描述沙沙噪声感 vs 谐波成分）。
对所有特征按同源池内做逐维 z-score 标准化。

### 3.3 多帧最优缝合点搜索（Minimum-Cost Seam Search）
设当前已拼接尾部来自片段 $A$，目标总采样数为 $N_{\text{target}}$，交叉淡化长度 $L_{\text{xfade}} = \min(\text{round}(0.35 \cdot f_s), \lfloor 0.25 \cdot \min(\text{len}(A), \text{len}(B)) \rfloor)$（对应 $K$ 帧）：
1. **单段即足够长**：若 $\text{len}(A) \ge N_{\text{target}}$，直接按确定性随机起点从 $A$ 的内部截取连续窗口（起止位置对齐局部能量谷底/过零点），**零缝合点、100% 原生连续**！
2. **需要跨越拼接时**：
   - 若同源池有多个 `phrase`，优先交替切换不同 sibling（$B \ne A$）；若只有 1 段，允许 $B = A$，但强制**最小跳接距离** $|t_{\text{out}} - t_{\text{in}}| \ge \max(1.5\text{ s}, 2 L_{\text{xfade}})$（避免出现短周期机械循环或梳状滤波）。
   - 出口候选帧 $t_{\text{out}} \in [0.55 \cdot N_A, \; 0.90 \cdot N_A - K]$，入口候选帧 $t_{\text{in}} \in [0.08 \cdot N_B, \; 0.45 \cdot N_B]$。
   - **多帧轨迹代价函数**（同时约束整个交叉淡化窗内的音色一致与能量谷底）：
     $$C(t_{\text{out}}, t_{\text{in}}) = \frac{1}{K} \sum_{k=0}^{K-1} \left\| F_A[t_{\text{out}} + k] - F_B[t_{\text{in}} + k] \right\|_2^2 \;+\; \lambda_{\text{rms}} \cdot \max\!\left(0, \;\bar{e}_{AB}(t_{\text{out}}, t_{\text{in}})\right)$$
     其中 $\bar{e}_{AB}$ 为出口与入口窗口的平均标准化 log-RMS 能量，$\lambda_{\text{rms}} = 0.25$。
   - 用向量化 NumPy 矩阵计算（4–15 s 片段仅约 200–750 帧，单次搜索耗时 `< 5 ms`！）。
   - 从代价最低的 Top-3（`top_k_seams = 3`）候选对中用 `selection_rng` 确定性随机选 1 对（让 60–120 s 长事件的多次接缝各不相同、拒绝周期性重复感）。

### 3.4 微相位对齐 + 等功率重叠相加（Micro-Phase Align + Equal-Power OLA）
1. **微相位对齐**：在 `t_in ± 5 ms` 范围内，搜索使 $A_{\text{overlap}}$ 与 $B_{\text{overlap}}$ 归一化互相关最大的微小采样偏移 $\delta$（避免低频反相抵消）。
2. **等功率互补窗**：
   $$w_{\text{out}}(u) = \cos\!\left(\frac{\pi u}{2}\right), \quad w_{\text{in}}(u) = \sin\!\left(\frac{\pi u}{2}\right), \quad u \in [0, 1]$$
   $$\text{seam}[n] = w_{\text{out}}[n] \cdot A_{\text{overlap}}[n] + w_{\text{in}}[n] \cdot B_{\text{overlap}}[n]$$
   由于 $w_{\text{out}}^2 + w_{\text{in}}^2 \equiv 1$，对非相干纹理（刷麦/摩擦/揉纸/雨滴）缝合处能量严格恒定，无音量塌陷或抽吸感。
3. **轻微有机变化（响应 `source.variation`）**：
   - 在每段拼接片段进入 OLA 前，施加微小音高漂移（`±0.35 * variation` 半音，`soxr` 重采样）与增益漂移（`±1.0 * variation` dB），避免长段听觉疲劳。

### 3.5 连续呼吸节奏包络（响应 `density_hz` 与 `rhythm`）
连续纹理不应出现归零断层，但仍必须忠实响应乐谱与反馈演化对 `density_hz` / `rhythm` 的调控（例如用户标 `too_dense` 后 `density_hz *= 0.7`）：
- 生成平滑的连续增益包络 $g(t) \in [g_{\min}, 1.0]$，谷底 $g_{\min} = 10^{\text{modulation\_floor\_db} / 20}$（默认 `-10 dB`，即永不断裂至静音）：
  - 调制频率与 `density_hz` 成正比（映射至温和的 ASMR 抚触呼吸周期，例如 `rate_hz = clip(0.35 * density_hz, 0.12, 1.5)`）；
  - `regular`：平滑余弦波（规律抚触感）；
  - `jittered`：低通平滑的随机相位/间隔呼吸波（自然随机轻重）；
  - `clustered`：成组 2–3 次轻抚波峰 + 柔和呼吸回落（真实 ASMR 主播手法）。
- 额外引入轻度**密度能量联动**：当 `density_hz` 降低时，包络均值与峰值占空比平滑下降，确保 `too_dense` 反馈编辑在感知和声学特征上均有清晰收益。

### 3.6 自然边界淡入与长释音 + `Resolved` 语义
- 在 `texture` 合成结果首尾施加 `fade_in_s = min(0.25 s, 0.25 * dur)`（半余弦）和 `fade_out_s = min(0.45 s, 0.30 * dur)`（$\cos^2$ 长释音）。
- 返回的 `Resolved`：
  - `asset_refs`: 本事件实际使用到的同源 `phrase`/`loop` `clip_id` 列表（去重保序，供 `replace_asset` 整源排除与 `prepared_audio` 缓存）；
  - `onsets_s`: **`None`**（合法 `schema.py` 值！这样 `qa.py` 会对整条纹理轨**不做任何内部豁免**地做全样本 click 检测，直接以 0-click 验证缝合质量！）。
- **Replay 确定性**：当 `event.resolved` 已存在且 `onsets_s is None` 且无 `excluded_assets` 时，直接按 `event.resolved.asset_refs` 加载片段并复现相同 `seed` 缝合，**不调用 CLAP**！

---

## 4. 离散冲击型同源凝聚与拟人化编排（升级 `asmr_agent/tools/trigger/arrange.py`）

针对 `tapping, wood, keyboard, page_turn, scissors, mouth_sounds, other`（及纹理库缺失时的降级路径）：

### 4.1 同源锁定（Same-Source Cohort Locking）
1. 优先以 `kind="oneshot"` 调用 `library.rank(...)`（若结果为空，回退 `kind=None` 兼容 mock 库）。
2. 取 Top-1 匹配 `primary = matches[0]`，调用 `library.source_siblings(primary.clip_id, kind=primary.kind, category=source.category, excluded_assets=excluded_assets)` 获取同源变体池 `cohort`。
3. **锁定策略**：
   - 若 `len(cohort) >= same_source_min_siblings`（默认 2）：**候选池严格锁定为 `cohort`**，彻底杜绝跨话筒/跨房间混拼！此时维持相邻触发不连续重复同一 `clip_id`（`ref != previous_ref`），防止机关枪效应。
   - 若 `len(cohort) == 1`（单一素材源或仅剩 1 条未排除片段）：允许复用该单一片段（放宽此特例下的 `a != b` 异常），并自动把微音高/增益/音色变化系数提升 1.25× 保持自然感，**不强行拉入完全不同房间的录音**！
   - 若 `previous_resolved` 传入（仅做 layout 移动、无 `excluded_assets`）：保持原有逻辑，完全复用 `previous_resolved.asset_refs`，不调 CLAP。

### 4.2 拟人化力度呼吸与轻重音色联动（Humanized Phrasing）
- 保持 `_onsets` 的节律公式和统计均值不变（保证 `test_density_and_intervals` 全部通过）。
- 对每一下敲击（当 `source.variation > 0`）：
  - **相关力度曲线**：用慢变正弦包络（周期 4–7 秒，随机初相）产生 `±velocity_phrase_db * variation` 的自然强弱起伏 + 小幅随机微扰 `±0.8 dB * variation`，替代纯独立白噪声式音量乱跳；
  - **轻重音色联动（Velocity-to-Brightness）**：对偏轻的敲击施加轻度一阶低通（截止频率在 `[6500 Hz, 18000 Hz]` 间随力度插值），模拟真实手指轻敲木头/玻璃时高频更柔和的物理规律。

### 4.3 自然收尾（治“末次敲击戛然而止”）
1. **末尾保护带（`min_tail_guard_s = 0.12 s`）**：当事件总长 `> 0.5 s` 且 `previous_resolved is None` 时，过滤掉落在 `(end_s - min_tail_guard_s, end_s)` 内的新起音（若过滤会导致无起音，则保留第一个起音），避免事件结束前 50 ms 刚起一个半截残音就被砍断。
2. **$\cos^2$ 自然释音截断**：当单次敲击超出事件末尾 `remaining` 时，用 `trim_fade_out_s = 0.15 s`（默认，受限于 `len(hit)`）的 **$\cos^2(\frac{\pi u}{2})$** 曲线淡出（替代旧版 `0.02 s` 线性淡出）。

---

## 5. 渲染器边缘曲线与房间粘合（`renderer.py`、`config.yaml`、`asmr_guidelines.md`）

1. **`asmr_agent/render/renderer.py` (`_event_signal`)**：
   - 将线性事件淡入/淡出（`np.linspace(0, 1, ...)`）升级为平滑的**半余弦 / $\cos^2$ 曲线**：
     - 淡入：`0.5 * (1 - np.cos(np.pi * u))`
     - 淡出：`np.cos(0.5 * np.pi * u) ** 2`
   - 保持 `fade_in_s`、`fade_out_s` 参数语义与全量单测边界条件不变（起止端点严格为 `0.0` 与 `1.0`）。
2. **`config.yaml` 极近场微混响预设**：
   - 将 `render.mixer.reverb` 参数微调为贴耳微房间音色：`room_size: 0.12`、`damping: 0.72`（短促温润、绝无澡堂金属回声）。
   - **不修改 `schema.py` 中 `reverb_send` 的默认值 `0.0`**（防止破坏现有 T2 混音器与分轨一致性单测）。
3. **`asmr_agent/planner/prompts/asmr_guidelines.md`**：
   - 补充两条简短编排指导：
     - 触发音和环境音事件建议使用稍长的柔和边缘（`fade_in_s: 0.15–0.35`, `fade_out_s: 0.25–0.5`），消除段落切换的生硬感；
     - 为贴耳触发音和耳语轨道设置轻微的共享房间微混响（`reverb_send: 0.04–0.08`），把各轨道粘合在同一安静房间的物理空气中。

---

## 6. 验收标准与交付物（Acceptance Criteria）

### 6.1 自动化测试（必须 100% 通过）
1. 全量现有单元测试通过（`pytest`）。对明确变更为 $\cos^2$ 曲线或同源锁定的旧测试断言（如 `tests/test_arrange.py::test_trim_fades_last_hit_at_event_end`），按新规格同步更新并注明理由。
2. **新增 `tests/test_texture_stitch.py`**：
   - 验证连续纹理模式输出精确长度、`float32`、全有限值、相同 `seed` 逐采样确定性、replay 不调用 CLAP；
   - 验证 **`qa._click_count == 0`**（在 `onsets_s=None` 零豁免条件下！）；
   - 验证**等功率 RMS 连续性**：每个缝合点前后 150 ms 与缝合窗内 RMS 偏差 `< 1.5 dB`；
   - 验证**最优缝合优于随机切点**：在同一长片段上，Optimal-Seam 的缝合边界对数频谱 L2 跳变严格小于随机切点拼接均值；
   - 验证 **`too_dense` 响应**：`density_hz` 降为 0.7× 后，调制包络周期拉长且活跃度/包络能量有可测变化。
3. **新增 `tests/test_same_source_cohesion.py`**：
   - 验证多源测试库中，离散冲击事件锁定单一 `freesound_id`（`unique_sources == 1`）；
   - 验证 `replace_asset` 排除当前 `asset_refs` 后能正确切换到下一个录音源；
   - 验证单变体源不崩溃且带变化系数；
   - 验证 `build_library.py --rebuild-from-cache` 与 `--local-dir` 在临时目录离线跑通（零网络请求），且产出 `phrase` + 自然尾音 `oneshot`。

### 6.2 真实素材库重建与 AB 听感验证包
1. 运行 `.\.venv\Scripts\python.exe scripts/build_library.py --rebuild-from-cache`，核对全部 14 个类别的 `oneshot / phrase / loop` 数量表（100% CC0，零网络调用）。
2. 新增脚本 `scripts/demo_seamless_ab.py`，输出到 `runs/t3_v2_ab_demo/`：
   - 选取 4 个代表场景（`tapping`、`brushing`、`crinkling`、`ear_cleaning`），每个场景生成 20 s 双耳对比音频：
     - `*_v1_legacy.wav`（模拟旧版：跨源随机轮换 + 0.25 s 离散切片 + 20 ms 线性硬切）
     - `*_v2_seamless.wav`（新版 T3-v2：同源锁定 / Optimal-Seam 连续缝合 + $\cos^2$ 自然释音 + 轻微近场微混响）
   - 自动打印并保存 `metrics.json` 量化对比表：每事件独立源数（`unique_sources`）、边界频谱跳变（`seam_spec_jump`）、接缝 RMS 跌落（`seam_rms_dip_db`）、末尾 150 ms 衰减平滑度、click 数。
3. 端到端回归：任选 `prompts_testset/test_prompts.yaml` 中 3 条代表提示词（覆盖敲击、刷麦、掏耳），用真实管线（fixture TTS 即可）跑完整渲染 + 一次温参数编辑，验证 3/3 通过 `qa_report.json` 且温重渲染 `< 10 s`、`api_calls.total == 0`。

### 6.3 决策与文档记录
- 在 `DECISIONS.md` 追加一条 `T3-v2` 工程决策记录，简述：纹理/冲击双模式、Optimal-Seam 特征与代价函数、同源锁定与单变体降级、$\cos^2$ 释音曲线与 `cache_version: '2'`。
