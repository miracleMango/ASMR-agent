# ASMRAgent 形成性研究规格书 v1（独立任务 F1）

> **读者**：负责形成性研究（Formative Study）的独立 agent，以及项目负责人。
> **目的**：通过分析公开 ASMR 视频下的真实听众评论与时间戳反馈，完成两件事：
> 1. **论文实证证据**（ACM MM 第 3 节 Formative Study）：用真实数据量化证明“听众对 ASMR 的主观反馈天然高度个性化且大量带有时间定位（timestamped）”，统计各类负向/正向感知反馈的占比与典型匿名例句；
> 2. **工程直接产出**：基于真实高频感知词聚类，输出一份可直接写入 `config.yaml` 的 **`feedback.tags` 词表**，供第二阶段前端与归因模块使用。

---

## 1. 合规与伦理边界（严格遵守）

1. **只采集公开、免登录可访问的数据**，优先使用官方公开接口（**YouTube Data API v3**，免费额度每天 10,000 units，完全合规）。
2. **禁止保存任何可识别个人身份的信息（PII）**：采集入库前立即丢弃作者用户名、用户 ID、头像、主页链接，仅保留视频类别、匿名评论文本、点赞数、是否含时间戳。
3. **遵守平台速率限制**，不绕过反爬、不破解登录、不解验证码。
4. 若补充 B 站公开弹幕/评论作为中文对照样本，同样严格控频并彻底脱敏匿名；若遇接口限流或需要登录，直接停下来报告，不尝试绕过。
5. 原始采集文件存入 `research/formative/data/`（加入 `.gitignore`，不提交到公开仓库），只把聚合统计脚本、编码表、汇总报告和脱敏后的词表提交到 git。

---

## 2. 采样与分析流程

### 2.1 样本池设计
- 覆盖 **5 大类 ASMR 场景**（与 `prompts_testset/test_prompts.yaml` 对齐）：
  1. 耳语 / 哄睡（Whisper / Sleep）
  2. 掏耳 / 角色扮演（Ear cleaning / Roleplay）
  3. 触发音（Tapping / Scratching / Brushing / Page turn / Crinkling）
  4. 空间 / 双耳游走（3D / Binaural / Left-to-right）
  5. 纯环境 / 助眠白噪（Rain / Fireplace / Ambience）
- 每类选 **6–10 个高播放量公开视频**（总计 30–50 个视频），每个视频抓取前 100–200 条热门公开评论（目标总评论池 **3,000–6,000 条**）。

### 2.2 过滤与统计指标（直接进论文表格）
1. **时间戳比例**：用正则 `(?<!\d)(?:\d{1,2}:)?\d{1,2}:\d{2}(?!\d)` 识别含显式时间戳的评论占比（以及在“含听感评价的评论”中带时间戳的占比）。
2. **听感反馈筛选**：过滤掉纯打卡/广告/纯表情评论，保留表达具体听觉感受（舒适、酥麻、刺耳、太响、太近、太快、讨厌某音色、喜欢左耳/右耳等）的评论。
3. **主题编码与聚类**：
   - 使用 LLM（复用 `.env` 的 `DEEPSEEK_API_KEY`）对筛选后的听感反馈做两轮开放式编码 + 归纳合并，输出 **8–12 个互斥、清晰的一级感知维度**（负向 5–7 个，正向 3–5 个），再抽样 **100 条**供项目负责人人工复核编码一致性（计算 Cohen's κ 或一致率）。
   - 同时统计**“同一视频/同一触发音下出现相反评价（有人觉得酥麻、有人觉得刺耳/受不了）”**的案例比例，直接支撑论文引言的“ASMR 极度个性化”论点。

---

## 3. 交付物规格

所有文件放在 `research/formative/`：

```
research/formative/
├── README.md                  # 复现步骤与 API Key 配置说明
├── collect_youtube.py         # YouTube Data API v3 采集与即时脱敏脚本
├── analyze_feedback.py        # 时间戳正则统计 + DeepSeek 辅助聚类编码脚本
├── coding_sample_100.csv      # 抽样 100 条（含机器标签 + 空列供人工复核）
├── report.md                  # 论文可用统计报告（含 Markdown 表格、占比、典型脱敏例句）
└── proposed_tags.yaml         # 可直接粘贴到 config.yaml -> feedback.tags 的最终词表
```

### `proposed_tags.yaml` 格式（与第二阶段前端规格严格对齐）
```yaml
feedback:
  tags:
    - id: harsh
      label_zh: 刺耳 / 太尖
      label_en: Harsh / Sharp
      polarity: negative
      prevalence_pct: 24.3
      description: 高频尖锐、刮耳或齿音过重
    # ... 其余 7–11 个标签
```

---

## 4. 验收标准

1. 样本量 ≥ 3,000 条脱敏公开评论，覆盖全部 5 类 ASMR 场景，且数据文件中**零用户名/用户 ID**；
2. `report.md` 给出清晰的量化统计：总评论数、听感反馈占比、时间戳反馈占比、正负向各维度分布表、正反冲突（个性化）案例；
3. 导出 `coding_sample_100.csv` 供项目负责人人工抽检；
4. 输出的 `proposed_tags.yaml` 格式合法，可直接替换 `config.yaml` 中的 `feedback.tags`。
