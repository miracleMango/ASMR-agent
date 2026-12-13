# 复现 ASMRAgent 形成性研究

本次 F1 使用两份公开 PeerJ 问卷附件。数据来源、许可、分母及未采纳的评论库见[研究报告](report.md)。在项目根目录用 PowerShell 和已有 Python 3.11 虚拟环境运行。

~~~powershell
.\.venv\Scripts\python.exe research/formative/summarize_open_surveys.py
.\.venv\Scripts\python.exe research/formative/analyze_feedback.py --agreement
.\.venv\Scripts\python.exe -m pytest -q research/formative/test_study.py
~~~

第一条命令通过 HTTPS 在内存中读取两份公开附件，校验 SHA-256 并输出 JSON 汇总，最后核对 100 个抽样编号及机器线索。它无需 API Key。开放题排除空值及代表未作答的 0；六组英语词形来自根目录 config.yaml 的 formative.interruption_cues。14 个触发项从原工作簿 Data 表 AK–AX 列读取，定义及量表见同文件 Data Legend。分母及缺失值按各题单独统计。[Barratt & Davis 附件](https://doi.org/10.7717/peerj.851/supp-2) · [Fredborg 等附件](https://pmc-oa-opendata.s3.amazonaws.com/PMC6086079.1/peerj-06-5414-s001.xlsx)

## 复核 100 条开放回答

从 Barratt & Davis 中断体验题的 260 条有效回答，按原行序、种子 20261212 无放回抽取 100 条。S001–S100 是抽取后按顺序新编的样本号。CSV 仅收录听感相关的中文摘译，较难安全辨识的细节已省略。机器列按完整英文原回答匹配，中文摘译适合复核线索能否表达听者意思，只能部分保留原语境。

1. 打开 [coding_sample_100.csv](coding_sample_100.csv)，隐藏 machine_cues，在 human_cues 中独立标记。响或大声填 loud，突发或意外填 sudden，口腔或进食填 mouth_eating，尖锐或高音填 sharp_pitch，过快或急促填 fast，背景填 background。多项用竖线分隔；可判读且无上述线索填 no_match；摘译不足以判断填 unclear。尚未审核的行保持空白。notes 可写匿名判断理由。
2. 保留行序、样本号和机器列，保存为 UTF-8 CSV。运行上方 --agreement 命令，查看已审条数、无法判读条数和其余已审行的标签集合完全一致率。无人工作答时没有一致率。这个结果只检验六个线索的可判读性，九个产品标签另由问卷试测。
3. 审核 [proposed_tags.yaml](proposed_tags.yaml) 中的定义及报告中的证据。批准后只替换现有 feedback 下的 tags 列表。保留列表内供界面使用的 label 及表示无评论分母的 prevalence_pct: null。
4. 按 [10 人问卷](questionnaire_10p.md) 准备五段获准使用的片段。按顺序发放两页，将自由描述和提示后的定位分开记录。

## 原规格的评论工具

仓库另保留 collect_youtube.py、analyze_feedback.py、study.py、coding.py，供有适当来源、使用许可和采样依据的独立评论研究使用。当前批准的问卷路线只需上面的三条命令。评论工具的 data/ 原始记录与批次缓存受根目录 .gitignore 保护。

- collect_youtube.py 支持公开顶层评论或通过 --public-anonymized-csv 导入脱敏公开表。导入字段为 category、video_group、text、likes；五类场景、配额和时间戳规则见 config.yaml 的 formative 节。网络采集的作者字段不在请求白名单内，正文在入库前经过本地去标识和人工检查。
- analyze_feedback.py 的评论流程会向配置的 DeepSeek 服务发送脱敏文本做两轮编码。评论模式产物应使用独立目录或先归档当前整套研究产物。当前留存的问卷样本会阻止评论发布流程将其覆盖。
- 仅当另行使用具有相应授权的评论来源时才需要配置密钥。在 Google Cloud 项目中启用 YouTube Data API v3，在“API 和服务 → 凭据”创建并限制 API 密钥。YOUTUBE_API_KEY 与可选的 DEEPSEEK_API_KEY 只写在项目根目录 .env 中。来源的用途与向外部编码服务传输文本的授权应分别核实。[YouTube API 入门](https://developers.google.com/youtube/v3/getting-started) · [衍生指标政策](https://developers.google.com/youtube/terms/derived-metrics-policy) · [研究者计划条款](https://www.research.youtube/policies/terms/)
