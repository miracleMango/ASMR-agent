"""Build the F1 report, review sample and proposed feedback vocabulary."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import random
from tempfile import TemporaryDirectory
from pathlib import Path

import yaml

from coding import DeepSeek, code_corpus, model_session
from study import F, HERE, canonical, csv_safe, read_sample, write_csv


SAMPLE = "coding_sample_100.csv"
FIELDS = ["sample_id", "category", "text", "has_timestamp", "machine_tag", "human_tag"]


def ratio(n, d):
    return f"{n}/{d}（{100 * n / d:.2f}%）" if d else "0/0（无可用分母）"


def conflicts(coded, field=False):
    groups = defaultdict(dict)
    for row in coded:
        if field and not row["target"]:
            continue
        key = (row["alias"], row["target"] if field else None)
        groups[key].setdefault(row["polarity"], row)
    return {k: v for k, v in groups.items() if len(v) == 2}, len(groups)


def review_sample(coded):
    rows = random.Random(F["sample_seed"]).sample(coded, F["review_sample_size"])
    return [{
        "sample_id": sha256(canonical([r["alias"], r["position"], r["text"]]).encode()).hexdigest()[:16],
        "category": r["category"], "text": csv_safe(r["text"]), "has_timestamp": int(r["timestamped"]),
        "machine_tag": r["tag"], "human_tag": "",
    } for r in rows]


def retain_review(path, sample):
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("目标目录已包含另一种研究样本。请先归档整套研究产出。")
        old = list(reader)
    if not any(r.get("human_tag") for r in old):
        return
    if [{k: str(row[k]) for k in FIELDS[:-1]} for row in sample] != [
        {k: r[k] for k in FIELDS[:-1]} for r in old
    ]:
        raise ValueError("已有人工编码对应另一份样本或机器标签，请先归档复核文件。")
    for new, prev in zip(sample, old, strict=True):
        new["human_tag"] = prev["human_tag"]


def agreement(sample, tags):
    reviewed = [(r["machine_tag"], r["human_tag"].strip()) for r in sample if r["human_tag"].strip()]
    if not reviewed:
        return f"人工已复核 0/{len(sample)} 条，一致率与 Cohen’s κ 待计算。"
    allowed = {t["id"] for t in tags} | {"exclude"}
    if any(h not in allowed for _, h in reviewed):
        raise ValueError("human_tag 应为词表 id 或 exclude。")
    n = len(reviewed)
    machine, human = (Counter(x) for x in zip(*reviewed))
    matches = sum(a == b for a, b in reviewed)
    expected = sum(machine[k] * human[k] for k in allowed)
    kappa = (matches*n - expected) / (n*n - expected) if expected != n*n else None
    k = "不可定义（两边恒取同一标签）" if kappa is None else f"{kappa:.3f}"
    return f"人工已复核 {n}/{len(sample)} 条。一致率 {ratio(matches, n)}，Cohen’s κ {k}。"


def survey_agreement(sample):
    allowed = set(F["interruption_cues"])
    matches = scored = unclear = 0
    for row in sample:
        human = row["human_cues"].strip()
        if not human:
            continue
        if human == "unclear":
            unclear += 1
            continue
        codes = {code.strip() for code in human.split("|")}
        if codes != {"no_match"} and not codes <= allowed:
            raise ValueError(f"{row['sample_id']} 的 human_cues 含未知编码或混用了 no_match。")
        scored += 1
        matches += codes == set(row["machine_cues"].split("|"))
    score = ratio(matches, scored) if scored else "尚无可判读的人工编码"
    return (f"已复核 {scored + unclear}/{len(sample)} 条，无法判读 {unclear} 条。"
            f"可判读条目的编码集合完全一致率为 {score}。")


def cell(text):
    return " ".join(text.split()).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "&#124;")


def report(rows, coded, tags, sample, source, model):
    totals = Counter(r["category"] for r in rows)
    videos = {(r["category"], r["alias"]) for r in rows}
    vcounts = Counter(c for c, _ in videos)
    observations = Counter(r["category"] for r in coded)
    overall_ts = Counter(r["category"] for r in rows if r["timestamped"])
    feedback_ts = Counter(r["category"] for r in coded if r["timestamped"])
    broad, _ = conflicts(coded)
    specific, targets = conflicts(coded, field=True)
    counts = Counter(r["tag"] for r in coded)
    polarity = Counter(t["polarity"] for t in tags)
    meets = all(lo <= val <= hi for val, (lo, hi) in (
        (len(tags), F["tag_count"]), (polarity["positive"], F["positive_count"]),
        (polarity["negative"], F["negative_count"]),
    ))
    lines = [
        "# ASMRAgent 形成性研究", "",
        f"样本来源为 {source}，覆盖 {len(videos)} 个视频，共 {len(rows)} 条热门顶层评论。"
        f"具体听感反馈占 {ratio(len(coded), len(rows))}。显式时间戳在全部评论中占 "
        f"{ratio(sum(overall_ts.values()), len(rows))}，在听感反馈中占 {ratio(sum(feedback_ts.values()), len(coded))}。",
        "", "## 样本与时间定位", "",
        "| 场景 | 视频数 | 评论数 | 听感 / 全部 | 含时间戳 / 全部 | 含时间戳听感 / 听感 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c, n in sorted(totals.items()):
        lines.append(f"| {c} | {vcounts[c]} | {n} | {ratio(observations[c], n)} | "
                     f"{ratio(overall_ts[c], n)} | {ratio(feedback_ts[c], observations[c])} |")
    lines.extend(["", "## 一级感知维度", "",
                  f"分母为 {len(coded)} 条听感评论，每条分配一个主标签。百分比四舍五入。"
                  f"归纳出正向 {polarity['positive']} 类、负向 {polarity['negative']} 类。"
                  + ("维度数符合 §2.2。" if meets else "维度数未满足 §2.2 的目标范围，需复核。"),
                  "", "| ID | 维度 | 极性 | 条数 | 占听感反馈 | 匿名例句（中文意译） |",
                  "|---|---|---|---:|---:|---|"])
    for tag in tags:
        id_ = tag["id"]
        example = next(r for r in coded if r["tag"] == id_)
        lines.append(f"| {id_} | {cell(tag['label_zh'])} | {tag['polarity']} | {counts[id_]} | "
                     f"{tag['prevalence_pct']:.2f}% | {cell(example['paraphrase_zh'])} |")
    lines.extend(["", "## 相反评价", "",
                  f"出现至少一条正向和一条负向主评价的视频占 {ratio(len(broad), len(videos))}。"
                  f"按同一视频内明确提及的同种声音分组，正负评价并存的小组占 {ratio(len(specific), targets)}。"
                  "分母包含仅被一条评论提及的小组。对象无法确定的评论只进入视频层统计。",
                  ""])
    for (_, target), pair in list(specific.items())[:F["report_conflict_examples"]]:
        lines.append(f"- {pair['positive']['category']} 场景，{target}（不同评论的匿名意译）。"
                     f"正向「{cell(pair['positive']['paraphrase_zh'])}」，负向「{cell(pair['negative']['paraphrase_zh'])}」。")
    if not specific:
        lines.append("样本中未观察到对同一视频同一明确声音的相反评价。")
    lines.extend(["", "## 编码与解释范围", "",
                  f"使用 {model} 对全部评论做初筛与开放编码，再独立重读入围原文、修正编码、按频数归并和回标。"
                  "复合评价取最明确的一项，同等明确取第一项。时间戳按评论计数，每条至多计一次。"
                  "仅有章节索引的评论可进入全体时间戳分子。",
                  "", agreement(sample, tags),
                  "", "这是高播放量视频热门评论的目的性样本。排序、英文检索词和愿意发言的人群均会影响比例。"
                  "计数单位为评论，未追踪作者；无法据此估计不同听众的人数或所有听众的偏好。"
                  "同种声音的配对也未验证两条评论指向完全相同的时间片段。"])
    return "\n".join(lines) + "\n"


def publish(rows, coded, tags, source, model, out=HERE):
    counts = Counter(r["tag"] for r in coded)
    tags = sorted(({**tag, "prevalence_pct": round(100 * counts[tag["id"]] / len(coded), 2)}
                   for tag in tags), key=lambda t: (-counts[t["id"]], t["id"]))
    sample = review_sample(coded)
    retain_review(out / SAMPLE, sample)
    md = report(rows, coded, tags, sample, source, model)
    with TemporaryDirectory(dir=out) as stage:
        stage = Path(stage)
        write_csv(stage / SAMPLE, sample, FIELDS)
        (stage / "proposed_tags.yaml").write_text(
            yaml.safe_dump({"feedback": {"tags": tags}}, allow_unicode=True, sort_keys=False), encoding="utf-8")
        (stage / "report.md").write_text(md, encoding="utf-8")
        for name in (SAMPLE, "proposed_tags.yaml", "report.md"):
            (stage / name).replace(out / name)
    return md


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agreement", action="store_true", help="离线核算当前编码表的人工复核一致率")
    args = parser.parse_args()
    if args.agreement:
        with (HERE / SAMPLE).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "human_cues" in (reader.fieldnames or []):
                print(survey_agreement(list(reader)))
            else:
                tags = yaml.safe_load((HERE / "proposed_tags.yaml").read_text(encoding="utf-8"))["feedback"]["tags"]
                print(agreement(list(reader), tags))
        return
    rows, settings = read_sample()
    source = (f"{settings['source']}（采集或导入，UTC {settings['started_utc']} "
              f"至 {settings.get('finished_utc', '结束时间未记录')}）")
    client, model = model_session()
    with client:
        coded, tags = code_corpus(DeepSeek(client, model), rows)
    print(publish(rows, coded, tags, source, model))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
