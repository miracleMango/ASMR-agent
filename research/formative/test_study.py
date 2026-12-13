"""Offline protocol checks. All corpora and publication files are temporary."""
import csv
import json

import httpx
import pytest
import yaml

from analyze_feedback import FIELDS, SAMPLE, agreement, conflicts, publish, retain_review, survey_agreement
from coding import DeepSeek, code_corpus
from collect_youtube import CommentsUnavailable, YouTube, import_public_export
from study import F, TIMESTAMP, corpus, scrub, validate_sample, write_csv
from summarize_open_surveys import barratt_summary


def test_survey_denominators_and_overlapping_cues():
    data = (
        'D_Whispering,"D_Crisp sounds (eg. tapping, crinkling plastic)",'
        'D_Personal_Attention(eg. Face touching),D_Slow_movements,D_Watching_repetitive_tasks,'
        'D_Stops_tingles,D_Stops_tingles_elaboration\n'
        'label,,,,,,prompt\n'
        '1,0,0,1,0,1,Loud chewing and loud music\n'
        '0,0,1,0,0,0,0\n'
        '1,1,0,0,0,1,other\n'
    ).encode("ascii")
    counts = barratt_summary(data)
    assert counts["respondents"] == 3
    assert counts["reported_interruption"] == counts["interruption_texts"] == 2
    assert counts["checkboxes"]["whisper"] == {"1": 2, "0": 1}
    assert counts["texts_with_any_cue"] == counts["mentions"]["loud"] == counts["mentions"]["mouth_eating"] == 1


def test_survey_review_keeps_units_and_denominators(tmp_path):
    rows = [dict(sample_id=f"S{i}", machine_cues="loud|sudden", human_cues=h)
            for i, h in enumerate(["sudden|loud", "no_match", "unclear", ""], 1)]
    result = survey_agreement(rows)
    assert "3/4" in result and "无法判读 1" in result and "1/2（50.00%）" in result
    rows[1]["human_cues"] = "no_match|loud"
    with pytest.raises(ValueError):
        survey_agreement(rows)
    path = tmp_path / SAMPLE
    write_csv(path, rows, list(rows[0]))
    with pytest.raises(ValueError, match="另一种研究样本"):
        retain_review(path, [])


def test_pagination_privacy_and_public_visibility(monkeypatch):
    monkeypatch.setitem(F, "comments_per_video", 2)
    monkeypatch.setitem(F, "request_interval_s", 0)

    def handler(req):
        if req.url.path == "/search":
            return httpx.Response(200, json={"items": [
                dict(id={"videoId": i}, snippet={"title": "Whisper"}) for i in ("public", "unlisted", "age")
            ]})
        if req.url.path == "/videos":
            return httpx.Response(200, json={"items": [
                dict(id="public", status=dict(privacyStatus="public"), contentDetails={}),
                dict(id="unlisted", status=dict(privacyStatus="unlisted"), contentDetails={}),
                dict(id="age", status=dict(privacyStatus="public"), contentDetails={
                    "contentRating": {"ytRating": "ytAgeRestricted"}}),
            ]})
        assert req.url.path == "/commentThreads" and req.url.params["videoId"] == "public"
        assert "author" not in req.url.params["fields"] and req.url.params["order"] == "relevance"
        def item(id_, text):
            return {"snippet": {"topLevelComment": {"id": id_, "snippet": {
                "textDisplay": text, "likeCount": 2, "authorChannelId": "PRIVATE_METADATA"}}}}
        first = item("abc", "@handle at 1:23 mail a@example.test or https://example.test")
        if "pageToken" in req.url.params:
            return httpx.Response(200, json={"items": [first, item("def", "soothing")]})
        return httpx.Response(200, json={"items": [first], "nextPageToken": "next"})

    with httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler)) as client:
        api = YouTube(client)
        assert list(api.candidates("asmr", "whisper")) == ["public"]
        result = api.comments("public")
    assert len(result) == 2 and result[0]["timestamped"] and not result[1]["timestamped"]
    assert set(result[0]) == {"text", "timestamped", "likes"}
    for private in ["handle", "example.test", "PRIVATE_METADATA", "abc"]:
        assert private not in str(result)


@pytest.mark.parametrize(("status", "reason", "exception"), [
    (403, "commentsDisabled", CommentsUnavailable),
    (403, "quotaExceeded", ValueError),
    (429, "rateLimitExceeded", ValueError),
    (401, "unauthorized", ValueError),
])
def test_youtube_stops_on_access_errors(status, reason, exception):
    def handler(req):
        return httpx.Response(status, json={"error": {"errors": [{"reason": reason}]}})
    with httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(exception):
            YouTube(client).comments("video")


def test_timestamp_rule_and_review():
    assert TIMESTAMP.search("00:05") and TIMESTAMP.search("1:02:03")
    assert not TIMESTAMP.search("123:456")
    assert "13800138000" not in scrub("电话 13800138000")


@pytest.fixture
def pool():
    return [
        dict(category=category, alias=f"{category}-{v}", position=i, text=f"test {i}", likes=0,
             timestamped=i % 4 == 0)
        for category in F["scenes"] for v in range(6) for i in range(100)
    ]


def test_export_is_idempotent_and_rejects_missing_strata(pool, tmp_path):
    path = tmp_path / "public.csv"
    fields = ["video_group", "category", "text", "likes", "ignored"]
    export = [dict(video_group=r["alias"], category=r["category"], text=r["text"], likes=0,
                   ignored="PRIVATE_METADATA") for r in pool]
    write_csv(path, export, fields)
    with corpus("local_public_export", tmp_path / "data") as db:
        for _ in range(2):
            with db:
                import_public_export(path, db)
        assert db.execute("SELECT COUNT(*) FROM comments").fetchone() == (3000,)
        assert db.execute("SELECT COUNT(*) FROM videos").fetchone() == (30,)
        assert "PRIVATE_METADATA" not in "\n".join(db.iterdump())
        assert db.execute("SELECT alias FROM videos").fetchone()[0] != export[0]["video_group"]
        assert validate_sample(pool) is pool
        with pytest.raises(ValueError):
            validate_sample(pool[1:])


def test_open_coding_caches_validated_responses(tmp_path, monkeypatch):
    monkeypatch.setitem(F, "review_sample_size", 2)
    monkeypatch.setitem(F, "coding_batch_size", 5)
    rows = [{"text": t} for t in ["too sharp", "tingles", "first post"]]
    calls = []
    tags = [dict(id=k, label_zh=k, label_en=k, description=k, polarity=p) for k, p in
            [("sharp", "negative"), ("tingle", "positive")]]

    def handler(req):
        payload = json.loads(req.content)
        args = json.loads(payload["messages"][1]["content"])
        calls.append(args)
        if "targets" in args:
            results = [dict(i=i, code=t["id"], polarity=t["polarity"], target=None,
                            paraphrase_zh=t["id"]) for i, t in enumerate(tags)]
            if len(args["comments"]) == 3:
                results.append(dict(i=2, code=None, polarity=None, target=None, paraphrase_zh=""))
        elif "open_codes" in args:
            results = tags
        else:
            results = [dict(i=i, tag=t["id"]) for i, t in enumerate(tags)]
        body = json.dumps({"rows": results})
        return httpx.Response(200, json={"choices": [{"message": {"content": body}, "finish_reason": "stop"}]})

    with httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler)) as client:
        coder = DeepSeek(client, "fixture", tmp_path)
        for _ in range(2):
            results, vocab = code_corpus(coder, rows)
            assert vocab == tags and [r["tag"] for r in results] == ["sharp", "tingle"]
        assert len(calls) == 4


def test_distinct_denominators_primary_tags_and_manual_agreement(pool, tmp_path):
    tags = [dict(id=k, label_zh=k, label_en=k, description=k, polarity=p)
            for k, p in [("a", "positive"), ("b", "negative")]]
    coded = [{**row, "tag": tag["id"], "polarity": tag["polarity"], "target": "brushing",
              "paraphrase_zh": "离线测试"} for row in pool if row["position"] < 10
             for tag in [tags[row["position"] % 2]]]
    md = publish(pool, coded, tags, "fixture", "fixture", tmp_path)
    for stat in ["300/3000（10.00%）", "750/3000（25.00%）", "90/300（30.00%）", "30/30（100.00%）"]:
        assert stat in md
    with (tmp_path / SAMPLE).open(encoding="utf-8-sig", newline="") as stream:
        sample = list(csv.DictReader(stream))
    assert len(sample) == len({r["sample_id"] for r in sample}) == 100
    vocab = yaml.safe_load((tmp_path / "proposed_tags.yaml").read_text(encoding="utf-8"))["feedback"]["tags"]
    assert [t["prevalence_pct"] for t in vocab] == [50, 50]
    for row in sample:
        row["human_tag"] = row["machine_tag"]
    write_csv(tmp_path / SAMPLE, sample, FIELDS)
    assert "κ 1.000" in publish(pool, coded, tags, "fixture", "fixture", tmp_path)
    for row in coded:
        row["target"] = "brushing" if row["polarity"] == "positive" else "tapping"
    assert conflicts(coded, field=True) == ({}, 60)
    assert len(conflicts(coded)[0]) == 30
    sample[0]["human_tag"] = "invalid"
    with pytest.raises(ValueError):
        agreement(sample, tags)
