"""Recompute descriptive statistics from two licensed PeerJ supplementary files.

The source files are read in memory. Only group-level counts leave this process.
"""
import csv
from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO
import json
import random
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import httpx

from study import F, HERE


ARCHIVE = "https://pmc-oa-opendata.s3.amazonaws.com/"
BARRATT = ("PMC4380153.1/peerj-03-851-s002.csv",
           "2ca1900150832fe19c1b79ff5ac555eac7a22cc456d0f2a289fc31d42e9cf331")
FREDBORG = ("PMC6086079.1/peerj-06-5414-s001.xlsx",
            "a32108bc28fd072b34648edba61f844fc7246400972f8a63004ca4aab576898a")


def fetch(client, source):
    path, expected = source
    response = client.get(ARCHIVE + path)
    response.raise_for_status()
    if sha256(response.content).hexdigest() != expected:
        raise ValueError(f"Published file changed: check the codebook before reusing {path}")
    return response.content


def barratt_summary(content, *, audit=False):
    reader = csv.DictReader(StringIO(content.decode("latin-1"), newline=""))
    # The export also contains labels and empty spreadsheet rows.
    text_field = "D_Stops_tingles_elaboration"
    items = {
        "whisper": "D_Whispering", "crisp": "D_Crisp sounds (eg. tapping, crinkling plastic)",
        "personal_attention": "D_Personal_Attention(eg. Face touching)",
        "slow_movement": "D_Slow_movements", "repetition": "D_Watching_repetitive_tasks",
    }
    cues = {name: re.compile(pattern, re.I) for name, pattern in F["interruption_cues"].items()}
    selections = {name: Counter() for name in items}
    mentions = Counter({name: 0 for name in cues})
    answer_hits = []
    n_text = any_mention = respondents = reported_interruption = 0
    for row in reader:
        if row["D_Whispering"] not in {"0", "1"}:
            continue
        respondents += 1
        reported_interruption += row["D_Stops_tingles"].strip() == "1"
        for name, col in items.items():
            if row[col] in {"0", "1"}:
                selections[name][row[col]] += 1
        answer = row[text_field].strip()
        # The export uses literal "0" for an unanswered elaboration.
        if answer in {"", "0"}:
            continue
        n_text += 1
        hits = [name for name, regex in cues.items() if regex.search(answer)]
        if audit:
            answer_hits.append("|".join(hits) or "no_match")
        mentions.update(hits)
        any_mention += bool(hits)
    if audit:
        return random.Random(F["sample_seed"]).sample(answer_hits, F["review_sample_size"])
    return {"respondents": respondents, "checkboxes": selections,
            "reported_interruption": reported_interruption, "interruption_texts": n_text,
            "mentions": mentions, "texts_with_any_cue": any_mention}


def fredborg_summary(content):
    # Version-pinned numeric cells of Data sheet. Variables and 0..7 coding
    # are defined in the original workbook's Data Legend (rows 37..50).
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    cols = "AK AL AM AN AO AP AQ AR AS AT AU AV AW AX".split()
    counts = {col: Counter() for col in cols}
    participants = 0
    with ZipFile(BytesIO(content)) as book:
        with book.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != "{" + ns["s"] + "}row":
                    continue
                cells = {c.get("r"): c.findtext("s:v", default="", namespaces=ns)
                         for c in row.findall("s:c", ns) if c.get("t", "n") == "n"}
                ix = row.get("r")
                if cells.get("B" + ix) == "1":  # Checklist administered to ASMR group.
                    participants += 1
                    for col in cols:
                        raw = cells.get(col + ix)
                        if not raw:
                            counts[col]["missing"] += 1
                        elif raw == "7":
                            counts[col]["unknown"] += 1
                        elif raw in {"0", "1", "2", "3", "4", "5", "6"}:
                            counts[col][raw] += 1
                        else:
                            raise ValueError(f"Unexpected checklist code in column {col}")
                row.clear()
    distributions = {}
    for col, freq in counts.items():
        valid = sum(freq[str(i)] for i in range(7))
        distributions[col] = {
            "valid": valid, "none": freq["0"], "moderate_or_above": sum(freq[str(i)] for i in range(3, 7)),
            "unknown": freq["unknown"], "missing": freq["missing"],
        }
    return {"asmr_respondents": participants, "all_valid_ratings": sum(r["valid"] for r in distributions.values()),
            "items": distributions}


def main():
    with httpx.Client(timeout=F["request_timeout_s"]) as client:
        content = fetch(client, BARRATT)
        results = {"Barratt_Davis_2015": barratt_summary(content),
                   "Fredborg_et_al_2018": fredborg_summary(fetch(client, FREDBORG))}
    with (HERE / "coding_sample_100.csv").open(encoding="utf-8-sig", newline="") as stream:
        sheet = list(csv.DictReader(stream))
    codes = barratt_summary(content, audit=True)
    expected = [(f"S{i:03}", code) for i, code in enumerate(codes, 1)]
    if [(row["sample_id"], row["machine_cues"]) for row in sheet] != expected:
        raise ValueError("The review sheet does not match the pinned survey sample and cue rules")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
