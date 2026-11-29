"""Audit matched SAIR repeats using verdicts parsed without reading the gold label."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import urllib.request

REV = "aa3ec4ba1740e8d6ef92bd4c155d5aae43feea6c"
URL = f"https://huggingface.co/datasets/SAIRfoundation/equational-theories-benchmark/resolve/{REV}/data/cells.jsonl"
SHA = "2b57cabafc72c7986faaa074f4e4a243adf5d24a7555cff08898cf4cf001ef12"
VERDICT = re.compile(r"^(?:Answered |Matched VERDICT: |Matched answer: |VERDICT found: |Fallback matched: |Matched \\boxed\{)(TRUE|FALSE)\b",re.I)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=Path, help="Optional path to the original pinned cells.jsonl")
    args = p.parse_args()
    body = args.cells.read_bytes() if args.cells else urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.sha256(body).hexdigest() != SHA:
        raise ValueError("Input digest mismatch")
    groups = collections.defaultdict(collections.Counter)
    seen = set()
    for line in body.splitlines():
        r = json.loads(line)
        group = r["benchmark_id"]
        key = group,r["problem_id"],r["model_id"]
        reps = r["repeats"]
        if key in seen or sorted(a["repeat_id"] for a in reps) != [0,1,2]:
            raise ValueError(key)
        seen.add(key)
        c = groups[group]
        c["triples"] += 1
        ordered = []
        for rep in reps:
            t = rep["elapsed_seconds"]
            verdict = VERDICT.match(rep["judge_reason"] or "")
            valid_time = t is not None and math.isfinite(t) and t > 0
            answer = None if not verdict else verdict[1].upper() == "TRUE"
            c["missing_time_runs"] += int(not valid_time)
            c["unparsed_runs"] += int(answer is None)
            if answer is not None and (answer == r["answer"]) != rep["correct"]:
                c["score_field_conflicts"] += 1
            ordered.append((t if valid_time else None,answer))
        if any(t is None for t,a in ordered):
            c["excluded_missing_time"] += 1
            continue
        if len({t for t,a in ordered}) != 3:
            c["excluded_time_tie"] += 1
            continue
        ordered.sort()
        c["timed"] += 1
        for label, answer in [("fast", ordered[0][1]), ("slow", ordered[-1][1])]:
            category = "unparsed" if answer is None else "true" if answer else "false"
            c[f"{label}_{category}_all_timed"] += 1
        if any(a is None for t,a in ordered):
            c["excluded_unparsed"] += 1
            continue
        fast = ordered[0][1]
        slow = ordered[-1][1]
        target = r["answer"]
        c["complete"] += 1
        c["fast_correct"] += int(fast == target)
        c["slow_correct"] += int(slow == target)
        c["fast_true"] += int(fast)
        c["slow_true"] += int(slow)
        c["both_correct"] += int(fast == slow == target)
        c["both_wrong"] += int(fast == slow != target)
        c["fast_only_correct"] += int(fast == target != slow)
        c["slow_only_correct"] += int(slow == target != fast)
        c["fast_only_true"] += int(fast and not slow)
        c["slow_only_true"] += int(slow and not fast)
    total = collections.Counter()
    for counts in groups.values():
        total.update(counts)
    print(json.dumps(dict(dataset="SAIRfoundation/equational-theories-benchmark",revision=REV,
                          cells_sha256=SHA, totals=dict(sorted(total.items())), by_setting=dict(sorted(groups.items()))),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
