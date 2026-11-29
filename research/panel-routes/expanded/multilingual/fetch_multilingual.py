"""Build an aligned vote matrix using only the Python standard library."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import re
import ssl
import sys
import tempfile
import time
import urllib.request

DATASET = "3ae3ae3ae/mmlu-prox-lite-evals"
REV = "691773a72b353486961d40e99a6c5cbe31c89c43"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/"
LANGUAGES = "ar de en id ja ko pt ru sw zh".split()
TLS = ssl.create_default_context()
ANSWERS = set("ABCDEFGHIJ")
ENGLISH_FIXTURE_SHA256 = "5484ead84d512074f03c0ecbf69308387e34fc30a353f0cdac20aedef4a57b1a"
SAMPLE_NAME = re.compile(r"([^/]+)/samples_mmlu_prox_lite_([a-z]{2})_([a-z_]+)_\d{4}-.+\.jsonl")


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def require(cond, message):
    if not cond:
        raise ValueError(message)


def fetch(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60, context=TLS) as response:
                return response.read()
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def parse_log(name, cache):
    model, lang, subject = SAMPLE_NAME.fullmatch(name).groups()
    subject = subject.replace("_", " ")
    compact_cache = cache / (hashlib.sha256((REV + name).encode()).hexdigest() + ".json")
    if compact_cache.exists():
        return json.loads(compact_cache.read_bytes())
    raw = fetch(BASE + name)
    rows = []
    for line in raw.splitlines():
        record = json.loads(line)
        doc = record["doc"]
        [vote] = record["filtered_resps"]
        [[response]] = record["resps"]
        target = record["target"]
        require(subject == doc["category"] and vote in ANSWERS | {"[invalid]"}, name)
        require(target in ANSWERS and target == doc["answer"], name)
        require(record["exact_match"] == int(vote == target), name)
        rows.append([doc["question_id"], doc["question_id_src"], record["doc_hash"], target, vote, not response.strip()])
    result = [name, hashlib.sha256(raw).hexdigest(), model, lang, subject, rows]
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as output:
        output.write(compact(result))
    Path(output.name).replace(compact_cache)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache", type=Path, help="Optional scratch directory for compact per-log records.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        cache = args.cache or Path(scratch)
        cache.mkdir(exist_ok=True, parents=True)
        meta = json.loads(fetch(f"https://huggingface.co/api/datasets/{DATASET}/revision/{REV}"))
        require(meta["sha"] == REV, "Unexpected source revision")
        paths = sorted(p["rfilename"] for p in meta["siblings"] if SAMPLE_NAME.fullmatch(p["rfilename"]))
        require(len(paths) == 1400, "Unexpected language/model/subject file count")
        aligned, hashes, invalid, empty = {}, {}, {}, {}
        by_source = {}
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(parse_log, p, cache) for p in paths]
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                name, sha, model, lang, subject, records = future.result()
                hashes[name] = sha
                for item, source, dh, target, vote, blank in records:
                    key = (lang, subject, item)
                    row = aligned.setdefault(key, [source, dh, target, {}])
                    require(row[:3] == [source, dh, target] and model not in row[3], f"Duplicate/misaligned {key}")
                    require(by_source.setdefault(source, [subject, item, target]) == [subject,item,target], f"Inconsistent translation {source}")
                    row[3][model] = vote
                    if vote == "[invalid]":
                        invalid.setdefault(lang, {}).setdefault(model, []).append(source)
                    if blank:
                        empty.setdefault(lang, {}).setdefault(model, []).append(source)
                if n % 100 == 0:
                    print(f"Parsed {n}/{len(paths)} input logs", file=sys.stderr, flush=True)
    models = sorted({p.split("/")[0] for p in paths})
    require(len(models) == 10 and sorted({lang for lang,_,_ in aligned}) == LANGUAGES, "Wrong panel roster")
    require(len(by_source) == 588 and len(aligned) == 5880, "Wrong panel coverage")
    rows, english = [], []
    for (lang, subject, item), (source, dh, target, model_votes) in sorted(aligned.items()):
        require(sorted(model_votes) == models, "Missing model")
        row = dict(subject=subject,id=item,doc_hash=dh,target=target,votes=[model_votes[m] for m in models])
        if lang == "en":
            english.append(row)
        rows.append(dict(language=lang, source_id=source, **row))
    require(all(len({r["source_id"] for r in rows if r["language"]==lang}) == 588 for lang in LANGUAGES), "Missing translation")
    english_hashes = {p:hashes[p] for p in paths if SAMPLE_NAME.fullmatch(p)[2]=="en"}
    english_obj = dict(dataset=DATASET, revision=REV, source_file_sha256=english_hashes, models=models, rows=english)
    require(hashlib.sha256(compact(english_obj) + b"\n").hexdigest() == ENGLISH_FIXTURE_SHA256, "English fixture digest mismatch")
    obj = dict(dataset=DATASET, revision=REV, models=models, rows=rows)
    payload = compact(obj) + b"\n"
    (output / "votes.json.gz").write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    manifest = dict(dataset=DATASET, revision=REV, models=models,languages=LANGUAGES,
                    distinct_source_questions=len(by_source),panels=len(rows),votes=len(rows)*len(models),
                    votes_json_sha256=hashlib.sha256(payload).hexdigest(), english_fixture_sha256=ENGLISH_FIXTURE_SHA256,
                    invalid_counts={l:{m:len(invalid.get(l, {}).get(m, [])) for m in models} for l in LANGUAGES},
                    empty_response_counts={l:{m:len(empty.get(l, {}).get(m, [])) for m in models} for l in LANGUAGES},
                    source_file_sha256={p:hashes[p] for p in paths})
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print(f"Verified {len(rows)} panels and English fixture. JSON SHA256 {manifest['votes_json_sha256']}")


if __name__ == "__main__":
    main()
