"""Recreate the English vote matrix from pinned public sample-level evaluation logs."""
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

DATASET = "3ae3ae3ae/mmlu-prox-lite-evals"
REVISION = "691773a72b353486961d40e99a6c5cbe31c89c43"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
ANSWERS = set("ABCDEFGHIJ")


def read(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def parse(path):
    body = read(f"{BASE}/{path}")
    rows = {}
    for line in body.splitlines():
        r = json.loads(line)
        doc = r["doc"]
        key = (doc["category"], doc["question_id"])
        [vote] = r["filtered_resps"]
        if key in rows or vote not in ANSWERS | {"[invalid]"}:
            raise ValueError((path, key, vote))
        assert r["target"] == doc["answer"] and r["target"] in ANSWERS
        assert float(vote == r["target"]) == r["exact_match"]
        rows[key] = (r["doc_hash"], r["target"], vote)
    return path, hashlib.sha256(body).hexdigest(), rows


def main():
    meta = json.loads(read(f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}"))
    paths = sorted(f["rfilename"] for f in meta["siblings"] if "/samples_mmlu_prox_lite_en_" in f["rfilename"])
    models = sorted({p.split("/")[0] for p in paths})
    if len(paths) != 140 or len(models) != 10:
        raise ValueError("Unexpected file list")
    hashes = {}
    aligned = {}
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        for path, digest, rows in pool.map(parse, paths):
            model = path.split("/")[0]
            hashes[path] = digest
            for key, (doc_hash, target, vote) in rows.items():
                row = aligned.setdefault(key, {"subject":key[0], "id":key[1], "doc_hash":doc_hash, "target":target, "votes":{}})
                assert row["doc_hash"] == doc_hash and row["target"] == target and model not in row["votes"]
                row["votes"][model] = vote
    data = []
    for key,row in sorted(aligned.items()):
        assert set(row["votes"]) == set(models)
        data.append({**row, "votes":[row["votes"][m] for m in models]})
    output = dict(dataset=DATASET,revision=REVISION,source_file_sha256=hashes,models=models,rows=data)
    out = Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name("votes.json"))
    encoded = json.dumps(output, ensure_ascii=True, separators=(",", ":")) + "\n"
    out.write_bytes(encoded.encode("utf-8"))
    print(len(data),len(models),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
