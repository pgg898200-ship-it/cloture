"""Compare the two English model panels after an exact item-content join."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "archive"))
from analyze import summarize

HF_DATASET = "3ae3ae3ae/mmlu-prox-lite-evals"
HF_REV = "691773a72b353486961d40e99a6c5cbe31c89c43"
GIT_REV = "f418b116db00b065c2aea046518d8fcf74d39872"
ANCHOR = "claude-haiku-5-5"


def item_hash(doc):
    # MMLU-ProX-Lite represents ordered options with ten slots and trailing nulls.
    options = [doc[f"option_{i}"] for i in range(10)]
    while options and options[-1] is None:
        options.pop()
    if not options or any(not isinstance(option, str) for option in options):
        raise ValueError("Invalid option schema")
    identity = [doc["question"], options]
    encoded = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fetch_identities():
    manifest = json.loads((ROOT/"multilingual"/"manifest.json").read_text())
    assert manifest["revision"] == HF_REV
    files = {p:d for p,d in manifest["source_file_sha256"].items()
             if p.startswith(ANCHOR+"/samples_mmlu_prox_lite_en_")}
    assert len(files) == 14
    def read(file):
        url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REV}/{file}"
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != files[file]:
            raise ValueError(f"Source digest mismatch for {file}")
        identities = []
        for line in raw.splitlines():
            r = json.loads(line)
            doc = r["doc"]
            identities.append([doc["question_id_src"], r["doc_hash"], item_hash(doc)])
        return identities
    with ThreadPoolExecutor(10) as pool:
        rows = sorted(row for group in pool.map(read, files) for row in group)
    assert len(rows) == len({row[0] for row in rows}) == 588
    payload = (json.dumps(rows, separators=(",", ":"))+"\n").encode()
    (HERE / "english_item_hashes.json.gz").write_bytes(gzip.compress(payload, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Recreate English content hashes from the pinned 14 source files.")
    args = parser.parse_args()
    if args.fetch:
        fetch_identities()
    with gzip.open(HERE/"english_item_hashes.json.gz") as f:
        identities = {n:(doc_hash, item) for n,doc_hash,item in json.load(f)}
    with gzip.open(ROOT/"multilingual"/"votes.json.gz") as f:
        lite = json.load(f)
    with gzip.open(ROOT/"archive"/"votes.json.gz") as f:
        archive = json.load(f)
    assert (lite["revision"], archive["revision"]) == (HF_REV, GIT_REV)
    assert archive["columns"] == ["id","item_sha256","subject","key","votes"]
    old = {row[0]:row for row in archive["rows"]}
    new = {r["source_id"]:r for r in lite["rows"] if r["language"]=="en"}
    assert set(new) == set(identities) and len(new)==588 and len(old)==12032
    excluded = {k:[] for k in ["ID absent in archive","Different question or ordered options","Different key","Different subject"]}
    retained = []
    populations = {"lite_english":[],"archive":[]}
    for n,r in sorted(new.items()):
        dh,item = identities[n]
        assert dh == r["doc_hash"]
        if n not in old:
            excluded["ID absent in archive"].append(n)
            continue
        _,archive_hash,subject,key,votes = old[n]
        mismatches = [name for name,mismatch in
                      (("Different question or ordered options", item!=archive_hash),
                       ("Different key", r["target"]!=key),
                       ("Different subject",r["subject"]!=subject))
                      if mismatch]
        if mismatches:
            for name in mismatches:
                excluded[name].append(n)
            continue
        assert len(votes)==len(r["votes"])==10
        populations["lite_english"].append((subject,key,["?" if x=="[invalid]" else x for x in r["votes"]]))
        populations["archive"].append((subject,key,votes))
        retained.append(n)
    result = dict(multilingual_revision=HF_REV, archive_revision=GIT_REV, english_items=len(new),
                  archive_items=len(old), exact_matches=len(retained), excluded_unique=len(new)-len(retained),
                  exclusions=excluded, groups={})
    common_complete = [i for i,(a,b) in enumerate(zip(populations["lite_english"],populations["archive"]))
                       if "?" not in a[2] and "?" not in b[2]]
    result["both_panels_complete"] = {"items":len(common_complete), "groups":{}}
    for name,rows in populations.items():
        filtered = [rows[i] for i in common_complete]
        result["both_panels_complete"]["groups"][name] = summarize(filtered)["all"]["layouts"]
        summary = summarize(rows)["all"]
        result["groups"][name] = dict(unresolved_votes=sum(v=="?" for _,_,b in rows for v in b),
                                      incomplete_rows=sum("?" in b for _,_,b in rows),layouts=summary["layouts"])
    (HERE/"results.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Matched",len(retained),"of",len(new),"by source ID, exact content, answer and subject")
    for name,r in result["groups"].items():
        print(name, [(v["shape"],round(100*v["coverage"],3)) for v in r["layouts"]])


if __name__ == "__main__":
    main()
