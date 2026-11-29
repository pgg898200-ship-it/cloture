"""Offline evidence checks for route robustness. Run python verify.py (Python 3.10+)."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS = frozenset("ABCDEFGHIJ")
GATEWAY = {
    "claude-haiku-5-5", "claude-sonnet-5-5", "gemini-3.8-flash",
    "gpt-6-luna", "gpt-6.1-sol",
}
DIGEST = {
    "archive/votes.json.gz": "a45891e384c040dd690be8bb55f89e2d9e96eeae652a2b0c011ddd4d14fad49e",
    "multilingual/votes.json.gz": "eea9578bfbd6c07eb661de8c217f4fdda83fa868ebbacad2fde713a9942e018d",
    "matched/english_item_hashes.json.gz": "a9882a30147d46c19f242f755b166bb745a25d5e01903702ba2747a8c65b143c",
}


def expect(actual, expected, what):
    if actual != expected:
        raise ValueError(f"{what}: observed {actual!r}, expected {expected!r}")


def read(path):
    if path in DIGEST:
        blob = gzip.decompress((HERE/path).read_bytes())
        expect(hashlib.sha256(blob).hexdigest(), DIGEST[path], path)
        return json.loads(blob)
    return json.loads((HERE/path).read_text())


def table(path):
    with (HERE/path).open() as f:
        return list(csv.DictReader(f))


def tally(votes, key, layout):
    """Return certification and key-disagreement by explicit one-route removal."""
    counts = Counter(v for v in votes if v in LABELS)
    if not counts:
        return 0, 0
    leader = counts.most_common(1)[0][0]
    for failed in set(layout):
        survived = Counter(v for v,d in zip(votes,layout) if d!=failed and v in LABELS)
        unknown = 10 - sum(survived.values())
        rival = max((n for v,n in survived.items() if v!=leader),default=0)
        if survived[leader] <= rival+unknown:
            return 0, 0
    return 1, int(leader!=key)


def totals(rows, layout):
    cert = wrong = 0
    for votes,key in rows:
        good,error = tally(votes,key,layout)
        cert += good
        wrong += error
    return cert,wrong


def check_fixtures(lite, old):
    manifest = read("multilingual/manifest.json")
    rows = lite["rows"]
    expect((manifest["revision"],manifest["votes_json_sha256"]),
           (lite["revision"],DIGEST["multilingual/votes.json.gz"]), "multilingual manifest")
    expect((len(rows),len(old["rows"])),(5880,12032),"panels")
    expect(len({(r["language"],r["source_id"]) for r in rows}),5880,"translation keys")
    counts = Counter((r["language"],m) for r in rows for m,v in zip(lite["models"],r["votes"])
                     if v=="[invalid]")
    expected = Counter({(l,m):n for l,item in manifest["invalid_counts"].items() for m,n in item.items()})
    expect(counts,expected,"invalid counts by language/model")
    expect((sum(counts.values()),sum("[invalid]" in r["votes"] for r in rows)),
           (524,356),"unresolved model-site totals")
    expect(sum(sum(entry.values()) for entry in manifest["empty_response_counts"].values()),298,
           "empty-response upstream manifest")
    language_groups = defaultdict(list)
    for r in rows:
        expect(len(r["votes"]),10,"lite vector width")
        language_groups[r["language"]].append((r["votes"],r["target"]))
    pooled = [(r["votes"],r["target"]) for r in rows]
    atlas = read("article/atlas_counts.json")
    for l,group in language_groups.items():
        unanimous = [v[0] == k for v,k in group if len(set(v))==1 and v[0] in LABELS]
        expect([len(unanimous),unanimous.count(False)],atlas[l]["0010111022"],f"unanimity {l}")
    expect(totals(pooled,"0000111122"),(4137,172),"pooled 4+4+2")
    archived = [(row[4],row[3]) for row in old["rows"]]
    receipt = read("archive/results.json")
    counters=Counter()
    for i,model in enumerate(old["models"]):
        reasons = old["join_issues"][model]
        expect(sum(votes[i]=="?" for votes,_ in archived),sum(reasons.values()),model)
        counters.update(reasons)
    expect(counters,Counter(absent=32,different_item_or_key=225,unresolved_prediction=2546),"archive statuses")
    expect(sum("?" in v for v,_ in archived),2444,"incomplete archive rows")
    unanimous = [v[0]==k for v,k in archived if len(set(v))==1 and v[0] in LABELS]
    expect((len(unanimous),unanimous.count(False)),(2866,159),"archive unanimous")
    expect(totals(archived,"0000111122"),(2866,159),"archive 4+4+2 margins")
    summary = next(r for r in receipt["groups"]["all"]["layouts"] if r["shape"]=="4+4+2")
    expect((summary["distinct_partitions"],summary["certified_item_assignments"],
            summary["key_disagreements_item_assignments"]), (1575,2866*1575,159*1575),
           "archive equal-shape accounting")


def check_join(lite, archive):
    identities = {i:(doc,item) for i,doc,item in read("matched/english_item_hashes.json.gz")}
    old = {i:(item,subject,k,v) for i,item,subject,k,v in archive["rows"]}
    english = {r["source_id"]:r for r in lite["rows"] if r["language"]=="en"}
    expect(set(english),set(identities),"English identity coverage")
    receipt = read("matched/results.json")
    matched = {"lite_english":[], "archive":[]}
    for i,r in english.items():
        expect(r["doc_hash"],identities[i][0],f"identity {i}")
        if i in old and old[i][:3]==(identities[i][1],r["subject"],r["target"]):
            matched["lite_english"].append((r["votes"],r["target"]))
            matched["archive"].append((old[i][3],old[i][2]))
    expect((len(matched["archive"]),receipt["exact_matches"]), (509,509),"exact item matches")
    for cohort,entries in matched.items():
        c,w=totals(entries,"0000111122")
        summary=next(r for r in receipt["groups"][cohort]["layouts"] if r["shape"]=="4+4+2")
        expect((c*1575,w*1575),(summary["certified_item_assignments"],summary["key_disagreements_item_assignments"]),
               f"matched {cohort}")
    both_complete=sum(set(x)<=LABELS and set(y)<=LABELS
                      for (x,_),(y,_) in zip(matched["archive"],matched["lite_english"]))
    expect(both_complete,receipt["both_panels_complete"]["items"],"both-complete matching")


def adaptive_patterns(rows, original):
    """For the per-item layout oracle, slots within each original route are exchangeable.

    Relabel candidates and permute ballots within each original route. Doing so
    preserves existence of some admissible new layout under each migration cap.
    This compression applies only to the retrospective per-item ceiling.
    """
    patterns=Counter()
    groups=[[i for i,d in enumerate(original) if d==route] for route in "01"]
    for row in rows:
        counts=[Counter(row["votes"][i] for i in g) for g in groups]
        shape=tuple(sorted((counts[0][c],counts[1][c]) for c in LABELS if counts[0][c]+counts[1][c]))
        patterns[shape]+=1
    allowed=[0]*1024
    for j,shape in enumerate(patterns):
        answer=[0]*len(shape)
        for k,slots in enumerate(groups):
            i=0
            for label,counts in enumerate(shape):
                for _ in range(counts[k]):
                    answer[label]|=1<<slots[i]
                    i+=1
        resolved=sum(answer)
        order=sorted(answer,key=int.bit_count,reverse=True)
        if not order or (len(order)>1 and order[0].bit_count()==order[1].bit_count()):
            continue
        for bad in range(1024):
            kept=~bad
            lead=(order[0]&kept).bit_count()
            unknown=10-(resolved&kept).bit_count()
            if lead<=unknown:
                continue
            if all(lead > unknown + (m&kept).bit_count() for m in order[1:]):
                allowed[bad] |= 1<<j
    return allowed,list(patterns.values())


def check_frontier(lite):
    meta=read("frontier/results/meta.json")
    rows=lite["rows"]
    orig="".join("0" if m in GATEWAY else "1" for m in lite["models"])
    expect(orig,meta["original_vector"],"original routes")
    first=sum(1<<i for i,v in enumerate(orig) if v=="0")
    frontier=table("frontier/results/frontier.csv")
    best_by_budget=Counter()
    seen=0
    allowed,frequencies=adaptive_patterns(rows,orig)
    adapt_by_budget=defaultdict(int)
    # For each unlabeled partition, seat the two distinct old routes where they
    # retain the most original slots. All surviving groups go to the two new routes.
    with gzip.open(HERE/"frontier/results/partitions.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            masks=[int(row[f"mask{i}"]) for i in range(1,5)]
            keep0=[(m&first).bit_count() for m in masks]
            keep1=[(m&~first).bit_count() for m in masks]
            cost=10-max(a+b for i,a in enumerate(keep0) for j,b in enumerate(keep1) if i!=j)
            new=max(0,sum(bool(m) for m in masks)-2)
            best_by_budget[new,cost]=max(best_by_budget[new,cost],int(row["pooled_all"]))
            mask=allowed[0]
            for m in masks:
                mask &= allowed[m]
            adapt_by_budget[new,cost] |= mask
            seen+=1
    expect(seen,43947,"partitions")
    for r in frontier:
        cap,new=int(r["max_moves"]),int(r["max_new"])
        certifiable=0
        for (k,c), mask in adapt_by_budget.items():
            if k<=new and c<=cap:
                certifiable |= mask
        adaptive=sum(n for j,n in enumerate(frequencies) if (certifiable >> j) & 1)
        expect(adaptive,int(r["clairvoyant_pooled"]),f"retrospective coverage at {cap}/{new}")
        expect(int(r["oracle_pooled"]),max(v for (k,c),v in best_by_budget.items() if k<=new and c<=cap),
               f"frontier cost {cap}/{new}")
    all_four={int(r["max_moves"]):r for r in frontier if r["max_new"]=="2"}
    expect([int(all_four[k]["oracle_pooled"]) for k in range(7)],
           [0,0,4137,4454,4904,4973,4991],"pooled migration headline")
    expect((int(all_four[4]["labeled_layouts"]),int(all_four[4]["clairvoyant_pooled"])),
           (20686,5162),"four-move receipt")
    pooled=[(r["votes"],r["target"]) for r in rows]
    for k in (3,4,5,6):
        v=all_four[k]["oracle_pooled_vector"]
        expect(totals(pooled,v)[0],int(all_four[k]["oracle_pooled"]),f"oracle witness at {k} moves")
        expect(sum(a!=b for a,b in zip(v,orig))<=k,True,"oracle migration cost")

    groups=defaultdict(set)
    for r in rows:
        groups[r["subject"]].add(str(r["source_id"]))
    train=set()
    for subject,ids in groups.items():
        def key(ident):
            return hashlib.sha256(json.dumps(["panel-routing-subject-split-v1",subject,ident]).encode()).hexdigest()
        train.update((subject,i) for i in sorted(ids,key=key)[:len(ids)//2])
    expect(len(train),292,"training IDs")
    learned,blind=meta["learned"],meta["balanced"]
    expect((learned,blind),("0012213031","0010112233"),"held-out plans")
    recorded={(r["language"],r["split"]):r for r in table("frontier/results/transfer.csv")}
    combined=Counter()
    for lang in sorted({r["language"] for r in rows}):
        held=[(r["votes"],r["target"]) for r in rows if r["language"]==lang and
              (r["subject"],str(r["source_id"])) not in train]
        rec=recorded[lang,"heldout_ids"]
        expect(len(held),296,"heldout size")
        for name,vector in [("train",learned),("blind",blind)]:
            cert,wrong=totals(held,vector)
            expect((cert,wrong),(int(rec[name+"_certified"]),int(rec[name+"_wrong"])),f"{lang} {name}")
            if lang!="en":
                combined[name]+=cert
    expect((combined["train"],combined["blind"]),(2234,2231),"held-out headline")


def main():
    lite,old=read("multilingual/votes.json.gz"),read("archive/votes.json.gz")
    check_fixtures(lite,old)
    check_join(lite,old)
    check_frontier(lite)
    print("OK: both fixture digests and statuses; 509 exact matches; archive and multilingual unanimity; "
          "43,947 partition receipts, migration witnesses and held-out counts.")


if __name__=="__main__":
    main()
