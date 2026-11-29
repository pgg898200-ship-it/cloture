"""Exhaustive membership search for a ten-ballot, four-route reference system.

Usage: python frontier.py --fixture PATH --out OUTPUT_DIRECTORY
Fixture: gzip or plain JSON with models[] and rows[{id,subject,votes,target,
language?,source_id?}]. Dependencies: numpy. Inputs are held fixed across routes.
"""
import argparse
import csv
import gzip
import hashlib
from itertools import permutations
import json
from pathlib import Path
from collections import Counter
import numpy as np

LABELS = "ABCDEFGHIJ"
GATEWAY = {"claude-haiku-5-5", "claude-sonnet-5-5", "gemini-3.8-flash", "gpt-6-luna", "gpt-6.1-sol"}
# Declare budget and split before opening held-out votes.
TRANSFER_MOVES, TRANSFER_NEW = 4, 2
SALT = "panel-routing-subject-split-v1"


def bits(flags):
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def load_fixture(path):
    blob = path.read_bytes()
    data = json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)
    models = data["models"]
    if len(models) != 10 or models != sorted(set(models)) or not GATEWAY <= set(models):
        raise ValueError("unexpected roster/order")
    grouped = {}
    for r in data["rows"]:
        key = (r["subject"], str(r.get("source_id", r["id"])))
        lang = r.get("language", "en")
        if key in grouped.setdefault(lang, {}):
            raise ValueError(("duplicate cross-language ID within language", key, lang))
        grouped[lang][key] = r
    keys = sorted(grouped["en"])
    if not all(set(rows) == set(keys) for rows in grouped.values()):
        raise ValueError("cross-language source ID mismatch")
    train = set()
    for subject in sorted({s for s, _ in keys}):
        # Stable question-level half-split within each subject.
        subject_keys = [k for k in keys if k[0] == subject]
        shuffled = sorted(subject_keys, key=lambda k: hashlib.sha256(
            json.dumps([SALT, *k]).encode()).hexdigest())
        train.update(shuffled[:len(shuffled)//2])
    langs = sorted(grouped)
    rows = [grouped[lang][k] for lang in langs for k in keys]
    return models, rows, langs, keys, train, hashlib.sha256(blob).hexdigest()


def mask_tables(rows):
    votes = np.array([[LABELS.index(c) if c in list(LABELS) else -1 for c in r["votes"]]
                      for r in rows], dtype=np.int8)
    if votes.shape != (len(rows), 10):
        raise ValueError("every row requires ten answers")
    if any(c not in (*LABELS, "[invalid]") for r in rows for c in r["votes"]):
        raise ValueError("invalid vote encoding")
    gold = np.array([LABELS.index(r["target"]) for r in rows])
    onehot = votes[:,:,None] == np.arange(10)
    total = onehot.sum(axis=1, dtype=np.int8)
    winner = total.argmax(axis=1)
    safe = []
    ids = np.arange(len(rows))
    for mask in range(1024):
        size = mask.bit_count()
        if size >= 5:
            safe.append(0)
            continue
        retain = [i for i in range(10) if not (mask >> i & 1)]
        observed = onehot[:,retain,:].sum(axis=1, dtype=np.int8)
        free = 10 - observed.sum(axis=1)
        lead = observed[ids, winner].copy()
        observed[ids, winner] = -1
        safe.append(bits(lead > free + observed.max(axis=1)))
    return safe, bits(winner != gold)


def partitions(i=0, masks=()):
    if i == 10:
        yield masks
        return
    for j in range(len(masks)):
        yield from partitions(i+1, (*masks[:j], masks[j] | (1<<i), *masks[j+1:]))
    if len(masks) < 4:
        yield from partitions(i+1, (*masks, 1<<i))


def vector(code):
    return ''.join(str(code >> (2*(9-i)) & 3) for i in range(10))


def mask_result(vec, safe):
    groups = [sum(1<<i for i, label in enumerate(vec) if label == digit) for digit in "0123"]
    result = safe[0]
    for mask in groups:
        result &= safe[mask]
    return result


def main(args):
    models, rows, langs, keys, train, digest = load_fixture(args.fixture)
    safe, wrong = mask_tables(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    length = len(keys)
    lang_masks = {lang: ((1 << length)-1) << (j*length) for j,lang in enumerate(langs)}
    en = lang_masks["en"]
    train_mask = bits(np.array([key in train for lang in langs for key in keys]))
    test_mask = ((1<<len(rows))-1) ^ train_mask
    slices = {"en_train": en & train_mask, "en_all": en, "pooled_all": train_mask | test_mask, **{f"all_{l}":mask for l,mask in lang_masks.items()}}
    # Kept separately from memberships: a physical labeling may assign any occupied
    # group to one of 4 routes. Empty originals, flips and unused new routes count.
    count = 0
    buckets = {}
    initial0 = sum(1<<i for i,m in enumerate(models) if m in GATEWAY)
    placement_code = [sum(1 << (2*(9-i)) for i in range(10) if mask >> i & 1) for mask in range(1024)]
    ordering = list(slices)
    balanced_partitions = []
    with gzip.open(args.out/"partitions.csv.gz","wt", newline="") as pf:
        partition_writer = csv.writer(pf)
        partition_writer.writerow(["mask1","mask2","mask3","mask4","shape",*ordering])
        for masks in partitions():
            possible = safe[0]
            for m in masks:
                possible &= safe[m]
            scores = tuple((possible & sm).bit_count() for sm in slices.values())
            shape = tuple(sorted((m.bit_count() for m in masks),reverse=True)) + (0,)*(4-len(masks))
            partition_writer.writerow([*masks,*([0]*(4-len(masks))),"-".join(map(str,shape)),*scores])
            units = [placement_code[m] for m in masks]
            same0 = [(m & initial0).bit_count() for m in masks]
            same1 = [m.bit_count()-a for m,a in zip(masks,same0)]
            placement_budgets = set()
            eligible_balanced = False
            for perm in permutations(range(4),len(masks)):
                count += 1
                new = sum(p >= 2 for p in perm)
                moves = 10 - (same0[perm.index(0)] if 0 in perm else 0) - (same1[perm.index(1)] if 1 in perm else 0)
                if shape == (3,3,2,2) and moves <= TRANSFER_MOVES:
                    eligible_balanced = True
                placement_budgets.add((new,moves))
                cell = buckets.setdefault((new,moves), None)
                if cell is None:
                    cell = buckets[new,moves] = dict(count=0, best=[None]*len(ordering), baseline=None, hist=Counter(), adaptive=0)
                code = sum(d*u for d,u in zip(perm,units))
                cell["count"] += 1
                cell["hist"][scores[1]] += 1
                rec = (shape,moves,code)
                if cell["baseline"] is None or rec < cell["baseline"]:
                    cell["baseline"] = rec
                for j,s in enumerate(scores):
                    rec = (-s,moves,code)
                    if cell["best"][j] is None or rec < cell["best"][j]:
                        cell["best"][j] = rec
            for budget in placement_budgets:
                buckets[budget]["adaptive"] |= possible
            if eligible_balanced:
                balanced_partitions.append(possible)
    assert count == 4**10

    with (args.out/"frontier.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["max_new","max_moves","labeled_layouts","blind_vector","blind_en_all","mean_en_all",
                         "min_en_all","median_en_all","max_en_all","train_vector","train_en_train","blind_en_train",
                         "train_en_test","blind_en_test","clairvoyant_en","clairvoyant_pooled","oracle_pooled","oracle_pooled_vector",*[f"oracle_{l}" for l in langs],*[f"oracle_vector_{l}" for l in langs]])
        for new in range(3):
            for moves in range(11):
                cells = [c for (a,b),c in buckets.items() if a<=new and b<=moves]
                best = [min(c["best"][j] for c in cells) for j in range(len(ordering))]
                blind = vector(min(c["baseline"] for c in cells)[2])
                learned = vector(best[0][2])
                hist = sum((c["hist"] for c in cells),Counter())
                num = sum(hist.values())
                def median_rank(rank):
                    acc = 0
                    for v,n in sorted(hist.items()):
                        acc += n
                        if acc > rank: return v
                    raise ValueError("rank beyond population")
                median = (median_rank((num-1)//2) + median_rank(num//2))/2
                blind_bits = mask_result(blind,safe)
                learned_bits = mask_result(learned,safe)
                adaptive = 0
                for c in cells:
                    adaptive |= c["adaptive"]
                writer.writerow([new,moves,num,blind,(blind_bits & en).bit_count(),
                                 round(sum(v*n for v,n in hist.items())/num,4),min(hist),median,-best[1][0],
                                 learned,-best[0][0],(blind_bits & en & train_mask).bit_count(),
                                 (learned_bits & en & test_mask).bit_count(),(blind_bits & en & test_mask).bit_count(),
                                 (adaptive & en).bit_count(),adaptive.bit_count(),-best[2][0],vector(best[2][2]),*[-r[0] for r in best[3:]],*[vector(r[2]) for r in best[3:]]])
                if (new,moves)==(TRANSFER_NEW,TRANSFER_MOVES):
                    chosen,balanced = learned,blind
    if "sw" in langs:
        # Exploratory slice motivated by the frontier, never used for selecting transfer designs.
        pair = [models.index(x) for x in ("gpt-6-luna", "gpt-6.1-sol")]
        def paired_markers(row):
            v = row["votes"]
            return all(v[j] == "[invalid]" for j in pair)
        def others_agree(row):
            remaining = {a for i,a in enumerate(row["votes"]) if i not in pair}
            return len(remaining)==1 and "[invalid]" not in remaining
        both = bits(np.array([paired_markers(row) for row in rows]))
        signature = both & bits(np.array([others_agree(row) for row in rows]))
        sensitivity = []
        with (args.out/"frontier.csv").open() as f:
            for rec in csv.DictReader(f):
                if rec["max_new"]!="2" or rec["max_moves"] not in ("4","5"):
                    continue
                for score, field in [("pooled_all","oracle_pooled_vector"),("sw_all","oracle_vector_sw")]:
                    v = rec[field]
                    passed = mask_result(v, safe)
                    for lang in ("sw","en"):
                        pop = lang_masks[lang]
                        sensitivity.append(dict(objective=score, max_moves=rec["max_moves"],language=lang,vector=v,
                            total_certified=(passed&pop).bit_count(),both_invalid=(both&pop).bit_count(),
                            both_invalid_others_agree=(signature&pop).bit_count(),signature_certified=(passed&signature&pop).bit_count(),
                            outside_signature_certified=(passed&~signature&pop).bit_count()))
        with (args.out/"paired_invalid.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=sensitivity[0]);writer.writeheader();writer.writerows(sensitivity)

    # Paired uncertainty: sample original held-out questions, keeping translations together.
    # Positive differences are coverage wins. No population inference beyond this panel.
    bl=mask_result(balanced,safe)
    tr=mask_result(chosen,safe)
    transfer=[]
    test_idx=[i for i,key in enumerate(keys) if key not in train]
    deltas=np.zeros(len(test_idx), dtype=int)
    for j,l in enumerate(langs):
        for split,mm in [("train_ids",train_mask),("heldout_ids",test_mask),("all_ids",train_mask | test_mask)]:
            mask=mm & lang_masks[l]
            transfer.append({"language":l,"split":split,"n":mask.bit_count(),"train_certified":(tr&mask).bit_count(),
                  "blind_certified":(bl&mask).bit_count(),"train_wrong":(tr&mask&wrong).bit_count(),
                  "blind_wrong":(bl&mask&wrong).bit_count(),"train_only":(tr&~bl&mask).bit_count(),
                  "blind_only":(bl&~tr&mask).bit_count()})
        if l!="en":
            for k,i in enumerate(test_idx):
                bit=1<<(j*length+i)
                deltas[k] += bool(tr&bit)-bool(bl&bit)
    if len(langs)>1:
        rng=np.random.default_rng(43117)
        boot=rng.choice(deltas,(10000,len(deltas)),replace=True).mean(axis=1)/(len(langs)-1)
        interval=[float(v) for v in np.quantile(boot,[0.025,0.975])]
        mean=float(deltas.mean()/(len(langs)-1))
    else: mean=interval=None
    with (args.out/"balanced_distribution.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slice","eligible","min","median","mean","max","learned","deterministic_blind","unique_partitions"])
        for label, mask in [("en_train",en & train_mask), ("en_test",en & test_mask),
                            ("other_lang_test", ~en & test_mask), ("all_pooled",train_mask|test_mask)]:
            scores = [(x & mask).bit_count() for x in balanced_partitions]
            writer.writerow([label,mask.bit_count(),min(scores),float(np.median(scores)),round(float(np.mean(scores)),4),
                             max(scores),(tr & mask).bit_count(),(bl & mask).bit_count(),len(scores)])
    with (args.out/"transfer.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=transfer[0]);writer.writeheader();writer.writerows(transfer)
    meta={"fixture_sha256":digest,"models":models,"original_vector":''.join("0" if m in GATEWAY else "1" for m in models),
          "route_ids":{"0":"LLM Gateway","1":"Neuralwatt","2":"hypothetical third","3":"hypothetical fourth"},
          "rows":len(rows),"languages":langs,"source_items":len(keys),"train_ids":len(train),"heldout_ids":len(test_idx),
          "partitions":sum(1 for _ in partitions()),"labeled_layouts":count,"transfer_max_new":TRANSFER_NEW,
          "transfer_max_moves":TRANSFER_MOVES,"learned":chosen,"balanced":balanced,"heldout_nonenglish_delta":mean,
          "heldout_nonenglish_delta_cluster_bootstrap95":interval}
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
