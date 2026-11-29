"""CIFAR-10H ten-voter replay and exact uniform-panel sensitivity. Standard library.

python cifar.py --output cifar_results.json
python cifar.py --archive /path/to/cifar10h-raw.zip --output cifar_results.json
No individual rows are written out. Paper: doi:10.1109/ICCV.2019.00971.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import urllib.request
import zipfile
from collections import Counter, defaultdict
from math import comb, fsum, sqrt
from pathlib import Path

COMMIT = "389f22d9d300ec71a4c44735d46f550c94b957ab"
SOURCE = f"https://raw.githubusercontent.com/jcpeterson/cifar-10h/{COMMIT}/data/cifar10h-raw.zip"
DIGEST = "4b0283f9b2ae72a616eeb4a2a38474cc2a238eb041bfb8df5ead3a8a47f35aa3"
LAYOUTS = {
    "5/5": ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9)),
    "4/4/2": ((0, 1, 2, 3), (5, 6, 7, 8), (4, 9)),
    "4/3/3": ((0, 1, 2, 3), (5, 6, 7), (4, 8, 9)),
}


def read_items(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("upstream archive failed SHA-256 verification")
    items = defaultdict(dict)
    keys, n_raw, attn = {}, 0, 0
    with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open("cifar10h-raw.csv") as cf:
        for row in csv.DictReader(io.TextIOWrapper(cf)):
            n_raw += 1
            if int(row["is_attn_check"]):
                attn += 1
                continue
            # The actual raw archive misspells the image-index header.
            item = int(row["cifar10_test_test_idx"])
            worker = int(row["annotator_id"])
            key, choice = int(row["true_label"]), int(row["chosen_label"])
            assert keys.setdefault(item, key) == key
            assert worker not in items[item] and 0 <= choice < 10 and 0 <= key < 10
            items[item][worker] = choice
    assert set(items) == set(range(10000))
    assert sum(map(len, items.values())) == 514200
    return items, keys, n_raw, attn


def explicit_winner(votes, layout):
    """Try each failing route. Transfer every affected vote to each rival."""
    original = Counter(votes)
    leader = max(range(10), key=lambda a: original[a])
    for route in layout:
        removed = Counter(votes[j] for j in route)
        retained = original[leader] - removed[leader]
        for rival in range(10):
            if rival != leader and retained <= original[rival] - removed[rival] + len(route):
                return None
    return leader


def structural_winner(votes, layout):
    if layout == "5/5":
        return None
    if layout == "4/4/2":
        return votes[0] if len(set(votes)) == 1 else None
    leader = votes[4]
    if any(x != leader for x in votes[4:]):
        return None
    dissent = [x for x in votes[:4] if x != leader]
    return leader if len(dissent) <= 2 and len(set(dissent)) == len(dissent) else None


def expectation(counts, key):
    """Return exact integer counts of certified assignments, key errors, sample space."""
    n = counts.total()
    denom_a = comb(n, 10)
    # Outside the route of four and inside it form two disjoint unordered sets.
    # Neither the internal split of the outside six nor order affects this test.
    denom_b = comb(n, 6) * comb(n-6, 4)
    total_a = wrong_a = total_b = wrong_b = 0
    for a, v in counts.items():
        ways_a = comb(v, 10)
        total_a += ways_a
        wrong_a += ways_a * (a != key)
        if v < 6:
            continue
        other = [k for label, k in counts.items() if label != a]
        distinct_pairs = sum(x*y for x,y in itertools.combinations(other, 2))
        ways_b = comb(v, 6) * (comb(v-6,4) + comb(v-6,3)*(n-v) + comb(v-6,2)*distinct_pairs)
        total_b += ways_b
        wrong_b += ways_b * (a != key)
    return {"5/5": (0, 0, 1), "4/4/2": (total_a, wrong_a, denom_a),
            "4/3/3": (total_b, wrong_b, denom_b)}


def check_formula():
    # Exhaust all ordered 3-label, ten-slot votes against a shape-independent
    # route-removal oracle. Separately verify the random-draw expression by
    # literally enumerating 6+4 sets on multisets (including split dissent).
    n_tests = 0
    for votes in itertools.product(range(3), repeat=10):
        for layout, groups in LAYOUTS.items():
            assert structural_winner(votes,layout) == explicit_winner(votes,groups)
            n_tests += 1
    # Restricted-growth strings enumerate every equality pattern over ten votes
    # exactly once. Certification ignores arbitrary permutations of label names.
    def equality_patterns(prefix=(0,)):
        if len(prefix) == 10:
            yield prefix
            return
        for label in range(max(prefix)+2):
            yield from equality_patterns(prefix+(label,))
    orbit_checks = 0
    for pattern in equality_patterns():
        for name, groups in LAYOUTS.items():
            assert structural_winner(pattern, name) == explicit_winner(pattern, groups)
            orbit_checks += 1
    assert orbit_checks == 3 * 115975
    formula_checks = 0
    for votes in ((0,)*9+(1,2,2), (0,)*10+(1,2), (0,)*8+(1,1,2,2), (0,)*7+(1,)*5):
        ways = Counter()
        for selected in itertools.combinations(range(len(votes)), 10):
            vals = [votes[i] for i in selected]
            if len(set(vals)) == 1:
                ways["4/4/2", vals[0]] += 1
            for inside in itertools.combinations(range(10), 4):
                outside = [i for i in range(10) if i not in inside]
                ordered = [vals[i] for i in list(inside)+outside]
                winner = explicit_winner(ordered, LAYOUTS["4/3/3"])
                if winner is not None:
                    ways["4/3/3", winner] += 1
        for key in (0,1,2):
            for layout, (total, wrong, _) in expectation(Counter(votes),key).items():
                assert total == sum(ways[layout,a] for a in range(3))
                assert wrong == sum(ways[layout,a] for a in range(3) if a != key)
                formula_checks += 1
    return {"exhaustive_layout_checks": n_tests, "all_equality_pattern_layout_checks": orbit_checks, "draw_formula_checks": formula_checks}


def replay(raw):
    items, keys, raw_rows, attention = read_items(raw)
    counts_by_layout = {s: Counter(certified=0, key_disagreements=0) for s in LAYOUTS}
    means = {s: [] for s in LAYOUTS}
    cohorts = defaultdict(Counter)
    all_workers = set()
    roster_hash = hashlib.sha256()
    plurality = Counter()
    for item, votes in sorted(items.items()):
        key = keys[item]
        all_workers.update(votes)
        priority = lambda worker: (hashlib.sha256(f"cifar10h-panel-v1/{item}/{worker}".encode()).digest(),worker)
        chosen = sorted(votes, key=priority)[:10]
        panel = [votes[w] for w in chosen]
        assert len(panel) == len(chosen) == 10
        roster_hash.update(f"{item}/{','.join(map(str,chosen))}/{','.join(map(str,panel))}/{key}\n".encode())
        counts = Counter(votes.values())
        pcounts = Counter(panel)
        head = max(pcounts.values())
        tops = [k for k in pcounts if pcounts[k] == head]
        plurality["unique" if len(tops)==1 else "tie"] += 1
        plurality["unique_wrong"] += len(tops)==1 and tops[0]!=key
        held = counts - pcounts
        cohort = "heldout_majority_share_ge_90pct" if max(held.values())*10 >= 9*held.total() else "heldout_majority_share_lt_90pct"
        cohorts[cohort]["items"] += 1
        for name, groups in LAYOUTS.items():
            w = explicit_winner(panel, groups)
            assert structural_winner(panel, name) == w
            counts_by_layout[name]["certified"] += w is not None
            counts_by_layout[name]["key_disagreements"] += w is not None and w != key
            cohorts[cohort][name] += w is not None
        for name, (num, wrong, denom) in expectation(counts, key).items():
            means[name].append((num / denom, wrong / denom))
    empirical = {}
    for name, arr in means.items():
        yes = fsum(row[0] for row in arr)
        no = fsum(row[1] for row in arr)
        empirical[name] = {"expected_certified_items": yes, "expected_certified_key_disagreements": no,
                           "mean_item_probability": yes/len(arr)}
    # On the same draw, unanimity guarantees 4/3/3. The paired gain is a
    # Bernoulli variable, not the difference of two independent variables.
    gain_prob = [b[0] - a[0] for a, b in zip(means["4/4/2"], means["4/3/3"])]
    assert all(0 <= p <= 1 for p in gain_prob)
    paired_draw_gain = {"expected_additional_images": fsum(gain_prob),
                        "sd_additional_images_independent_panel_draw_per_image":
                            sqrt(fsum(p*(1-p) for p in gain_prob))}
    return {"uniform_draw_paired_gain": paired_draw_gain, "source": SOURCE, "sha256": DIGEST, "source_commit": COMMIT, "raw_rows": raw_rows,
            "attention_check_rows_removed":attention, "ordinary_ratings": raw_rows-attention,
            "images":len(items), "unique_annotators":len(all_workers), "selected_ballots":10*len(items),
            "min_ratings_per_image":min(map(len,items.values())), "max_ratings_per_image":max(map(len,items.values())),
            "fixed_panel_selection":"first ten distinct annotators per image ordered by SHA256(cifar10h-panel-v1/{image index}/{annotator ID}), IDs break hash ties",
            "fixed_panel_sha256":roster_hash.hexdigest(), "fixed_panel_raw_plurality":plurality,
            "fixed_panel":counts_by_layout,"fixed_panel_by_heldout_agreement":cohorts,
            "all_uniform_selections":empirical,"layout_slot_indices":LAYOUTS,"self_checks":check_formula()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--output",type=Path,default=Path("cifar_results.json"))
    args = ap.parse_args()
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=90) as source:
            data = source.read()
    result = replay(data)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result["fixed_panel"], sort_keys=True))
