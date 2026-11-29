"""Independent reciprocal check on the routing project's compact fixtures."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
from itertools import combinations
import json
from pathlib import Path

SLOTS = tuple(range(10))
FULL = (1 << 10) - 1


def popmask(members):
    return sum(1 << slot for slot in members)


def joint_routes():
    developers = [popmask(d) for d in [(0,1), (2,3), (4,5), (6,7), (8,), (9,)]]
    total = Counter()
    for dissent in SLOTS:
        dissent_bit = 1 << dissent
        # Under any rewrite, a binary rival's greatest possible total is the
        # union size plus the single dissenter if it falls outside that union.
        good = set()
        for route in range(1, FULL + 1):
            if all((group := dev | route).bit_count() + int(not group & dissent_bit) < 5
                   for dev in developers):
                good.add(route)

        @lru_cache(None)
        def covers(remaining):
            if remaining == 0:
                return Counter({0:1})
            result = Counter()
            first = remaining & -remaining
            for route in good:
                if route & first and (route & remaining) == route:
                    for count, multiplicity in covers(remaining ^ route).items():
                        result[count + 1] += multiplicity
            return result

        total.update(covers(FULL))
        for route in good:
            if route.bit_count() >= 2:
                assert route.bit_count() == 2 and route & dissent_bit
    assert dict(total) == {9:90, 10:10}
    return total


def coverage_433(ballots):
    valid = [0] * (FULL + 1)
    observed = Counter(vote for vote in ballots if vote not in ("?", "[invalid]"))
    if not observed:
        return 0
    candidate = observed.most_common(1)[0][0]
    for size in (3, 4):
        for group in combinations(SLOTS, size):
            fault = popmask(group)
            retained = Counter(vote for i, vote in enumerate(ballots)
                               if not fault & (1 << i) and vote not in ("?", "[invalid]"))
            unknown = 10 - retained.total()
            rivals = [value for key,value in retained.items() if key != candidate]
            valid[fault] = retained[candidate] > unknown + max(rivals, default=0)
    return sum(valid[a] and valid[b] and valid[c] for a,b,c in PARTITIONS)


def partitions():
    for four in combinations(SLOTS, 4):
        rem = sorted(set(SLOTS) - set(four))
        for other in combinations(rem[1:], 2):
            # Require first three-route to contain first remaining slot.
            three = (rem[0],) + other
            yield (popmask(four), popmask(three), popmask(set(rem) - set(three)))


PARTITIONS = tuple(partitions())
assert len(PARTITIONS) == 2100


def read(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def matched(root):
    ids = {n:(doc_hash, item) for n,doc_hash,item in read(root/"matched/english_item_hashes.json.gz")}
    new = {row["source_id"]:row for row in read(root/"multilingual/votes.json.gz")["rows"] if row["language"]=="en"}
    old = {row[0]:row for row in read(root/"archive/votes.json.gz")["rows"]}
    assert len(new) == 588 and len(old) == 12032 and set(ids) == set(new)
    all_counts, complete_counts = Counter(), Counter()
    unique = set()
    for n,row in new.items():
        _,oh,subject,target,old_votes = old[n]
        dh, ih = ids[n]
        assert dh == row["doc_hash"]
        if (oh, subject, target) != (ih, row["subject"], row["target"]):
            continue
        assert n not in unique
        unique.add(n)
        counts = dict(questions=1, lite=coverage_433(row["votes"]), archive=coverage_433(old_votes))
        all_counts.update(counts)
        if "?" not in old_votes and "[invalid]" not in row["votes"]:
            complete_counts.update(counts)
    for counts in (all_counts, complete_counts):
        counts["denominator"] = counts["questions"] * len(PARTITIONS)
    return dict(all_questions=all_counts, complete_questions=complete_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("routing_bundle_root", type=Path, help="Directory containing matched/, multilingual/, archive/")
    args = parser.parse_args()
    print(json.dumps(dict(joint_route_certifications=joint_routes(), matched=matched(args.routing_bundle_root)), indent=2))
