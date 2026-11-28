"""Describe within-question duration order in a pinned public model trace.

Run with no arguments to fetch the original JSON, or pass its local path.
The JSON output contains aggregate counts and no model-generated text.
"""

import argparse
import hashlib
import json
from math import comb
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


REPOSITORY = "mtkresearch/reasoning-behavior"
REVISION = "0147f40bc1089bcdc94f26168d0b5f7dac16d782"
SOURCE_PATH = "data/AIME2025__R10/gpt-oss/p1/results.json"
SOURCE_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{SOURCE_PATH}"
SHA256 = "e3e18af3507373efa906f701bfc655590404fd0e566a54c4fe8463d462062696"
BOX = re.compile(r"\\boxed\s*\{\s*([0-9]{1,3})\s*\}")
DIGITS = re.compile(r"[0-9]+")


def score(answer, gold):
    # AIME answers are nonnegative integers. The fallback is a textual exact-match
    # heuristic; it does not parse arbitrary mathematical expressions.
    text = answer or ""
    tokens = BOX.findall(text) or DIGITS.findall(text)
    return bool(tokens and int(tokens[-1]) == gold)


def uniform_subset_tail(panels, size, observed):
    """Exact permutation tail, conditional on each question's ten labels."""
    ways = {0: 1}
    for panel in panels:
        passes = sum(entry[2] for entry in panel)
        next_ways = Counter()
        for wins in range(size + 1):
            subsets = comb(passes, wins) * comb(len(panel) - passes, size - wins)
            for total, count in ways.items():
                next_ways[total + wins] += count * subsets
        ways = next_ways
    return sum(count for total, count in ways.items() if total >= observed) / sum(ways.values())


def analyze(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Trace digest differs from the pinned release")
    groups = defaultdict(dict)
    empty = 0
    for row in json.loads(raw):
        question, index = row["unique_id"].rsplit("-", 1)
        index = int(index)
        if index in groups[question]:
            raise ValueError("Duplicate trial")
        # Upstream has one degree-marked answer such as 336^\\circ.
        gold = re.fullmatch(r"([0-9]+)(?:\^\\circ)?", row["answer"])
        if gold is None:
            raise ValueError("Unexpected gold answer")
        answer = row["result"]["answer"]
        empty += int(not answer)
        duration = row["result"]["elapsed_seconds"]
        if type(duration) is not int or duration < 0:
            raise ValueError("Unexpected duration")
        groups[question][index] = (duration, index, score(answer, int(gold[1])))
    if len(groups) != 30 or any(set(row) != set(range(10)) for row in groups.values()):
        raise ValueError("Incomplete benchmark panel")

    panels = [sorted(trials.values()) for trials in groups.values()]
    total = sum(vote for panel in panels for _, _, vote in panel)
    prefixes = {}
    for k in (1, 3, 5, 10):
        chosen = sum(vote for panel in panels for _, _, vote in panel[:k])
        # A within-question uniformly sampled k-subset has k/10 of the panel's
        # successes in expectation. Determine possible scores under duration ties.
        low = high = cuts_with_ties = 0
        for panel in panels:
            cutoff = panel[k - 1][0]
            known = [vote for seconds, _, vote in panel if seconds < cutoff]
            tied = [vote for seconds, _, vote in panel if seconds == cutoff]
            need = k - len(known)
            cuts_with_ties += need < len(tied)
            low += sum(known) + max(0, need - tied.count(False))
            high += sum(known) + min(need, sum(tied))
        prefixes[k] = {
            "shortest_passes": chosen, "draws": k * len(groups),
            "uniform_expected_passes": total * k / 10,
            "tie_break_range": [low, high], "tied_cutoffs": cuts_with_ties,
        }

    directions = Counter()
    for panel in panels:
        s = sum(v for _, _, v in panel[:3])
        t = sum(v for _, _, v in panel)
        sign = "higher" if 10 * s > 3 * t else "lower" if 10 * s < 3 * t else "equal"
        directions[sign] += 1

    example = "aime2025-I-13"
    return {
        "source": f"https://github.com/{REPOSITORY}/blob/{REVISION}/{SOURCE_PATH}",
        "source_sha256": SHA256, "models": ["gpt-oss-120b"], "questions": len(groups),
        "trials": sum(map(len, panels)), "empty_answers_counted_as_misses": empty,
        "pass_definition": "Last plain boxed integer, else last digit-group, equals upstream gold integer.",
        "order": "Within each question, by recorded whole-second request duration then repetition ID. This replays a simultaneous launch; start times are unavailable.",
        "prefixes": prefixes, "shortest_three_fraction_vs_full_by_question": directions,
        "uniform_triples_upper_tail_at_observed_count": uniform_subset_tail(
            panels, 3, prefixes[3]["shortest_passes"]
        ),
        "example": {"id": example, "ranked_by_duration_seconds_and_exact_match": [
            [sec, int(ok)] for sec, _, ok in sorted(groups[example].values())]},
        "limits": "Binary exact matches, ten runs per question, one model, one benchmark; no inference on certificate error rates or on whether more polls were cancelled.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            raw = response.read(21_000_001)
    print(json.dumps(analyze(raw), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
