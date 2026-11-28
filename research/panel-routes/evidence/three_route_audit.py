"""Independently test minimal rerouting on the published ten-model roster.

Run python evidence/three_route_audit.py from an extracted research bundle.
Reads local ballots and the declared routes; the panel certification library
is not needed. Both regroupings keep the recorded ballots fixed.
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATEWAY = {
    "claude-haiku-5-5", "claude-sonnet-5-5", "gemini-3.8-flash",
    "gpt-6-luna", "gpt-6.1-sol",
}


def survivor_winner(votes, domains):
    """Assign the entire failed group and all missing survivors to the strongest rival."""
    reported = Counter(v for v in votes if v != "[invalid]")
    if not reported:
        return None
    leader = reported.most_common(1)[0][0]
    for failed in domains:
        retained = Counter(v for i, v in enumerate(votes) if i not in failed)
        strongest_rival = max((n for v, n in retained.items()
                               if v not in (leader, "[invalid]")), default=0)
        if retained[leader] <= strongest_rival + len(failed) + retained["[invalid]"]:
            return None
    return leader


def main():
    fixture = json.loads((HERE / "votes.json").read_bytes())
    models = fixture["models"]
    first = {i for i, m in enumerate(models) if m in GATEWAY}
    second = set(range(len(models))) - first
    assert len(first) == len(second) == 5
    results = {}
    for count, layout in [(1, "4/4/2"), (2, "4/3/3")]:
        stats = Counter()
        for left, right in [(first, second)] if count == 1 else [(first, second), (second, first)]:
            for moved_left in combinations(sorted(left), 1):
                for moved_right in combinations(sorted(right), count):
                    groups = (left.difference(moved_left), right.difference(moved_right),
                              set(moved_left + moved_right))
                    certified = errors = 0
                    for row in fixture["rows"]:
                        votes = row["votes"]
                        winner = survivor_winner(votes, groups)
                        if layout == "4/4/2":
                            assert (winner is not None) == (len(set(votes)) == 1 and votes[0] != "[invalid]")
                        if winner is not None:
                            certified += 1
                            errors += winner != row["target"]
                    stats[certified, errors] += 1
        results[layout] = [
            {"certified": n, "disagreed_with_key": e, "assignments": k}
            for (n, e), k in sorted(stats.items())
        ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
