"""Run with python review_panel.py <directory containing panelcert.py>."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import sys

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
from panelcert import Panel

rng = Random(89131876)
candidates = ("A", "B", "C", "D")
completions = checks = certificates = 0
for scenario in range(160):
    n = 6
    domains = [rng.randrange(1 + scenario % 5) for _ in range(n)]
    ballots = [rng.choice([None, "dispute", *candidates, "A", "A", "A"]) for _ in range(n)]
    roster = {str(i): str(d) for i, d in enumerate(domains)}
    panel = Panel(roster, candidates)
    deliveries = []
    for i, vote in enumerate(ballots):
        if vote == "dispute":
            deliveries.extend([(str(i), "A"), (str(i), "D")])
        elif vote is not None:
            deliveries.extend([(str(i), vote)] * 2)
    rng.shuffle(deliveries)
    for voter, vote in deliveries:
        panel.record(voter, vote)

    resolved = [vote if vote in candidates else None for vote in ballots]
    leader = min(candidates, key=lambda name: (-resolved.count(name), name))
    rivals = [name for name in candidates if name != leader]
    worst_by_exact_cost = {}
    for final in product(candidates, repeat=n):
        changed = {domains[i] for i, vote in enumerate(resolved)
                   if vote is not None and final[i] != vote}
        worst = worst_by_exact_cost.setdefault(len(changed), [n+1] * len(rivals))
        for j, rival in enumerate(rivals):
            margin = final.count(leader) - final.count(rival)
            worst[j] = min(worst[j], margin)
        completions += 1

    for budget in range(len(set(domains)) + 2):
        decision = panel.certify(budget)
        permitted = [costs for faults, costs in worst_by_exact_cost.items() if faults <= budget]
        expected = [min(margins) for margins in zip(*permitted)]
        assert dict(decision.bounds) == dict(zip(rivals, expected))
        assert decision.winner == (leader if min(expected) > 0 else None)
        witness = panel.completion(decision)
        tally = Counter(witness.values())
        assert tally[leader] - tally[decision.rival] == min(expected)
        changed = {domains[i] for i, vote in enumerate(resolved)
                   if vote is not None and witness[str(i)] != vote}
        assert len(changed) <= budget
        checks += 1
        certificates += int(decision.winner is not None)

print(f"{completions} completions, {checks} queries, {certificates} certificates")
print(f"Source SHA-256 {sha256((source / 'panelcert.py').read_bytes()).hexdigest()}")
