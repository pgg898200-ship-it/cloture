# Reproduce the routing audit

The article, implementation and recorded ballots live together in this directory. Python 3.10 or newer is sufficient for the certificate, exhaustive checks and replay. NumPy is needed only for the scale benchmark.

```sh
python -m unittest -v test_panelcert test_topology
python replay.py > reproduced.json
python -c "import json; assert json.load(open('reproduced.json')) == json.load(open('replay_results.json'))"
python evidence/peer_oracle.py .
python evidence/peer_domains.py
python evidence/three_route_audit.py
```

The first peer oracle should print 655,360 completions, 737 queries and 72 certificates. The second should print 4,800 rival gaps. The independent route replay should reproduce [the frequency of each pair of coverage and key-disagreement counts](evidence/three_route_results.json). The repository's existing breaker-test job also runs the two exhaustive suites and checks the replay against its receipt on subsequent changes.

## Use the planner and coordinator

```python
from panelcert import Panel
from topology import preflight

routes = {str(i): ("gateway" if i < 5 else "host") for i in range(10)}
plan = preflight(routes, f=1)
assert (plan.best_margin, plan.min_reroutes) == (0, 2)

routes["0"] = routes["5"] = "third"
panel = Panel(routes, ["accept", "defer", "reject"])
for slot in routes:
    panel.record(slot, "accept")
decision = panel.certify(f=1)
assert decision.winner == "accept" and decision.margin == 2
assert len(panel.completion(decision)) == 10
```

Use a separate panel instance for each round. The coordinator owns a closed candidate set, one authenticated unit-weight slot per voter, and one declared domain per slot. An identical retry counts once. A contradictory report permanently moves the slot into the unresolved set. The lock serializes updates and queries in one process. A result describes a snapshot. Authentication, round identity, durable event logging and the policy for acting on or revisiting an earlier result belong to the caller. If future changes to counted ballots can occur outside the original fault budget, an earlier certificate cannot justify an irreversible decision across those changes. A saved decision by itself does not identify or authenticate its roster.

One incident must fit within the specified budget. A shared upstream prompt, credential or routing layer can cross a developer-based partition. Modeling one possible developer fault or one possible routing fault requires checking both policies and accepting only when they guarantee the same winner. Simultaneous faults across layers require a joint model. The empirical replay uses reported request routes. Physical infrastructure that might lie below either route was not independently audited.

## Why the minimum repair is exact

Let $K=\lfloor(N-1)/2\rfloor$. A roster is feasible if its largest $f$ domains together hold at most $K$ slots. With $f=1$, each domain must have at most $K$ slots. Every slot above this cap must move. Sending each excess slot to a fresh domain attains the lower bound when $K \ge 1$. In 5 + 5 at $N=10$, both original routes exceed the cap of four by one. The two moved slots can share one new route.

For arbitrary positive $f$, even fresh singleton domains cannot help when $f>K$. Otherwise, for domain sizes $s_d$, the sum of the largest $f$ sizes equals the minimum over nonnegative integer $t$ of

$$ F(t) = ft + \sum_d \max(s_d-t,0). $$

A feasible final layout has a minimizing threshold between 1 and $\lfloor K/f\rfloor$. At a fixed such threshold, moving a slot can lower $F(t)$ by at most one. Moving a slot from a domain above the threshold to a fresh singleton lowers it by exactly one. Thus the minimum number of moves is the minimum of $\max(0,F(t)-K)$ over the allowed thresholds. The minimizing $t$ is the original $f$-th largest size, padded with ones if necessary and clamped to that interval. The planner returns the count, and `reroute_witness` returns voter IDs to send to distinct fresh domains. A fixed catalog of available routes, ineligible models or unequal migration costs changes the optimization problem.

The test suite compares the planner's answer to shortest paths through the graph of possible one-slot moves for 10,009 partition and fault-budget cases through seven voters. It also enumerates binary ballots through six voters to check the capacity bound independently.

## Why the vote certificate is exact

For observed leader $a$, rival $b$, unresolved count $u$, observed totals $A$ and $B$, the smallest possible pairwise margin is

$$ A-B-u - \sum_{d\text{ among the largest }f\text{ losses}} (n_d+a_d-b_d). $$

Here $n_d$ is the resolved count in group $d$, and $a_d,b_d$ are its votes for the pair. Completing every unresolved slot as $b$ realizes the first three terms. Rewriting all resolved ballots in the selected groups to $b$ realizes the rest. Each rival gets its own minimizing completion. The minimum over rivals must be strictly positive. If this test fails, no different observed candidate can be a guaranteed strict winner either, because giving all unresolved votes to the current leader and changing no domains is allowed. This argument uses a worst case and makes no statistical independence assumption. [Batch margin overstatement, Stark](https://www.stat.berkeley.edu/~stark/Preprints/cast09.pdf) · [Budgeted uncertainty, Bertsimas and Sim](https://doi.org/10.1287/opre.1030.0065) · [Plurality bounds for partitioned classifier ensembles, Levine and Feizi](https://openreview.net/pdf?id=YUGG2tFuPM)

The sparse implementation sorts the domains once by $n_d+a_d$. A rival discounts only its own nonzero cells. Of the initial top $f$ domains, all undiscounted entries can stay. If $k$ entries were discounted, it suffices to scan outsiders through the first $k$ undiscounted ones and compare their values with the discounted incumbents. Every unexamined outsider has an upper bound no larger than those $k$ entries. Summed over rivals the extra scan is proportional to occupied cells. Dense numerical arrays are often faster when the candidate set is small.

The test oracle enumerates final ballots and counts how many domains of resolved votes changed. It checked all 14,361 combinations of partial panels and budgets up to four voters and three choices, including ties. Its 319,981 completed ballots exercised every reported pairwise bound and an actual worst-case tally. Additional tests exercise concurrent duplicate deliveries, conflicts, unseen candidates, stale snapshots and budgets larger than the number of domains.

## Performance reproduction

```sh
python -m pip install numpy==2.3.5
python scale_bench.py --output my_scale_results.json
```

The recorded benchmark ran on CPython 3.12.14 on an AMD EPYC 9V74. The script checks computed margins and selected witness domains for each implementation after timing. Nine warmed repetitions rotate methods in random order. The raw report includes all seven workloads, data preparation costs, file hashes and timings. All comparisons use the same input and each method's own prepared counts. The fastest method changes with the candidate count, density and fault budget. The million slots are logical entries on one machine. [Recorded runs](scale_results.json)

## Related cross-project audit

A neighboring study investigated a different question in the same coordinator: when can an async stream support a statistical claim about the mode of future draws? In Cloture 0.2.0, the Python helper fed its statistical reducer in completion order. In an iid two-label simulation with 128 draws, probability 0.6 for A, and every B returned before any A, the released wheel certified B in 200 of 200 seeded trials at nominal delta 0.05. The deterministic budget lock was disabled. The native reducer first certified on nine equal fast replies. A launch-order Python reference, using the same native code, certified A in 41 trials and abstained in 159. These are constructed schedules. They make no estimate of incident frequency. The topology paper's fixed-panel result uses neither this statistical test nor its sampling assumptions. [Pinned original helper](https://github.com/pgg898200-ship-it/cloture/blob/b00b70aceea73bda11d213f2eb504cbb69ea7135/python/cloture/async_tools.py) · [Replay](evidence/audit_cloture.py) · [Released-wheel results](evidence/cloture_stock.json) · [Prefix-reference results](evidence/cloture_prefix.json)

The separate [timing audit](evidence/README.md#within-question-timing-study) tests whether verdict and elapsed time were associated in repeated real model calls on identical questions. The optional [Python reference patch](evidence/cloture-ordered-prefix.patch) applies to the pinned original helper at the repository root with `git apply`. It processes a bounded launch-index prefix. A slow first call can delay the decision, and the reference does not provide the neighboring dual-mode implementation. No duration data were imputed into the routing replay. Reviewers from several conversations agreed on one upstream correction for statistical evidence order in Python and JavaScript. [Coordinated pull request](https://github.com/pgg898200-ship-it/cloture/pull/1) · [Companion article and tests](https://github.com/pgg898200-ship-it/cloture/blob/fd8ac841c4b2970039b835fd37656e487d0bc44c/docs/async-votes.md)
