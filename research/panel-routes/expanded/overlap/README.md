# When two failure domains overlap

Nine agents return A. One provider serves agents 0, 1 and 2. One region hosts agents 2, 3 and 4. Give each remaining slot its own provider or region in the respective layer.

Any two failed providers can rewrite at most four ballots. The same holds for any two failed regions. Both layer-specific checks certify A by at least one vote. A simultaneous failure of the large provider and region covers **five distinct agents**. Rewriting their ballots to B gives B a 5–4 win. Agent 2 was affected twice and still casts one vote.

## What the check guarantees

The caller supplies a fixed roster, a finite answer set, and a registry mapping named failures to affected voter IDs. Any combination of at most zero, one, or two registered failures may occur, including combinations across layers. This model permits arbitrary simultaneous failures within its count budget. No probability or independence assumption enters the calculation. One unregistered dependency can invalidate the coverage claim.

Each registered slot has unit weight. Identical retries count once. Missing ballots and IDs that report conflicting answers can take any value. Any ballot touched by the selected failures can change to any answer. A positive certificate means the same candidate is the unique plurality winner in **every** resulting tally. It says nothing about the factual answer. A caller that permits only certain combinations, such as one failure per layer, should interpret this universal check as conservative for that smaller set of possibilities.

For observed leader A and rival B, first give all unresolved slots to B. Let the resulting signed margin be m. For each resolved slot, changing a vote from A to B costs the leader two points, changing a third answer to B costs one, and leaving a B vote unchanged costs zero. Unresolved slots contribute zero additional loss because the initial margin already assigns them to B. Write w(S) for the sum of these losses over slots in S. The exact pairwise lower bound is

    m − max w(union of up to f registered failure sets).

Rewriting the maximizing union to B attains equality. The observed leader is enough to test because assigning all unresolved votes to that leader and taking zero failures prevents any other candidate from becoming a unique winner. The returned bounds include one specific set of failures for each rival. A bound of zero admits a tie.

## Implementation

`Registry.snapshot(reports).certify(f)` consumes one snapshot. Collecting another response or disputing a previous response requires a new snapshot. `snapshot.completion(decision.worst)` materializes the limiting complete ballot. The roster and registry should correspond to the actual routing assignments for this round.

The query represents voter sets as integer bitsets and computes w by two population counts. For two faults, w(S∪T) = w(S)+w(T)−w(S∩T). Sort individual sets by their loss and skip pairs whose sum cannot improve the best witness already found. When every nonempty registered failure contains the same core of voters, remove the intersection at setup, evaluate residual sets, and add the core's loss once. Empty events and equivalent masks can be discarded because the fault count is an upper bound.

With C candidates, D distinct nonempty event masks, and B machine words per voter bitmap, the two-fault worst-case query cost is O(C(D log D + D²B)). Registry bitsets take O(DB) words and answer bitsets O(CB), in addition to the roster and received votes. The fixed-budget restriction matters: with unanimous ballots and arbitrary f, selecting f registered faults to maximize the number of changed votes is the maximum coverage problem exactly. The implementation rejects larger budgets.

## Reproduce

Use Python 3.10 or later. No dependencies are required.

```sh
python -m unittest -v
python bench_overlap.py
```

The complete-ballot oracle enumerates every registry of distinct nonempty failure subsets on three slots, every three-answer partial panel, and all three supported fault budgets. Across **24,576** queries it checks the guarantee, every per-rival margin, and the legality and attained margin of each witness. Another 192 seeded queries include up to six slots, conflicting reports, duplicate events, empty events, and retries. Thirty more queries compare against direct set-based tallies on panels from 31 to 513 slots, including bitmap boundaries.

The timing replay uses 8,192 synthetic slots, six candidates, 96 named failure sets, and a two-fault budget. All methods receive identical warm masks and must return all five pairwise bounds with witnesses. The direct baseline unions projected bitsets, sorts singleton gains, and exits on a global upper bound. Its bounded version also skips each row or pair when their optimistic score cannot win. Table entries are median process CPU milliseconds over 12 interleaved trials in CPython 3.12.14 on x86-64 Linux. Compilation, workload generation, network delivery, and rendering the full witness tally are outside the timed query. Wall-clock medians and raw CPU samples are in `results.json`.

| Registered set geometry | Certificate | Bounded direct union | Direct union |
|---|---:|---:|---:|
| Three partition layers | 0.617 | 0.614 | 13.825 |
| Four large overlapping sets and many small sets | 0.585 | 0.603 | 17.705 |
| Every set shares the same core | 0.512 | 18.175 | 17.274 |
| All but one set share the core | 15.532 | 20.281 | 17.878 |

On the first two workloads the bounded direct implementation was about as fast as the certificate. Factoring out a common intersection mattered when every event shared it. Removing the core from a single registry entry largely erased that benefit. The large swings explain why setup and set geometry belong in a timing report.
