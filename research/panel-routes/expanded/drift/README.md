# When a rerouted model can change its vote

A historical trace records the old answer. Moving its call to a new route can produce a different answer. This study asks whether a particular recorded winner must still win after those differences **and** one entire route can report arbitrary answers. Every invalid output may take any label. We hold the other recorded ballots fixed. The drift budget is a sensitivity parameter. This corpus contains no paired reruns from which to estimate that parameter.

## One changed answer erases the two-move guarantee

In the 5 + 5 ten-model roster, move one voter from each route onto a third route. The new layout is 4 + 4 + 2. When all ten old votes say A, one original route can replace four with B. Either moved voter can also switch to B, producing a tie. The argument applies to any recorded panel because a coalition of five can prevent any candidate from retaining a strict lead. The same obstruction applies after moving three calls to form 4 + 3 + 3.

Now move **two calls from each original route** onto a third. This also yields groups of sizes four, three and three. This time the *new* route has four slots and the old routes have three each. A four-slot fault already covers every moved slot. A three-slot fault can be joined by one moved voter. Either way at most four slots are free to change. This placement certifies all 4,137 unanimous panels even with one drifting ballot. Every nonunanimous panel has a dissenting or unresolved slot that can lie outside a four-slot coalition in this placement, so unanimity is the exact rule. Of those unanimous winners, **172** disagreed with the recorded answer key.

| Calls retained on original routes | Calls on new routes | Calls moved | Zero drift | One moved ballot may change | Two may change |
|---|---|---:|---:|---:|---:|
| 4 + 4 | 2 | 2 | 4,137 | 0 | 0 |
| 4 + 3 | 3 | 3 | 4,297–4,454 | 0 | 0 |
| 3 + 3 | 4 | 4 | 4,269–4,539 | 4,137 | 0 |
| 3 + 2 | 2 + 2 + 1 | 5 | 4,971–5,068 | 4,209–4,400 | 0 |
| 2 + 2 | 2 + 2 + 2 | 6 | 5,192 | 4,824 | 4,137 |

Each cell counts panels with a guaranteed winner among 5,880 language–question pairs, from 588 source questions translated into ten languages. A range gives the minimum and maximum over *all* assignments of the models to that row’s route sizes. A point is the common result for all such assignments in this dataset. For the six-move row there are ten choices of the pair retained on each original route and fifteen pairings for the six migrants, giving 1,500 physical placements. Ignoring which pair stays on each old service collapses these to 825 distinct partitions. Drift depends on the first distinction because it applies only to moved slots. Per-language ranges, disagreements with the key, and a deterministic reference placement for each layout are in [results.json](results.json).

## What the planner can establish before seeing votes

Let $M$ be the moved slots and let $d$ range over final route domains. If one route may rewrite every answer and at most $k$ moved answers may change, the largest possible coalition has size

$$E=\max_d\bigl(|d|+\min(k,|M\setminus d|)\bigr).$$

Changing a moved slot within the failed route adds no votes to the coalition. A strict winner is possible for some ballot exactly when $2E<N$, where $N$ is the fixed panel size. A unanimous ballot attains margin $N-2E$. For a given original ballot, each threatened subset can receive arbitrary labels, as can every invalid answer. Give them all to the strongest rival among the surviving votes. Doing this for every route and eligible subset is exact.

For an original roster with route sizes $s_i$, suppose the winner must survive any $t$ dissenting or missing entries in an otherwise unanimous original ballot. Set $C=\lfloor(N-1)/2\rfloor-t$. If the original maximum size is at most $C$, keeping the original layout suffices. Otherwise the minimum number of rerouted slots is

$$m^*=\sum_i\max\bigl(0,s_i-(C-k)\bigr)$$

when $C>k$. When $C\le k$ there is no feasible repair. The construction assumes that every moved call can use a truly distinct fresh route.

**Lower bound.** If at most $k$ slots move, every migrated answer could change, and all slots from an originally oversized route can still support the same rival. A repair must therefore move more than $k$ slots. Let $r_i$ slots originally on route $i$ remain there. Failing that route exposes its $r_i$ retained originals and at least $k$ distinct moved slots total, counting both incoming moved slots and drift elsewhere. A roster that guarantees the original winner on every permitted dissent placement needs $r_i+k\le C$. Summing the required departures gives the formula. If $C\le k$, a failed route containing a moved slot and drift outside it can expose at least $k+1$ slots.

**Construction.** Retain up to $C-k$ original slots on each route and send the rest to fresh routes. When at most $C$ slots moved, they can share one fresh route. A fault on that route covers every mover. Otherwise pack each new route with at most $C-k$ slots, so a fault plus $k$ outside changes affects at most $C$ slots. This achieves the lower bound. The packing is one witness. Minimizing the number or financial cost of new providers requires additional constraints.

For the 5 + 5 roster, protecting every unanimous outcome against zero, one, two, or three changed moved votes costs **two, four, six, or eight** moved calls. To protect any single dissent in addition to one changed moved vote takes at least six moves. With no defensible maximum on changed moved votes, replay alone cannot certify a stable old winner from an initially infeasible roster. A coordinator can obtain fresh ballots after rerouting and certify the actual panel under its fault policy.

## Reproduction

Run from this directory. The first command requires NumPy. The second uses a separately implemented scalar counter that spends drift on leader votes before third-party votes and recomputes every fixed-assignment decision. All ten response labels remain available to a challenger.

```sh
python drift.py --fixture ../multilingual/votes.json.gz --output reproduced.json
python verify_drift.py --fixture ../multilingual/votes.json.gz --reference reproduced.json
python -m unittest -v test_drift test_repair
```

The scalar recount checked 223,440 fixed-assignment panel decisions against every per-language certification and disagreement count. The exhaustive oracle independently enumerates all 243 complete ternary ballots against each of 1,024 partial five-slot ballots for three drift budgets. A separate planner test enumerates all physical placements through five slots, including moves to other original routes, and all possible drift subsets. The larger empirical replay assumes stable nonmoved ballots and changes only the allowed counterfactual outcomes of moved calls. It measures no live route effects.
