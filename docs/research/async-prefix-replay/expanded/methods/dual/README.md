# When can a finite run settle?

Fix the logical IDs of *all* trials before the run. A win contributes a factor of 3/2, and a loss contributes 1/2. The question is whether any prefix of this particular finite run ever reaches a threshold of 20. Its answer can be determined with partial information.

For a prefix of length $k$, let $h(k)$ be the minimum number of wins required, that is, the least integer $w$ satisfying $3^w \ge 20\,2^k$. Record the number of known wins $a(k)$ and known losses $b(k)$.

- Return **YES** if some prefix has $a(k) \ge h(k)$.
- Return **NO** if every prefix has $k-b(k)<h(k)$.
- Otherwise return **WAIT**. Filling all remaining slots with losses yields NO, while filling all of them with wins yields YES. Any procedure returning a definite answer at this moment must be wrong for at least one allowed completion.

NO means no prefix of this finite run will cross its prespecified barrier. The inference attached to a YES depends on a separately justified conditional null. The inequalities themselves are deterministic. They require immutable terminal reports and a finite manifest with a fixed order.

## Which missing worker matters?

The exact number of pending wins needed to make a crossing possible is

```
min over feasible prefixes k of h(k) − a(k)
```

A prefix is feasible when $k-b(k) \ge h(k)$. If none are feasible, no number of wins can change the answer. Otherwise the minimizing prefix contains enough pending slots to supply the missing wins, and every crossing completion must supply at least the minimum.

While waiting, a single pending win can settle the run exactly when it falls inside a prefix one known win short. The last such prefix includes all these slots. A single pending loss can settle the run only when every still-feasible prefix is exactly on its all-win boundary. It must occur within *every* feasible prefix, meaning within the earliest one. The optional `diagnose()` method exposes both sets. Asking for a diagnosis costs a linear scan; ordinary delivery costs logarithmic time and decision lookup takes constant time.

## Losing early workers can matter far more than losing late workers

Suppose a fixed set of slots never returns and every other slot does. For any realization of the observed labels, the event that the all-loss completion crosses is contained in the event that the all-win completion crosses. Consequently the probability of ambiguity is the probability of an upper crossing minus the probability of a lower crossing. Under iid labels, compute the two probabilities separately by counting weighted binary walks that stay below the barrier. At missing slots the weight goes entirely to the prescribed fill. The accompanying calculation uses exact rational arithmetic.

There is also a positional guarantee. Move a missing slot earlier, from $j$ to $i<j$, while carrying the observed bit $x$ from $i$ to $j$. All other bits and holes stay fixed. In the optimistic completion, the ordered pair changes from $(x,1)$ to $(1,x)$, so every prefix has at least as many wins. In the pessimistic completion it changes from $(x,0)$ to $(0,x)$, so every prefix has at most as many wins. Every previously ambiguous realization remains ambiguous. With exchangeable labels the coupling preserves the distribution of the observed labels, so earlier holes weakly increase the probability of ambiguity. For a fixed number of missing slots, the first slots are worst and the last slots are best. The argument applies to any prespecified ordered prefix-count boundaries.

With 128 iid fair labels and threshold 20, eight missing slots produce very different results depending on their location.

| Zero-based missing slots | Probability of ambiguity |
| --- | ---: |
| First eight | 99.9845634% |
| Every sixteenth starting at zero | 8.0507586% |
| Last eight | 0.0638356% |

One missing slot at position zero leaves 4.0633709% of runs ambiguous. Slot 127 has zero influence here, since $h(128)=h(127)+1$ and the final observation cannot create a crossing after all earlier prefixes miss. The probabilities apply to fixed missing slots independent of the labels. The pathwise three-way decision also works with label-dependent delays, missingness and arbitrary label dependence.

## Reproduce

From the study root with Python 3.10 or later:

```sh
python -m unittest dual.test_gate dual.test_outages -v
python dual/check_packed.py
python dual/outages.py
python dual/experiment.py --out dual/results.json
python dual/native/run.py --out dual/native/results.json
```

The first suite enumerates every completion of 15,309 ternary states and checks both decisive-slot sets and the minimum required wins. The second enumerates 218 nontrivial missing-slot masks and checks the probability calculation and the swap inequality. A separate script checks the independently implemented packed and sparse monitors on all the same 15,309 states.

The simulator fixes 128 independent logical labels, queues them FIFO, and runs every submitted job even after a hypothetical decision. At 32 workers it tests four success probabilities with wins fast, losses fast, or independent service. Each service time uses a quick band of 1,000–1,999 simulated milliseconds or a slow band of 4,000–4,999. Independent service chooses the quick band with probability equal to the label probability. Additional controls cover one worker, simultaneous arrivals, full concurrency, and a permanently occupied first worker. All methods see the same observed labels and timestamps in each run. Cases reuse the seed to pair logical runs, so results across regimes should not be pooled. Simulation time measures availability of a decision. No jobs are cancelled in the replay.

For each prefix the direct offline oracle sorts its observed wins and losses by time. Its first positive evidence arrives with its $h(k)$-th win. The proof of its impossibility arrives with its $k-h(k)+1$-th loss, or at time zero if the prefix can never cross. The first positive certificate over all prefixes or the last impossibility certificate over all prefixes settles the run. The code checks every online decision and timestamp against these order statistics.

Comparators include awaiting all results, positive-only with a final full check, a contiguous launch-order reducer with early impossibility, coarse counters, and full rescans at every eighth report or every wall-clock second. The coarse counters track per-bin observed wins and losses. For their conservative lower trajectory all known wins move to the end of their bin and unknowns lose. For their upper trajectory all possible wins move to the front. Five bins end at logical positions 8, 16, 32, 64 and 128. At all-done the coarse controls check the original exact rule. The periodic rescan results use the first eligible report or clock tick at or after the exact crossing, capped at all-done. These are service-clock comparisons with ideal instantaneous computation.

Each JSON case gives resolution rates, Wilson 95% frequency intervals, medians and 90th percentiles conditional on resolution, and baseline/dual ratios limited to jointly resolved runs. It includes separate tables for final YES and NO, with hindsight truth known even if a job went missing. A job that never reports can make a comparator remain unresolved indefinitely.

## Ten million delivered reports

The native harness uses a 32-slot block per segment-tree leaf, with a sum and maximum prefix sum in each node. After a first-time terminal outcome, just one of the two extremes changes. The monitor rescans its block and updates one path to the root. The positive and negative decisions take $O(32+\log(n/32))$ work per delivery while unresolved. The other three reducers use the same input validation and finite crossing target. The contiguous reducer processes each slot once at the frontier and checks the largest possible future capital after the frontier. The five-bin reducer checks five count ranges and scans once at the end if still undecided. The hybrid also advances the contiguous frontier on each delivery and accepts the earliest certificate from either method. Its components share one identity buffer. Every method keeps accepting and validating inputs after a terminal answer.

On a single x86-64 Linux host, we compiled C++17 with g++ 14.2.0 and `-O3 -DNDEBUG`. The exact barrier increments were prepared by the original Python integer routine. The four methods each consumed **all ten million** distinct logical reports in each of three fresh processes. All runs used the following deterministic stream.

- Slot $j$ on arrival number $t$, counting from zero, is $(\lfloor n/3\rfloor+t s)\bmod n$. The stride is 2654435761 modulo $n$, advanced if necessary until coprime to $n$.
- Odd slots win and even slots lose. No prefix reaches threshold 20.
- The indexed reducer certified NO at delivery 7,381,444, the contiguous and hybrid reducers at 9,999,999, and the five-bin reducer at 10,000,000. This counts reports needed for a decision, with all ten million still delivered and checked.
- Median measured rates for indexed, contiguous and five-bin were 292,276, 4,236,780 and 1,857,570 reports per wall second respectively. The shared machine exhibited substantial contention. Median process CPU times were 4.965, 0.289 and 0.814 seconds respectively for all ten million reports. Three subsequent hybrid runs with the same barrier and inputs took 0.610, 1.333 and 0.589 process CPU seconds. Their median wall time was 0.743 seconds. The hybrid timings and the original nine trials were collected under different host loads.
- The indexed representation used 26,777,216 bytes of reducer buffers plus a 10,000,000-byte common barrier input. The JSON lists per-trial peak RSS and separates compilation, barrier export, initialization and ingestion. Native timing excludes barrier file loading and validation, transport, job execution, persistence and recovery.

The native differential check compares every indexed answer against a fresh exact scan for 66,560 small arrivals. It checks that the two constituent policies give only correct conclusive answers, that the hybrid agrees with whichever constituent settles first, and that every method reproduces the full-stream answer. The large measurement is a deterministic CPU benchmark of a single process.
