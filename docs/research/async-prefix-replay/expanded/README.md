# How many agents must finish?

If a test uses a fixed launch order, the fastest replies can be misleading. Waiting for every earlier worker is also unnecessary. Fill every missing slot with a win, then with a loss. If both histories agree on whether the threshold is ever crossed, the decision is settled. If they disagree, the evidence still permits either answer.

[Interactive article (download and open locally)](How-many-agents-must-finish.html) · [Illustrated PDF](How-many-agents-must-finish.pdf) · [Reproduce the six field replays](methods/README.md) · [Original study](../README.md)

We tested this rule on 69,977 timed, graded agent runs, 339,072 agent-attributed pull requests, 1,678,464 unique scheduler jobs and 5,344,021 LLM service request rows. These are four different units across six datasets. Each field comparison holds the schedule fixed and preserves the launch-order verdict.

| Comparison on 13,113 scheduler panels | Exact decision earlier | Median time gained | 90th percentile |
| --- | ---: | ---: | ---: |
| Ordered buffer, roster fixed in advance | 9,617 | 36 min 28 s | 26 h 32 min |
| Five bins plus ordered buffer, roster fixed in advance | 6,963 | 2 s | 76 min |
| Ordered buffer, decision held to final launch | 5,670 | 0 s | 22 h 59 min |
| Five bins plus ordered buffer, decision held to final launch | 1,944 | 0 s | 104 s |

![Fraction of scheduler panels gaining at least a specified amount of time, with preassigned rosters and after final launch.](hpc-roster-wait.png)

For 128 independent fair labels, losing the first eight replies leaves 99.985% of panels ambiguous. Losing the last eight leaves 0.064% ambiguous. The result comes from exact dynamic programming. A swap argument explains the ordering for exchangeable labels and fixed missing positions. The article distinguishes the synthetic probability from empirical timing.

The reference implementation returns a verdict and a minimum-cardinality witness consisting of observed win or loss slot IDs. The outage program reproduces all three verdict probabilities for several loss locations and win probabilities.

```sh
python test_witness.py
python outages.py --out outages-recomputed.json
```

The [field figure data](figure-data.json), [outage probabilities](outages.json), [independent clock reconciliation](trace_crosscheck.json), [within-repository PR control](aidev_review.json), [cohort definitions and source credits](SOURCE-NOTICES.md), and [original workload acknowledgments](HPC-SOURCES.md) accompany the article. The field replays measure when an observer could have known the result. Operational latency, cancellation and cost require a live study.
