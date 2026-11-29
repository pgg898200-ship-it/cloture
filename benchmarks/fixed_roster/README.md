# Counting a fixed benchmark while tasks are still running

A release gate asks whether strictly more than half of a frozen roster of tasks pass. A random permutation of the roster fixes the sample before dispatch. A prefix remains a uniform sample even when its fastest members differ systematically from its slowest members. Ties return NO. A missing receipt supplies zero confirmed votes to either side.

The scheduler keeps a fixed number of slots busy. In every prefix it counts how many passes and failures have arrived. A decision requires enough confirmed votes for a sequential test to cross its threshold even if every missing vote in that prefix opposes the proposed verdict. A verified absolute quorum anywhere in the roster provides a second, exact exit.

## Complete TaskFlow release

The expanded replay covers all 36 published batches and 36,000 schedules. The shortest 31 jobs reverse the full-roster majority in 18 of 36 batches. At 32 workers the collector saved 5.75% of simulated decision time and 6.09% of launches on the two added prompt conditions, relative to waiting for the same test's complete prefixes. At 700 workers all jobs had already started. [Results, capacity curve and reproduction](expanded/README.md)

## Matched replay

The inputs are all twelve single-prompt SWE-TaskFlow batches, four models and three runs per model. Each contains 700 fixed task outcomes and selected-attempt durations. Each policy used the same 100 random permutations per batch. With 32 slots, the result was:

| Rule | Starts | Summed simulated seconds | Wrong / 1,200 |
| --- | ---: | ---: | ---: |
| Exact quorum | 802,825 | 17,163,205 | 0 |
| Likelihood ratio, complete prefixes | 637,058 | 12,104,205 | 1 |
| Same likelihood ratio, partial prefixes | 607,252 | 11,465,698 | 1 |

The partial rule saved 4.68% of starts and 5.28% of time relative to its complete-prefix counterpart. At eight slots the reductions were 0.89% and 0.92%. Each rule stops before filling the next slot. Jobs already in flight count toward starts. Replaying selected-attempt durations freezes task outcomes and service times. It cannot capture how a live provider changes with load.

On the original 8,400 records, the shortest 31 jobs in each batch gave 300 passes in 372 attempts, compared with 4,424 in 8,400 overall. A different grouping answers a different question. Within each task and model, selecting the fastest of the three attempts yielded 1,470 passes in 2,800, very close to the overall 52.67%. Both calculations use the same records.

## Why arbitrary delays preserve the risk limit

For each side of the decision, consider a population containing the greatest number of supporters compatible with a wrong verdict. Under that boundary null, an equally weighted mixture of likelihood ratios for larger totals is a nonnegative supermartingale in random draw order. Each ratio at prefix size k and s supporters is the ratio of the corresponding hypergeometric probabilities. The five alternative totals are 51%, 55%, 65%, 80%, and 95%, rounded to distinct feasible integers. This grid was chosen during synthetic testing before the matched coding-agent replay.

An upper crossing at 100 has probability at most 1% by Ville’s inequality. At fixed k, increasing the number of supporters can only help a side cross. Thus a crossing based on confirmed supporters implies that the complete random prefix also crosses. Coupling covers null populations with fewer supporters. Exactly one verdict can be wrong for any fixed binary roster, so testing both directions at this limit controls the probability of a wrong verdict in one round. Randomizing again or choosing a new test after a timeout changes that risk.

The collector compiles integer thresholds and tracks the largest prefix surplus with two segment trees. A receipt updates all monitored prefixes that contain its position in O(log L) time for L monitored sizes. The default benchmark monitors every position. Bounded prefix sizes can be used on much larger populations. The implementation assumes independent random selection, immutable per-task results, authenticated identities and one serialized decision stream. It makes no claim about whether the benchmark answers the right release question.

The same pessimistic treatment of delayed observations has precedent in election auditing. [Delayed Stratification for Timely Risk-Limiting Audits](https://www.stat.berkeley.edu/~stark/Preprints/delayed19.pdf) · [Confidence Sequences for Sampling Without Replacement](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html)

## Reproduce

From this directory on Python 3.12, install PyArrow for source extraction. The replay and the collector use the standard library.

```sh
python -m unittest test_anytime
python -m pip install pyarrow
python extract_taskflow.py cache/parquet cache/taskflow
python paired_replay.py cache/taskflow --slots 32
python paired_replay.py cache/taskflow --slots 8
```

The extractor checks all twelve file digests. It uses the released binary resolved flag, including for eleven records with a null reward. The original trajectories remain available from their authors. [Pinned dataset and scoring](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/blob/a5ec6ad8428715a689ee62cf7cef82334773c958/README.md)
