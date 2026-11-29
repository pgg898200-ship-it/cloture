# How much does an out-of-order collector save?

The two held-out prompt regimes contain 24 panels of 700 recorded coding-agent jobs. At 32 workers, counting confirmed votes before every sampled job had finished saved **5.75% of simulated time and 6.09% of launches** against the identical test waiting for complete prefixes. It stopped earlier in 2,100 of 2,400 paired replays and tied in 300. The Monte Carlo standard error of the time-saving estimate was 0.12 percentage points on this frozen task set. Committed full task durations fell by 5.44%. Against the error-free deterministic counter, elapsed time fell by 36.38%. The randomized rule made 0 wrong decisions in these 2,400 replays, versus 0 for exact counting.

## Worker capacity on the two held-out regimes

Each row uses the same 2,400 panel–seed pairs. Savings are one minus the ratio of sums for partial versus complete prefix. The paired median instead treats each paired run equally. Time is the elapsed time through the decision. Committed service is the entire recorded duration of every launched task. Consumed service sums active worker time up to the decision, assuming instantaneous cancellation. The error columns count recorded disagreements with each panel's complete majority.

| Workers | Time saved | Median time saved | Fewer launches | Committed service saved | Consumed service saved | Wrong partial/complete |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/0 |
| 2 | 0.02% | 0.00% | 0.03% | 0.02% | 0.02% | 0/0 |
| 4 | 0.18% | 0.00% | 0.22% | 0.19% | 0.18% | 0/0 |
| 8 | 0.77% | 0.03% | 0.87% | 0.75% | 0.77% | 0/0 |
| 16 | 2.32% | 1.52% | 2.58% | 2.26% | 2.32% | 0/0 |
| 32 | 5.75% | 4.88% | 6.09% | 5.44% | 5.75% | 0/0 |
| 64 | 11.35% | 11.10% | 11.03% | 10.32% | 11.31% | 0/0 |
| 128 | 14.10% | 12.95% | 9.19% | 9.69% | 13.49% | 0/0 |
| 256 | 8.17% | 1.36% | 0.56% | 0.92% | 5.48% | 0/0 |
| 700 | 0.02% | 0.00% | 0.00% | 0.00% | 0.01% | 0/0 |

At 32 workers the held-out panel averages ranged from 2.50% (qa_tfas_optimized_sol/luna-run3) to 11.77% (qa_tfas_optimized_sol/terra-run1). All 24 held-out panels saved time. The median of the 24 panel time savings was 7.10%. Removing one model at a time gives aggregate time savings from 5.03% to 7.40%. Across all ten capacities, 0 distinct held-out panel–seed pairs ever yielded a wrong partial verdict. Reusing orders across capacities can repeat the same anomalous draw. These counts measure permutation variability on this fixed corpus.

## Accuracy and saturation

With one worker, completion order equals dispatch order and both randomized rules stop together. With 700 workers every job starts at time zero, so earlier completion saves zero launches and zero committed service. A deliberately constructed minority-heavy prefix in checks.json shows partial certification issuing the wrong verdict at arrival 12 while the complete and exact rules return the correct verdict at arrival 66. The per-round 1% risk guarantee averages over uniform draws for a frozen roster. Each draw carries an error risk, which accumulates with repeated deployments.

The simulator retains selected-attempt service times and task verdicts from the public TaskFlow records. Reruns model scheduler changes without queue overhead, worker interference, original retries or cancellation overhead. All 36 panels use the same 700 source tasks. The held-out evaluation applies to prompt regimes on this task set. Time and service in this table are simulations, distinct from measured deployment latency or a billing record.
