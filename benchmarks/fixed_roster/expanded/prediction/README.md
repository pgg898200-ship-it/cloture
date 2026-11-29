# Can the last run predict which jobs still need to finish?

Each label says whether a task passed on the same model's first single-prompt run. The target is the strict majority of 700 tasks on a different prompt condition. The replay fixes those labels before drawing a uniform dispatch order. Dependencies among jobs' binary outcomes and arbitrary completion order are allowed. The outcomes must stay fixed when dispatch order changes.

| Policy | Starts over 2,400 schedules | Simulated seconds to decision, summed | Wrong |
|---|---:|---:|---:|
| Original five-component likelihood mixture | 1,061,941 | 26,617,382 | 0 |
| Two strata defined by prior labels | 1,203,424 | 30,457,651 | 0 |
| Two strata with shuffled labels | 1,433,084 | 37,630,434 | 0 |
| Residual test with prior labels | 931,237 | 23,053,216 | 0 |
| Residual test with shuffled labels | 1,274,961 | 32,759,061 | 3 |

The residual test saved 12.31% of starts and 13.39% of simulated time against the original test. The time reduction was positive on each of 24 panels, ranging from 3.12% to 24.36% after summing the 100 shuffles on each panel. Stratification cost 14.43% more time than the original test. Agreement between the old and new labels ranged from 81.57% to 88.57%. One label permutation per panel gives the shuffle control. The comparison reuses the same tasks and measured durations across simulation conditions and excludes any cost of generating the prior labels.

The two-stratum policy was specified before this comparison. After its results were available, we developed the residual policy and used the same panels to evaluate it. The measured improvement is exploratory. Model behavior and service times were recorded by a third party. Dispatch and stopping are simulated. An independent deployment or a prospectively held-out replication could test whether the improvement transfers.

## Why the residual certificate is valid

For one side, let y and h denote the fixed binary outcome and its earlier label, and let C be the largest favorable total under the null. For YES, C = floor(N/2). For NO, complement both the votes and the hints and take C = floor((N−1)/2). With residual r = y − h, the null implies that the total residual is at most C − sum(h). Draw a uniform rank order independently of both vectors.

Before ranked step t, let m be the remaining population size including this step. Let B be C − sum(h) minus the sum of the residuals at prior ranks. The conditional mean of the next residual given the previous ranked residuals is at most u = min(1,B/m). For a fixed stake b in [0,1] and u > −1 the nonnegative growth factor is

```
(1 − b) + b × (1 + r) / (1 + u).
```

Its conditional expectation under the null is at most one. At u = −1 only r = −1 has null support, and that observation uses a unit factor. When u < −1, or when u = −1 and r > −1, the null is impossible. A remaining size of zero never enters the formula. Each stake's product therefore defines a nonnegative supermartingale on null-supported histories. Ville's inequality bounds the probability that the average of the five preselected products ever reaches 100 by 1%. The history used in that expectation contains no future ranked identities or outcomes. A coordinator can store the permutation and use this fixed rule; choosing bets after inspecting future identities would require a separate argument.

At a given receipt time fill every missing vote with the value least favorable to the side under test. Increasing any filled-in favorable outcome raises its own factor and can only lower the later conditional upper means, so no later product can fall. The singular unit-factor case preserves this order. Thus a crossing on the partially observed vector implies a crossing on the full ranked path, including when the scheduler withholds answers based on their values. Either a deterministic quorum, a null-impossible prefix or an exact product comparison can issue. For a fixed binary outcome only one direction is wrong, so one common preselected policy gives at most 1% risk for that round. Trying several policies and accepting the first certificate requires budgeting across those policies.

Testing recorded versus actual labels using their finite-population discrepancies has a precedent in ballot-level comparison audits. [Stark, SHANGRLA](https://arxiv.org/abs/1911.10035)

## Reproduce the comparison

Run these commands from the expanded benchmark directory. The parquet extractor requires PyArrow and the prediction replay requires NumPy. The extractor verifies pinned source hashes and equality of all sorted task IDs before the replay uses row ranks as IDs.

```sh
python taskflow/extract.py cache/parquet cache/taskflow
python prediction/replay.py cache/taskflow > strata-rerun.json
python prediction/residual.py cache/taskflow > residual-rerun.json
python prediction/verify_replay.py cache/taskflow prediction/residual_results.json
python prediction/verify_strata.py
python prediction/verify_residual.py
```

The first verifier independently computes slot completion times and checks the exact integer certificate at the reported receipt and the preceding one. The other two check finite-population inversion and exact residual products separately, including adversarial disclosure masks, ties and singular remaining means. Their coverage includes 4,650 inverted cutoffs and 32,768 ordered vote/hint/boundary/threshold states. These programs test the replay and its statistical rule. They do not time a deployed coordinator.

Each residual snapshot scans all N ranked positions for each of the five stakes. The offline driver uses a binary search over receipt counts and checks candidate certificates with integer products. If a floating-point screen suggests an earlier crossing in error, the driver advances until it obtains an exact certificate. A candidate missed by the screen can delay issuance. The exact integers grow with prefix length. This reference implementation has no constant-time or logarithmic-time online update guarantee.
