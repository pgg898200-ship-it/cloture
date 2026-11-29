# Job completion order on seven production supercomputers

We replayed 1,678,464 unique jobs in 13,113 disjoint 128-slot panels. The two endpoint definitions use the same jobs. A slot is one scheduler job. The source documents real job sequencing and recorded terminal status. It contains no agent recommendations, voting populations, or live interventions.

## Sources and eligibility

We took all eight named real-machine SWF files from [the pinned RLScheduler data directory](https://github.com/DIR-LAB/deep-batch-scheduler/tree/cd433e3d62a01705f255bd48cb55b393862800e7/data). The Lublin generator outputs are synthetic and excluded. RLScheduler mirrors the Parallel Workloads Archive. The derived outputs here contain aggregate results and small deidentified, relative-time views. Each source file's SHA-256 is pinned in `source-sha256.json`. Cite Di Zhang, Dong Dai, Youbiao He, Forrest Sheng Bao and Bing Xie, *RLScheduler*, SC20, and the original trace providers below. [Code DOI](https://doi.org/10.5281/zenodo.4009286) · [Archive format](https://hpc-job-scheduling-repo.github.io/workloads/)

| Machine | Source acknowledgement from trace header | Raw records | Included jobs | Panels |
|---|---|---:|---:|---:|
| ANL Intrepid | Narayan Desai and Susan Coghlan, ANL | 68,936 | 0 | 0 |
| CEA Curie | Joseph Emeras, CEA/CNRS | 312,826 | 295,424 | 2,308 |
| Cornell SP2 | Dan Dwyer and Steve Hotovy, Cornell Theory Center | 77,222 | 77,184 | 603 |
| HPC2N Seth | Ake Sandgren, HPC2N | 202,871 | 201,984 | 1,578 |
| PIK iDataPlex | Ciaron Linstead, Potsdam Institute for Climate Impact Research | 742,965 | 717,440 | 5,605 |
| RIKEN RICC | Motoyoshi Kurokawa, RIKEN ACCC | 99,999 | 99,968 | 781 |
| SDSC Blue Horizon | Travis Earheart and Nancy Wilkins-Diehr, SDSC | 243,306 | 232,448 | 1,816 |
| SDSC SP2 | Victor Hazlewood, SDSC | 59,715 | 54,016 | 422 |

Every recorded job ID occurs once within its source. We required an observed terminal status, nonnegative submission time and wait, and positive runtime at the archive’s one-second resolution. The mutually exclusive exclusions were 69,816 unknown statuses (including every ANL row), 30,533 unavailable or negative timing fields and 28,646 zero-runtime rows. Of the remaining 1,678,845 jobs, 381 fell in incomplete site-specific tails. The original collectors cleaned several logs. The mirror’s RICC file has 99,999 records while its header describes 447,794. These results cover only the pinned files. HPC2N has no recorded failure or cancellation among retained jobs. [Full exclusions](results/attrition.json)

A launch is submission time plus time in queue. A terminal report is launch plus runtime. A report reveals the job’s recorded state instantaneously in this replay. In each machine, we sorted launches by (launch time, job ID), then split into nonoverlapping groups of 128. Simultaneous completions reveal together. The arrival-order comparator breaks completion ties by launch slot. All time differences are in seconds. Selected logs span different machines and time periods from 1996 to 2012. Grouping consecutive starts is retrospective. It creates neither iid samples nor genuine historical policy decisions.

We use two positive labels. For the primary endpoint, status 1 means success and 0 (failure) or 5 (canceled, with positive runtime) means adverse. The complementary endpoint asks whether adverse outcomes cross the same one-sided threshold. One is not the complement of the other's crossing. Thresholds apply across all prefixes, so a panel could cross both or neither. We make no statistical coverage claim for the empirical job mix. The cancel-as-pending control retains original rows and suppresses every status-5 report, allowing either value indefinitely.

## What constitutes the same decision?

Fix `n=128` and level `T=20`. After `k` logical jobs with `w` positives, capital is `3**w / 2**k`. The final answer is YES iff some logical prefix meets level 20. Set `h(k)` to the smallest integer `w` with `3**w >= 20 * 2**k`. At a partial observation, testing the all-negative and all-positive completions gives lower and upper decisions. YES means the lower completion crosses, NO means the upper completion cannot cross, and PENDING means both outcomes remain possible.

FIFO uses exactly the same two-sided resolution on its complete contiguous prefix, so it too can finish with NO before all jobs complete. The benchmark gives it every sufficiently early negative outcome. The exact partial-order gate processes all known slots. The arrival-order comparator reassigns indices by end time and can change the final logical decision.

For a separate check, the earliest YES time for prefix k is its h(k)-th positive finish. Take the earliest such time across prefixes. The NO time for prefix k is the finish of its (k-h(k)+1)-th negative. Take the latest such time over all potentially crossing prefixes. Missing requisite outcomes have infinite finish times. The executable validates this independent formula on preselected chunk endpoints and initial/final panels of every site; the primary implementation uses monotone time search.

## Five checkpoints and a FIFO fallback

Keep counts of observed positives and negatives in bins ending at 8, 16, 32, 64 and 128. At checkpoint b, a known-positive count above or equal to h(b) certifies YES. This covers every YES forced by the bin counts alone: in a pessimistic placement, every bin's positives can all come last, so the largest surplus in that bin occurs at one of its endpoints.

To rule out YES in bin (a,b], let L(a) and L(b) be the cumulative known negative counts at its endpoints. The most favorable placement fills every unknown with a positive and puts the bin's fixed negatives at its end. Its positive count at k is min(k−L(a), b−L(b)). Subtract h(k), whose increment is always 0 or 1. This difference increases weakly until the final run of negatives, then decreases weakly. It suffices to check k = b−(L(b)−L(a)). If every bin’s best possible surplus is strictly below zero, declare NO. These extremal placements are jointly realizable for the unconstrained binary completions and within-bin permutations considered here. The auxiliary counts are sufficient for this bound; a complete FIFO fallback still requires history or buffering. The fallback can certify outcomes whose interior witness was lost by compression. The earlier of its answer and the checkpoint answer preserves every final logical answer. We calculate decision **availability times**, not counter-update throughput. [Exact bin-histogram oracle](results/sparse_oracle.json)

The five checkpoints plus FIFO match the exact primary decision time on 6,150 panels. Compared with FIFO alone, all-prefix processing advances the median paired decision by 2,188 s. Compared with the five-checkpoint fallback, the median extra gain is 2 s and the 90th percentile is 4,564 s. On the adverse endpoint the corresponding median gains are 33,136 s and 0 s. These are paired time differences. Subtracting aggregate time medians answers a different question.

## Release-time and sensitivity controls

Knowing the roster is a substantive deployment assumption. If a panel is first eligible to decide at the 128th actual launch, each policy reports at `max(last_start, decision_time)`. On success, the median paired gain drops to zero, though 5,670 panels still resolve earlier than FIFO. On adverse status it is 15,763 s. Across all panels the median peak count of simultaneously running jobs is 36 (IQR 18–64). [Release-policy comparison](results/roster_visibility.json)

Changing the start of every site's first panel by 64 eligible jobs gives 13,109 panels and a median primary gain of 2,010 s. Reversing job ID for simultaneous launch times gives 2,114 s across 13,113 panels. These controls reuse jobs. The alternative endpoint and these controls do not increase the distinct-job denominator. [Roster sensitivities](results/sensitivity.json)

The uniform checkpoint sweep compares one to 128 bins on exactly the same panels and final tests. Each policy includes the FIFO fallback. The 128-bin version preserves every within-bin identity and must match the exact timestamp. [Complete sweep](results/checkpoint_sweep.json)

## Reproduce

From this directory with Python 3.10+ and NumPy:

```sh
git clone https://github.com/DIR-LAB/deep-batch-scheduler.git /tmp/hpc-source
git -C /tmp/hpc-source checkout cd433e3d62a01705f255bd48cb55b393862800e7
python analyze_hpc.py --data /tmp/hpc-source/data --out results
python check_sparse.py > results/sparse_oracle.json
python sensitivity.py --data /tmp/hpc-source/data > results/sensitivity.json
python roster_visibility.py results/panels.csv.gz > results/roster_visibility.json
python checkpoint_sweep.py --data /tmp/hpc-source/data --panel-results results/panels.csv.gz > results/checkpoint_sweep.json
```

`panels.csv.gz` contains both outcomes for every primary 128-slot roster. `examples.json` selects, for each site and resolved YES/NO group with a positive gain, the example nearest its own median positive gain (lowest index breaks ties). Inside each sample, events are [relative launch seconds, relative finish seconds, success bit], ordered by launch slot. These examples illustrate the mechanism. Only the all-panel tables estimate its descriptive frequency.

### SDSC SP2 source notice

The following notice appears in the SDSC SP2 trace and is preserved for its derived examples. The JOBLOG data is Copyright 2000 The Regents of the University of California All Rights Reserved. Permission to use, copy, modify and distribute any part of the JOBLOG data for educational, research and non-profit purposes, without fee, and without a written agreement is hereby granted, provided that this copyright notice is preserved in all copies and all works based on use or analysis of this data is properly referenced in any written or electronic publication. The Job Trace Repository was brought to you by the HPC Systems group of the San Diego Supercomputer Center, the leading-edge site of the National Partnership for Advanced Computational Infrastructure. Original repository: http://joblog.npaci.edu/.
