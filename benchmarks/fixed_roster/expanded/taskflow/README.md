# Does the fastest subset predict the whole run?

For each of 36 model–condition–run combinations, the question is whether strictly more than 350 of the 700 recorded tasks resolved. We ask the same question of the shortest 31 selected attempts, with a threshold of 16. This subset is available first only in a simultaneous-launch replay that treats each logged elapsed duration as its service time. The recorded finish-time analysis instead orders jobs by their UTC completion timestamps.

| Prompt condition | Fastest 31 resolved | All 700 resolved, pooled | Wrong majority, fastest 31 | Wrong majority, first 31 recorded finishes | Resolved in fastest / slowest duration deciles |
|---|---:|---:|---:|---:|---:|
| Single | 300/372 | 4,424/8,400 | 5/12 | 4/12 | 76.3% / 44.4% |
| Split | 268/372 | 4,175/8,400 | 6/12 | 4/12 | 71.3% / 41.0% |
| Split+QA | 271/372 | 4,229/8,400 | 7/12 | 4/12 | 70.1% / 40.7% |

The initial analysis used Single. Applying the same rule to the additional conditions produces 13 wrong majority calls in 24 panels. Twelve premature YES calls occurred and one premature NO. In Gemini Split+QA run 1, 15 of the shortest 31 attempts resolved, while 383 of 700 resolved overall. For a uniformly picked success and failure from the same panel, the success was more likely to be shorter in each of the 36 panels. The median panel probability was 60.6%, counting ties as half.

### Comparing attempts on the same task

We matched the three repetitions within each model, task and prompt condition, then compared every pair whose recorded outcomes differed. In Single the successful attempt took less time in 399 of 806 pairs (49.5%). The corresponding counts were 537 of 1,128 (47.6%) in Split and 543 of 1,146 (47.4%) in Split+QA. No pair had equal duration. Each discordant three-run group contributes two pairs. The pairs share executions, tasks recur across all 36 panels, and each group conditions on varying outcomes. This is a descriptive check of one proposed explanation. It does not identify a causal effect of completion time.

### What was reused

In all twelve model/run comparisons, 445 of 700 rows have the same binary score, completion timestamp and elapsed duration between Split and Split+QA. The source confirms reuse of the original Split run for these 445 tasks. Among the other 255 tasks in each Split+QA batch, the fastest-31 majority reverses 2/12 times. Across those batches, 284/372 of the shortest 31 resolve (76.3%), versus 1,716/3,060 overall (56.1%). This subgroup has a different 255-task majority estimand. The release has 25,200 condition rows and 5,340 known reused rows. The two additional conditions are repeated measurements on the same 700 tasks. They do not represent prospective deployments or 24 independent populations.

### Reproduce

Run from this directory using Python 3.12 with PyArrow (tested with 26.0.1), an internet connection, and over 6.3 GB of scratch space for the source files.

```sh
python -m pip install pyarrow
python extract.py /path/to/cache /path/to/projections
python analyze.py /path/to/projections rerun.json
```

The manifest pins all 36 SHA-256 LFS hashes at revision `a5ec6ad8428715a689ee62cf7cef82334773c958`. The release totals 6,266,767,935 bytes. The extractor checks each shard hash and the common sorted list of 700 original task IDs. It emits stable ID ranks, UTC finish times, elapsed seconds, and the published binary score. The sorted ID list digest is `e0d3cba56ce245455413f247c3b55b40d16ef3c1e794c7249056de8c4fbe61eb`. The first twelve CSVs reproduce the previous archived projections byte for byte. `projection_receipt.json` lists per-file projection hashes and source status counts. `duration_results.json` contains all per-panel and per-decile counts, paired comparisons, and overlap checks.

The upstream dataset contains one selected attempt per task under a bounded retry policy. Its duration excludes other attempts. We use the published score, which is true precisely when the selected reward equals 1. The source has 54 null rewards mapped to false across the 36 panels. A sensitivity check assigning YES to all missing rewards still gives the same 36 final majority verdicts. A runtime waiting for a vote must define its own missing-outcome semantics.

[Dataset and source card, pinned revision](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/blob/a5ec6ad8428715a689ee62cf7cef82334773c958/README.md) · [Original TaskFlow study](https://arxiv.org/abs/2610.09633)
