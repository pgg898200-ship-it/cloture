# Recorded coding-agent runs and pull-request outcomes

Each table compares the earliest time a fixed finite test is certain to cross or certain to miss against two controls. The ordered control reads only the contiguous prefix and can already declare NO once an all-win tail cannot cross. The second control additionally tracks observed wins and losses in bins ending at the ceilings of n/16, n/8, n/4, n/2 and n. It returns whichever control settles first. All three yield the same final answer. `post_last_launch_*` clamps each decision separately to the last recorded start before measuring the difference. This removes any timing benefit due solely to deciding before every roster member has appeared.

## Terminal-Bench 2.0

The source is the [pinned Terminal-Bench trajectories extract](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories/tree/04e8940f5b6736a7ce8d22224fe2f2af74163ed2). The producer describes it as a scrape of the [Terminal-Bench leaderboard](https://www.tbench.ai/) and labels the release Apache-2.0. Each run has a binary reward. We required a recorded start and end. Of 52,104 rows, 22,598 had both. These came from 97 of the 109 agent/model pairs; mixed-coverage pairs use only their timed rows. All 22,598 retained trial IDs were unique. Two or more leaderboard submissions may be pooled under the same pair. Some groups span several dates.

The earliest complete decision beat the five-bin plus ordered control on 33 of 97 pairs and tied on 64. After waiting for the last launch, five pairs improved. The median gain in both comparisons was zero. The 445-row example in `terminal_fixture.json` maximizes the last-launch-adjusted gain across these 97 pairs. It is intentionally an extreme. Each row in the fixture gives launch seconds, finish seconds and recorded reward, sorted in launch order. For this Codex/gpt-5.1-codex-max group, all calls had launched and 420 had finished when the exact monitor settled NO, 47 min 20.362 s earlier than the two controls. The inference concerns recorded rewards, available in this reconstruction at the run end.

## SWE-TaskFlow

Source: [JetBrains Research's pinned SWE-Bench-Pro trajectory release](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/tree/a5ec6ad8428715a689ee62cf7cef82334773c958). A win is the publisher's Boolean `resolved`. There are 700 tasks in each model/condition/repeat group. We included 25,200 timed runs in all 36 groups. Stratifying by group preserves the recorded launches and outcomes. Some groups span days. The complete test crossed in one group and missed in 35. The dual monitor beat the five-bin plus ordered control in all 35 misses, and tied in the crossing. Across 36 groups the median gain was 1,711.093 seconds. Requiring the final launch first left seven earlier results and 29 ties.

## AIDev

Source: [Hao Li and colleagues' AIDev v5 release](https://huggingface.co/datasets/hao-li/AIDev/tree/b8dc67df93e7c11f6f20c84129db7232eb1ec253). We used `pull_request.parquet`, the filtered AIDev-pop subset of repositories with more than 100 stars. The source identifies software-agent involvement using mined signals and additional validation. A pull request is a unit of downstream software work. Its merge clock involves human or automated review, and a merge does not establish code correctness.

We ordered each agent label's PRs by creation time and integer PR ID. Groups are consecutive, nonoverlapping runs of 64. A win means a recorded merge within seven days (inclusive) of creation. Wins become visible at merge time. Losses become visible at seven days, including for a PR that might reopen after a close without merge. Repositories and agents can change over time, and neither their decisions nor these retrospectively grouped PRs are independent samples. Requiring a full outcome window ending before April 1, 2026 UTC excluded 22,050 of 361,296 rows. One recorded negative merge latency and 173 PRs in incomplete tails were excluded. The replay used 339,072 PRs from six agent labels in 5,298 groups.

Across these 5,298 groups the five-bin plus ordered control matched the dual median. The dual monitor finished earlier in 2,045 groups, or 1,697 after waiting for the last PR creation. Every gain was on a positive decision. All 2,282 NO decisions tied the ordered control. There is a structural reason. Every loss times out exactly seven days after its PR was opened. By the time one loss matures, every earlier PR has resolved. The latest observed loss needed to rule out a crossing therefore settles the ordered control as well. In the 3,016 YES groups, the median advantage over the hybrid control was 5,136.5 seconds, or 2,798.5 seconds after the last-creation clamp.

These are historical availability times under a declared observer. The cohorts were not assigned to competing policies, and no compute, review-time or release savings were measured.

## Reproduce

Use Python 3.11+, PyArrow and the scripts at the root of this bundle. Hugging Face's `hf` CLI can download the pinned revision. Only the selected raw tables need be downloaded. These commands write fresh outputs outside the distribution.

```sh
mkdir -p rerun

hf download yoonholee/terminalbench-trajectories --repo-type dataset --revision 04e8940f5b6736a7ce8d22224fe2f2af74163ed2 --include 'data/*.parquet' --local-dir rerun/terminal-src
python agents_followup/replay.py terminal rerun/terminal-src/data/*.parquet --output rerun/terminal --fixture rerun/terminal_fixture.json

hf download JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories --repo-type dataset --revision a5ec6ad8428715a689ee62cf7cef82334773c958 --include 'data/*/*.parquet' --local-dir rerun/taskflow-src
python agents_followup/replay.py taskflow rerun/taskflow-src/data/*/*.parquet --output rerun/taskflow

hf download hao-li/AIDev pull_request.parquet --repo-type dataset --revision b8dc67df93e7c11f6f20c84129db7232eb1ec253 --local-dir rerun/aidev-src
python agents_followup/aidev.py rerun/aidev-src/pull_request.parquet --output rerun/aidev
```

All 39 raw inputs are hash-checked before analysis. The 36 SWE-TaskFlow digests are archived in `taskflow_inputs.json`. CSV clocks and gains use seconds. Rows are cohorts. The reference sweep checks the positive and negative decision clocks for every cohort using independently computed order statistics. All replays preserve fixed observed completion times even after the hypothetical decision. Original source data and terms remain with their publishers.
