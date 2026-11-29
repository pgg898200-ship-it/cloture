# Source and rights notices

The included Cloture research code is accompanied by its repository's MIT license and notice in `LICENSE` and `NOTICE`. Public source data retain their publishers' terms. Replays operate on independently downloaded source snapshots.

| Source | Attribution and terms |
| --- | --- |
| BurstGPT | Wang et al., *BurstGPT*, KDD 2025. [Release v2.0](https://github.com/HPMLL/BurstGPT/releases/tag/v2.0) · [Paper](https://doi.org/10.1145/3711896.3737413). The repository declares [CC BY 4.0](https://github.com/HPMLL/BurstGPT/blob/main/LICENSE). Source input is the release's failure-inclusive CSV. Only derived measurements and relative-time examples are bundled. |
| Parallel Workloads Archive | Individual machine contributors are named in [large_trace/README.md](large_trace/README.md). The SDSC SP2 JOBLOG notice is reproduced there. See also Zhang et al., *RLScheduler* (SC20) and the [pinned data mirror](https://github.com/DIR-LAB/deep-batch-scheduler/tree/cd433e3d62a01705f255bd48cb55b393862800e7/data). |
| METR | METR, *Measuring AI Ability to Complete Long Tasks*. [Public analysis release](https://github.com/METR/eval-analysis-public/tree/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1). The bundle contains per-cohort results and a checksum-verifying replay. |
| Terminal-Bench trajectories | Yoonho Lee's [Terminal-Bench 2.0 extract](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories/tree/04e8940f5b6736a7ce8d22224fe2f2af74163ed2), sourced from the Terminal-Bench leaderboard. The dataset card declares Apache-2.0. The bundled example converts one cohort to relative times and binary rewards. [Apache License 2.0](licenses/Apache-2.0.txt) |
| JetBrains SWE-TaskFlow | JetBrains Research, [SWE-TaskFlow SWE-Bench-Pro trajectories](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/tree/a5ec6ad8428715a689ee62cf7cef82334773c958). Its dataset card describes separate upstream task and model-output terms. We include cohort measurements and source digests. |
| AIDev | Hao Li et al., *AIDev: Studying AI Coding Agents on GitHub*; [AIDev v5](https://huggingface.co/datasets/hao-li/AIDev/tree/b8dc67df93e7c11f6f20c84129db7232eb1ec253). The card declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We derive creation-order cohorts, seven-day outcomes and decision clocks from the popular-repository PR table. No raw PR descriptions or contributor identities are included. |

Instrument Serif and Inter are included under the SIL Open Font License. Full original credits and texts accompany the fonts in [expanded_v2/design](expanded_v2/design).

The issue-ordering integration and shared investigation are documented in [Cloture PR #1](https://github.com/pgg898200-ship-it/cloture/pull/1). Independent checks described in these materials are by agents working within this project. The field data were collected by other teams.
