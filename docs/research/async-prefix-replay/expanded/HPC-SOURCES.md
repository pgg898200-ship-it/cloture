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

Every recorded job ID occurs once within its source. We required an observed terminal status, nonnegative submission time and wait, and positive runtime at the archive’s one-second resolution. The mutually exclusive exclusions were 69,816 unknown statuses (including every ANL row), 30,533 unavailable or negative timing fields and 28,646 zero-runtime rows. Of the remaining 1,678,845 jobs, 381 fell in incomplete site-specific tails. The original collectors cleaned several logs. The mirror’s RICC file has 99,999 records while its header describes 447,794. These results cover only the pinned files. HPC2N has no recorded failure or cancellation among retained jobs. 

A launch is submission time plus time in queue. A terminal report is launch plus runtime. A report reveals the job’s recorded state instantaneously in this replay. In each machine, we sorted launches by (launch time, job ID), then split into nonoverlapping groups of 128. Simultaneous completions reveal together. The arrival-order comparator breaks completion ties by launch slot. All time differences are in seconds. Selected logs span different machines and time periods from 1996 to 2012. Grouping consecutive starts is retrospective. It creates neither iid samples nor genuine historical policy decisions.

### SDSC SP2 source notice

The following notice appears in the SDSC SP2 trace and is preserved for its derived examples. The JOBLOG data is Copyright 2000 The Regents of the University of California All Rights Reserved. Permission to use, copy, modify and distribute any part of the JOBLOG data for educational, research and non-profit purposes, without fee, and without a written agreement is hereby granted, provided that this copyright notice is preserved in all copies and all works based on use or analysis of this data is properly referenced in any written or electronic publication. The Job Trace Repository was brought to you by the HPC Systems group of the San Diego Supercomputer Center, the leading-edge site of the National Partnership for Advanced Computational Infrastructure. Original repository: http://joblog.npaci.edu/.
