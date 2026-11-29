# What changes as the worker pool grows?

[Download the standalone article, *When fast workers get extra votes*](https://raw.githubusercontent.com/pgg898200-ship-it/cloture/research/fixed-roster-replay/benchmarks/fixed_roster/expanded/When-fast-workers-get-extra-votes.html). Open the downloaded HTML file in a browser to read it offline and use its interactive figures. [View the article file on GitHub](When-fast-workers-get-extra-votes.html)

The shortest 31 jobs gave the wrong full-batch majority on 13 of 24 additional SWE-TaskFlow panels. Counting confirmed votes inside a **uniformly sampled** prefix lets the collector decide before every member of that prefix has finished, with a 1% error budget per fixed roster. Both rules use the same test and the same exact-quorum fallback.

![Time, launches and committed service saved as worker capacity changes](slots.svg)

At 32 workers, the partial-prefix rule saved **5.75% of simulated elapsed time and 6.09% of launches** across 2,400 schedules in the two additional conditions. Both rules agreed with the final majority on every one of these schedules. At 128 workers elapsed time fell 14.10%. At one worker both rules stop together. At 700 workers every job starts, leaving zero launch savings. These are paired replays of selected-attempt durations on a fixed task set. A live provider may change service times under load. [Capacity table](dispatch/RESULTS.md) · [Machine-readable curve](dispatch/capacity_curve.csv)

The full release covers four models, three repetitions, three conditions and the same 700 tasks. The core comparison uses 100 random orders per panel at ten capacities, or 36,000 schedules. Split+QA reuses 445 of 700 runs in each corresponding Split batch. Across the full 36 panels the shortest 31 jobs reversed 18 majority verdicts. Within the same task/model/condition, successes were shorter in 47–50% of repeated-attempt pairs with different outcomes. [Timing analysis](taskflow/README.md) · [Source manifest](taskflow/manifest.json)

We also tried giving the collector outcomes from a previous run on the same tasks. Using previous success and failure as two strata made the 32-worker replay slower than the collector that ignored prior labels. An exploratory residual test, designed after that result, saved time with the aligned hints and lost time with shuffled hints. All policies were replayed on these same 24 additional panels. [Transfer results and proof](prediction/README.md) · [Design and controls](prediction/design.md) · [Strata results](prediction/results.json) · [Exploratory residual results](prediction/residual_results.json)

### Reproduce from this directory

Python 3.12, PyArrow and NumPy are required. The source download verifies 36 SHA-256 hashes and needs approximately 6.3 GB of free space plus space for outputs. The archive contains the original tasks, so download it from the authors using the extractor. The replay writes the 108,000 per-policy measurements locally.

```sh
python -m pip install numpy==2.3.5 pyarrow==26.0.1
python -m unittest discover -s .. -p 'test_*.py'
python taskflow/extract.py cache/parquet cache/rows
python taskflow/analyze.py cache/rows duration-rerun.json
python dispatch/check_simulator.py
python dispatch/simulate.py cache/rows --output replay-output
python dispatch/interpret.py replay-output
python dispatch/check_results.py cache/rows --output replay-output
python prediction/replay.py cache/rows > strata-rerun.json
python prediction/residual.py cache/rows > residual-rerun.json
```

The verification command checks all scenario keys, tests boundary-capacity controls, reproduces the original 32-worker aggregate and independently replays 108 panel/capacity combinations. The replay assumes each task has a fixed binary outcome and authenticated identity. It measures the time to a decision, and the number and service durations of launched jobs. [Scheduling protocol](dispatch/protocol.md) · [Pinned source card](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/blob/a5ec6ad8428715a689ee62cf7cef82334773c958/README.md)
