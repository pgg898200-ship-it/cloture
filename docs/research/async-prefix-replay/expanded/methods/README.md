# Repeat the six field replays

This directory contains the source programs for the six field replays and index benchmarks. The expanded article and compact measured results are one directory above. Individual workload READMEs describe the downloadable source data and the outputs the scripts produce.

## Full data replays

Install `numpy`, `pandas` and `pyarrow` in a Python environment for all field scripts. The optional plot uses `matplotlib`. A C++17 compiler is needed for the native benchmark and independent trace recount. Online commands require network access to the named dataset services. Use a new directory such as `rerun` for generated output.

```sh
mkdir -p rerun/burst rerun/hpc
python trace2/replay_burst.py --output rerun/burst
python trace2/burst_compare.py --output rerun/burst
python expanded_v2/scripts/metr_dual.py --out rerun/metr-dual.csv

git clone https://github.com/DIR-LAB/deep-batch-scheduler.git rerun/hpc-source
git -C rerun/hpc-source checkout cd433e3d62a01705f255bd48cb55b393862800e7
python large_trace/analyze_hpc.py --data rerun/hpc-source/data --out rerun/hpc
python large_trace/roster_visibility.py rerun/hpc/panels.csv.gz > rerun/hpc/roster_visibility.json
python large_trace/checkpoint_sweep.py --data rerun/hpc-source/data --panel-results rerun/hpc/panels.csv.gz > rerun/hpc/checkpoint_sweep.json
```

The three remaining full replay commands, including exact Hugging Face revisions and filenames, are in [agents_followup/README.md](agents_followup/README.md). The [HPC documentation](large_trace/README.md) and [BurstGPT documentation](trace2/README.md) define tie rules, filtered observations and negative controls. METR uses [the pinned public records](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1/data/raw/runs.jsonl), checksum-verified automatically; use `--input FILE` to operate offline after download. Its cohort clock starts at the first launch of each model and suite, with the score treated as known at completion. The dynamic schedule remains fixed through each replay.

## Proofs, simulators and implementation benchmarks

```sh
python -m unittest discover -s engine -v
python -m unittest dual.test_gate dual.test_outages scale2.test_dual_gate scale2.test_sparse_gate -v
python expanded_v2/scripts/test_witness.py
python audit2/verdict_oracle.py
python audit2/check_kernel.py
python dual/check_packed.py
python dual/experiment.py --out rerun/simulation.json
python dual/outages.py --out rerun/outages.json
python dual/native/run.py --out rerun/native.json
python -m scale2.scale_bench --methods packed buffered sparse scan dense --out rerun/scaling.json
python -m scale2.scale_bench --size 1000000000000 --methods sparse --out rerun/trillion.json
```

The native driver compiles a local binary, times ten million actual updates, and writes its machine details and verification result. The trillion-slot Python benchmark registers a logical horizon and measures 100,000 deliveries. Elapsed times depend on the host, compiler and load. The benchmark programs use different event sequences and measure different quantities. See [dual/README.md](dual/README.md) for the simulator, native implementation, missing-data proof and differential oracle. See [scale2/README.md](scale2/README.md) for the packed and sparse structures, comparative throughput and memory. The alternative fixed-horizon count test and small exhaustive replay are in `audit/`. See [the independent checks](audit2/README.md) for C++ recounts, possible-world enumeration, the AIDev sensitivity and the correlated-outage check.
