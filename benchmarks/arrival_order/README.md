# Reproduce the asynchronous voting study

The [article](../../docs/async-votes.md) reports three different measurements. The native replay counts false statistical certificates. The binary reference checks a pathwise bound in a simulated cohort. The public traces compare durations and benchmark scores. All denominators include abstentions unless explicitly restricted to reports.

## Native timing replay

From the repository root on Linux x86-64, use Python 3.10+ and obtain the official native wheel. This example uses two source trees and identical native bytes for both. The released engine is unchanged by the patch.

```sh
git worktree add --detach /tmp/cloture-arrival-stock b00b70aceea73bda11d213f2eb504cbb69ea7135
WHEEL=cloture-0.2.0-py3-none-manylinux_2_28_x86_64.whl
curl -fL "https://github.com/pgg898200-ship-it/cloture/releases/download/v0.2.0/$WHEEL" -o "/tmp/$WHEEL"
echo "c8810e13a883c884bd9484545dad7121a12311bebfd5d09f24c598620fbbbf05  /tmp/$WHEEL" | sha256sum -c
python -m zipfile -e "/tmp/$WHEEL" /tmp/cloture-arrival-wheel
export CLOTURE_LIB=/tmp/cloture-arrival-wheel/cloture/libcloture_core.so
case_dir=benchmarks/arrival_order
PYTHONPATH=/tmp/cloture-arrival-stock/python python "$case_dir/arrival_order.py" --async-replay
PYTHONPATH=python python "$case_dir/arrival_order.py" --async-replay
PYTHONPATH=python python "$case_dir/arrival_order.py" --trials 2000
PYTHONPATH=python python tests/breaker/test_async_evidence_order.py -v
```

Check [upstream](upstream-async.json), [patch](patched-async.json), and [paired sweep](sweep.json). The sweep sorts a synthetic clock, whereas the gated wrapper replay releases actual awaiting tasks. Check the winner, evidence scope, consumed samples and returned count separately. The sibling conversation's separate 200-seed replay is [here](audit_cloture.py), with [stock](cloture_stock.json) and [ordered](cloture_ordered.json) outputs. Run that script with the extracted wheel on PYTHONPATH alongside the selected wrapper to supply distribution metadata. Its archived ordered run uses the sibling's FIFO implementation. Its Python wrapper digest identifies that variant.

JavaScript tests use the matching WebAssembly build. From the repository root after building the module, run `node --test js/test.mjs`. The tested release archive is [cloture-v0.2.0-wasm32.tar.gz](https://github.com/pgg898200-ship-it/cloture/releases/download/v0.2.0/cloture-v0.2.0-wasm32.tar.gz). Extract its `cloture_core.wasm` to `site/wasm/cloture_core.wasm` (SHA-256 `12731636c643a1d63181aedca415b03655d6113d58a34dd5ea3eead5c010faaf`).

## Binary reference and independent checks

From this directory, run the following commands with Python 3.10+.

```sh
python -m unittest -v test_pessimistic
python compare_bounds.py
python scale_bound.py
```

The tests compare integer stopping thresholds with exact rational arithmetic, enumerate all partial assignments of eight ballots, and compute null crossing probabilities by dynamic programming. The hypothetical complete vote stream must satisfy the specified indexed sampling law. The checker rejects conflicting deliveries for an index. A caller supplies a separate checker per roster and round.

The [deadline replay](compare-bounds.json) uses a deadline of one, one simulated jitter unit and fully launched panels. The finite tally and the statistical methods answer different questions. The every-prefix comparator uses the same bets as the checkpoint methods. The [scale replay](scale.json) includes five raw times. Construction, remote inference and transport are outside the timer.

The all-prefix investigation combined a companion team’s prefix-maximum tree, the delayed-vote team’s mixture bound, and exact cutoff compilation from the sequencing team. The companion all-prefix implementation uses a different, 16-bet grid. Run `python verify_mixture_tree.py` to compare it with exact enumerations ([result](mixture-checks.json)). `python metr_mixture.py` verifies and analyzes the pinned public METR run log. Alternatively pass `--input runs.jsonl`. The [receipt](metr-mixture.json) contains timing for each model–suite group and the cheaper partial-prefix comparator. Stakes and budgets are fixed before observing outcomes. Reuse a compiled boundary across decisions with the same parameters. Rational thresholds and native floating-point thresholds can disagree at equality.

## Public traces

`python external_trace.py` downloads the pinned 20.4 MB AIME trace and verifies its digest. Alternatively supply the local JSON file. The [output](external_trace.json) includes exact match rules, tie sensitivity and expected counts under uniform within-question sampling. One blank answer counts as a miss.

`python taskflow_timing.py DIRECTORY` reads the 12 single-prompt Parquet files at [the pinned SWE-TaskFlow revision](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/tree/a5ec6ad8428715a689ee62cf7cef82334773c958/data/single_prompt). This optional extraction requires pyarrow. Only four columns are read. The [output](taskflow-timing.json) includes each model's denominators. Rankings use elapsed durations within each matched group and make no claim about concurrent service arrival times.
