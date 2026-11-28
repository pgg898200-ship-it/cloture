# Reproduce the timing comparison

Run from the package root with Python 3.10 or newer. The scripts use the standard library.

```sh
python bench/replay.py --out bench/replay.json
python bench/throughput.py --out bench/throughput.json
```

## Simulation

Each run preassigns 128 independent Bernoulli labels to a FIFO queue. The next job starts when a worker frees up. Every method replays the same completions through the end of the queue. Each row uses 1,000 runs. Rows reuse the seed so their input sequences are paired. Counts across rows should not be pooled.

- In the fast-wins condition, wins take 1,000–1,999 simulated milliseconds and losses take 4,000–4,999. Each job draws independent uniform integer jitter.
- In the independent condition, another Bernoulli draw selects the service band. Its win probability equals the label probability, preserving the marginal service distribution.
- The missing-response case uses independent service and leaves the first worker occupied forever. The other workers finish all their assigned jobs.
- Same-time reports are processed by increasing slot ID. The score multiplies by 1.5 on a win and 0.5 on a loss. The threshold is 20. Crossing refers to any prefix.
- The arrival method scores the next available result. The contiguous method waits for every earlier logical ID. The envelope uses `PrefixGate.observe` on each arriving terminal result until it certifies. A separate offline oracle constructs each prefix's sorted list of win arrival times, takes the required order statistic, and returns the earliest time over all prefixes. Each replay asserts equality of the implementation's first certificate time and the oracle.
- Rates include Wilson 95% intervals for single-row Monte Carlo frequencies. Timing medians use only runs that crossed. Paired ratios use runs in which both valid methods crossed. All such denominators are in the JSON.
- The exact fair-null calculation counts binary histories still below the barrier after each prefix. The full-window, fast-wins calculation counts histories with at least eight wins.

Timings in the replay are modeled service times. The experiment keeps the full schedule running after every hypothetical early stop. It measures when a decision became available. It does not measure job cost or the effects of cancellation.

## Reducer throughput

The microbenchmark registers 100,000 and one million logical jobs and replays a shuffled completion order in one Python process. Every even-numbered slot wins. With this pattern no prefix can certify and half of deliveries update the tree. The benchmark times constructor and ingestion separately. Inputs, RNG, disk I/O, service execution, and network transport are outside the timer. Each result includes the three individual measurements.

The buffered comparator applies the same exact integer boundary increments as the tree when consecutive slots become available. Its update loop is cheaper. It can spend linear time in one callback when a gap closes. This is a baseline for the cost of evaluating all compatible prefixes during a live run.

## Count-based alternatives

Run `python bench/controls.py --out bench/controls.json` from the article directory. The fixed-horizon control computes the exact fair-coin upper tail. The five-checkpoint control uses exact surviving-path counts to calibrate joint crossing probability across the prescribed prefix lengths. Each run records noncrossings and paired timing denominators. The scripts retain the original schedule after a hypothetical decision.
