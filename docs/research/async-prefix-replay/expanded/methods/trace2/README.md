# Five million recorded LLM service requests

Wang et al. released 110 days of Microsoft Azure ChatGPT and GPT-4 service records. This replay uses the full, failure-inclusive third CSV from BurstGPT v2.0. Its SHA-256 is 2299986a07388aa303ec2c41d1131e756db650a39ed6ef9dfe7cc3d7f9a43b8f. The source authors document zero response tokens as their indicator of a failed request. The first endpoint asks whether a request returned any tokens. The second exchanges success and failure to ask about empty responses. Neither endpoint measures answer correctness. [Source release](https://github.com/HPMLL/BurstGPT/releases/tag/v2.0) · [Wang et al., KDD 2025](https://doi.org/10.1145/3711896.3737413)

The dataset has four pools, one per model and log type. Within each pool, retain original row order (nondecreasing submission time) and partition every 128 consecutive submissions into one panel; retain the four final shorter panels. These are analytic groups formed after collection. Replay the complete records with their original clocks. Assume a terminal observation becomes available at submission time plus elapsed time to the final response. Source times have whole-second resolution. Observe all completions with equal timestamps together. The completion-order comparator breaks ties using original slot order. Trials with zero measured duration remain in all analyses. Peak concurrency uses half-open intervals, so a zero-duration observation occupies no measurable interval. Equal full records may represent repeated requests whose reported metadata happen to coincide. The main analysis includes every recorded row. No globally unique request ID exists, and an inference request is a different unit from an autonomous agent or session.

For any prefix of length k with w wins, compare 3^w with 20×2^k using integer arithmetic. A panel's final YES verdict requires at least one crossing prefix. At each reveal time, the exact YES bound treats every unknown slot as a loss, and the NO bound treats it as a win. The first time either bound determines the full fixed-order verdict is the exact decision time. The contiguous comparator can certify both YES and NO from the fully revealed initial prefix. The five-bin hybrid adds the strongest lower and upper bounds computable from counts in consecutive bins ending at slots 8, 16, 32, 64 and the last slot. It may instead use the contiguous comparator, whichever certifies first. Inside each bin, moving unknown/win slots before known losses maximizes attainable prefix capital. Placing known wins last minimizes it. The barrier comparator waits for the final report. All comparisons use the same ultimately observed full-order verdict.

The predeclared-roster replay assumes the next fixed number of submissions can be treated as the panel's roster before they all arrive. This is a counterfactual on public traffic. A second comparison requires every method to wait until the last submission before deciding. It uses max(decision time, last submission time) for each method. Times are descriptive; these post hoc panels provide no prospective significance or type-I-error estimate. Correlated traffic, users and repeated requests across panels prevent interpreting panel counts as independent statistical units.

## Reproduction

Python 3.11+, NumPy and pandas are required. From this directory:

```sh
python replay_burst.py --output results
python burst_compare.py --output results
```

The first command fetches the source CSV if a local copy is absent and verifies the pinned hash. An existing download can be supplied via `--input PATH`. Peak disk use includes the 232 MB input and about 54 MB of temporary numeric records.

- `burst_panels.csv.gz` contains one row per primary panel and endpoint. Decision clocks are seconds relative to that panel's first submission. Every row links to the source through its pool and zero-based slot_start offset. Terminal clocks and positive outcomes are complete.
- `burst_comparisons.csv` compares each alternative against the exact rule by endpoint, roster assumption, observed verdict and model/log-type pool.
- `burst_summary.csv` includes size 32, 128 and 512 and offset zero or half a panel. Offset runs keep their short leading and trailing panels. Reversing tied start orders and suppressing identical full source rows are separate 128-slot sensitivities. These analyses reuse the same observations.
- `burst_examples.json` contains anonymous launch times, finish times and binary outcomes for actual illustrative panels. Their selection is specified in code. `burst_receipt.json` records source counts and clock-resolution diagnostics.

The upstream data and license notices remain available in the BurstGPT release. This directory distributes summary measurements and reproduction code.
