# Same questions, different panels

All 588 English MMLU-ProX-Lite source IDs occur in the 12,032-row MMLU-Pro archive. For 509, the question text, ordered answer choices, subject and answer key match exactly. On these items, the probability of certifying an answer under uniformly assigned routes differs substantially between the panels.

| Matched questions | Route sizes | MMLU-ProX-Lite coverage | Archive coverage |
|---|---|---:|---:|
| All 509 | 4+4+2 | 75.83% | 25.15% |
| All 509 | 4+3+3 | 79.71% | 32.35% |
| 405 with every ballot resolved in both panels | 4+4+2 | 77.04% | 31.60% |
| 405 with every ballot resolved in both panels | 4+3+3 | 80.79% | 39.80% |

For each shape, the denominator counts every matched question and every distinct partition of its ten named voters into routes of those sizes. There are 1,575 partitions for 4+4+2 and 2,100 for 4+3+3. An assignment certifies when an answer retains a strict plurality for every replacement of one entire route and every completion of unresolved votes on surviving routes. The resulting percentage describes a hypothetical uniform assignment. The two panels used different model rosters, evaluation configurations, answer processing and collection times. Holding question content fixed preserves a large gap. The data do not isolate a causal effect of model generation or protocol.

The 79 exclusions consist of 77 question or ordered-option mismatches and two additional answer-key differences. All subjects match. The two answer keys differ even though the text and options match for those two items. The matched archive panel has 106 unresolved slots on 98 items. The matched Lite panel has 22 on 18 items. The IDs for every exclusion appear in `results.json`.

## Reproduction

From this directory, run `python compare.py` with NumPy installed to repeat the join and run the archive's exhaustive `summarize` on both panels. Run `python compare.py --fetch` to reconstruct the compact English hash file from the 14 pinned Claude Haiku English subject logs. Every source byte digest is checked against the multilingual manifest. One source model suffices because the multilingual extractor checks equality of all ten document hashes per language and item.

The archive hash uses SHA-256 of compact UTF-8 JSON containing the question string and ordered option array, with non-ASCII characters left literal. Applying the same hash to the English logs removes only trailing null placeholders in the ten option slots. Text, whitespace, case, option order and Unicode characters retain their original form. The script verifies the original source ID and upstream document hash against the multilingual fixture. [English logs](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/tree/691773a72b353486961d40e99a6c5cbe31c89c43/claude-haiku-5-5) · [MMLU-Pro archive](https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/f418b116db00b065c2aea046518d8fcf74d39872/eval_results)
