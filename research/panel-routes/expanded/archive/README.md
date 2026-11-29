# MMLU-Pro five-shot archive

This fixture aligns ten published five-shot model prediction files on 12,032 English MMLU-Pro item IDs across 14 subjects. The fixed roster comprises Claude 3.5 Haiku and Sonnet, DeepSeek V2.5, Gemini 1.5 Flash and Pro, Llama 3.1 8B and 70B, GPT-4o and GPT-4o mini, and Qwen1.5-72B-Chat. It covers 11,873 distinct hashes of question text and ordered options. Each ID has equal weight in the replay, including IDs that share content. Credit Wang et al. (2024), *MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark*. [Paper](https://arxiv.org/abs/2406.01574) · [Pinned prediction archives](https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/f418b116db00b065c2aea046518d8fcf74d39872/eval_results)

The extractor uses the GPT-4o mini archive as the anchor. Each other archive must have unique IDs contained in that anchor. A vote counts when the ID, SHA-256 of the exact question and ordered options, subject, and answer key match, and the archived prediction is a valid letter for the available choices. The compact rows contain the ID, content hash, subject, key and ten votes in the declared model order. A question mark marks an unresolved slot. Of 120,320 slots, 32 records are absent, 225 differ on content, subject or key, and 2,546 have an unrecognized prediction. The analysis keeps all 2,803 unresolved slots across 2,444 items.

## Reproduction

Run these commands from this directory. The extractor uses Python's standard library. The analysis requires NumPy.

```sh
python fetch_archive.py --cache /tmp/mmlu-pro-archives
python analyze.py
```

The fixture records the pinned revision and SHA-256 digests of the ten source ZIPs. The uncompressed fixture JSON has SHA-256 `a45891e384c040dd690be8bb55f89e2d9e96eeae652a2b0c011ddd4d14fad49e`. The analysis enumerates every distinct partition of the ten voter slots for each specified route shape and averages over items and partitions. It treats each unresolved survivor as a vote that could favor a rival. The resulting coverage describes hypothetical uniform assignments of the recorded votes. The archives provide no observed concurrent dispatch, route change, or infrastructure fault, and a certified answer can disagree with the benchmark key.

The upstream GitHub repository includes an Apache-2.0 license. The benchmark dataset card declares MIT. The selected prediction ZIPs each contain one JSON file and carry no separate per-output license file. [Pinned repository license](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/f418b116db00b065c2aea046518d8fcf74d39872/LICENSE) · [Benchmark dataset card](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
