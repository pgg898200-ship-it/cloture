# Replay evidence

## MMLU-ProX-Lite model votes

3ae3ae published one temperature-1.0 evaluation of each model on a multilingual benchmark. The vote matrix uses every English question in the release. Its 588 rows cover 14 subjects. Each row contains the ten extracted answers and the gold letter. The 35 extraction failures remain encoded as `[invalid]`. These are individually recorded model answers to the same problem. The experiment did not launch simultaneous agents. The released sample logs and token CSV supply no per-call duration. Model settings and reasoning budgets vary. [Evaluation dataset](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/tree/691773a72b353486961d40e99a6c5cbe31c89c43) · [MMLU-ProX, Xuan et al., 2025](https://arxiv.org/abs/2503.10497)

`python fetch_votes.py votes.json` downloads all 140 English sample files from revision `691773a72b353486961d40e99a6c5cbe31c89c43`. The extractor checks document hash and gold-label agreement across all ten models, complete coverage, and the recorded score for each extracted answer. The fixture records the source-file digests. Its SHA-256 is `5484ead84d512074f03c0ecbf69308387e34fc30a353f0cdac20aedef4a57b1a`. The release card declares MIT and attributes the questions to Xuan et al. Only answer letters, invalid-answer markers, hashes, and IDs are included. [License and provenance](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/blob/691773a72b353486961d40e99a6c5cbe31c89c43/README.md)

Two plausible failure models use different groupings. The model developer column groups Gemini and Gemma under Google. The request route column uses the gateway or service through which the evaluation sent its requests. Some requests through LLM Gateway reached different downstream providers. Neither grouping establishes which components can fail independently. [Model settings and request routing](https://github.com/3ae3ae/mmlu-prox-lite-evals#models)

| Model | Model developer | Request route |
|---|---|---|
| claude-haiku-5-5 | Anthropic | LLM Gateway |
| claude-sonnet-5-5 | Anthropic | LLM Gateway |
| deepseek-v4.1-flash-flex | DeepSeek | Neuralwatt |
| gemini-3.8-flash | Google | LLM Gateway |
| gemma-4-31b | Google | Neuralwatt |
| glm-5.3 | Z.ai | Neuralwatt |
| glm-5.3-flash-flex | Z.ai | Neuralwatt |
| gpt-6-luna | OpenAI | LLM Gateway |
| gpt-6.1-sol | OpenAI | LLM Gateway |
| qwen-3.8-27b | Qwen / Alibaba | Neuralwatt |

## Within-question timing study

SAIR Foundation released 90,000 repeated calls on equational implication problems. Each matched triple uses one question, one model and one benchmark setting. The six settings each comprise 200 problems and 25 models. The export reports per-call elapsed seconds and a judgment summary. `python timing_audit.py > timing_results.json` retrieves the pinned cells file, checks its checksum, and reproduces the aggregate without dependencies outside Python's standard library. For offline reproduction, pass `--cells path/to/cells.jsonl`. The input is approximately 40 MiB. This directory contains aggregate results and an extractor. [SAIR benchmark](https://huggingface.co/datasets/SAIRfoundation/equational-theories-benchmark/tree/aa3ec4ba1740e8d6ef92bd4c155d5aae43feea6c)

The audit parses the returned verdict from the beginning of the upstream judgment string, before reading the gold label. It handles the explicitly labeled answer, matched verdict, matched answer, fallback, and boxed marker forms. Across all 90,000 calls, every remaining unparsed string described a missing verdict, empty response, service error, or skipped call. The parsed verdict checked against the supplied gold label differs from the upstream correctness flag on 31 calls. Here correctness means agreement between the parsed verdict and the supplied label.

The analysis sorts the three recorded durations within each matched triple. Of the 30,000 triples, five contained an absent duration, zero contained a tied duration among the rest, and 2,969 more had an unparsed verdict. Across the remaining 27,026, the fastest response returned TRUE in 9,564 triples, compared with 10,352 for the slowest. The two answers differed in 4,380 triples. The fastest alone returned TRUE in 1,796, and the slowest alone returned TRUE in 2,584. All six settings showed a lower share of TRUE verdicts among the fastest calls. The accuracy difference was smaller, at +0.56 percentage points for the fastest, with both directions represented across settings.

Across all 29,995 triples with complete timing, including unparsed outputs as a third outcome, the fastest response returned TRUE 10,342 times and the slowest 10,841 times. Unparsed responses occurred 1,463 times among the fastest and 2,126 times among the slowest. These comparisons describe the supplied problems, models, settings, and repeats. Elapsed time for individual calls does not establish simultaneous dispatch, shared queue behavior, causality, or the error rate of a specific selection protocol.
