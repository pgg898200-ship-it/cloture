# Multilingual model votes

Each panel is one MMLU-ProX-Lite question presented in one language to ten models. The release contains 588 source questions translated into ten languages. A source question therefore contributes ten related panels. A language comparison can pair outcomes by source question; a population-level estimate would need assumptions about sampling and dependence.

## Reproduction

Run `python fetch_multilingual.py` with Python 3.10 or later. It fetches the 1,400 English, Arabic, Chinese, German, Indonesian, Japanese, Korean, Portuguese, Russian and Swahili sample logs from a fixed Hugging Face revision. Add `--cache /tmp/mmlux-compact` to keep compact per-log records for a restart. Use `--workers N` to choose the HTTP concurrency. The extractor checks every score, verifies that the ten model records share the same document hash and gold answer, and aligns the ten translations by the original source ID, subject, question ID and gold answer. It rebuilds the previous English fixture in memory and checks its published digest. [Pinned evaluation logs and attribution](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/tree/691773a72b353486961d40e99a6c5cbe31c89c43)

`votes.json.gz` is a gzip-compressed JSON object. The `models` array gives the order of each row's `votes`. Every row gives the `language`, original benchmark `source_id`, local question `id`, `subject`, upstream `doc_hash`, `target` gold letter and ten `votes`. `[invalid]` is the upstream strict extractor's marker for a recorded response with no recognized answer. `manifest.json` gives the SHA-256 of each input file, the uncompressed JSON digest, per-language/model invalid counts and counts of empty raw responses. The output contains no question text or model-generated prose.

## Models and request routes

| Model ID | Model developer | Request route |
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

The upstream evaluation sent the five closed models through LLM Gateway, which could choose among downstream providers, and the five open-weight models through Neuralwatt. The sample logs give one strict answer per model, question and language, using the model's evaluation configuration. They record individually run evaluations. The published logs have no simultaneous dispatch or failure-domain test. [Evaluation settings and routes](https://github.com/3ae3ae/mmlu-prox-lite-evals/blob/f36f932891872ffdae1cd0054f86b57cac950eca/README.md#models)

The dataset card declares MIT, attributes the questions to MMLU-ProX and requests citation of the evaluation author and original benchmark. Credit 3ae3ae (2026), *MMLU-ProX-Lite: Where Do Recent Lightweight LLMs Break Down?*, and Xuan et al. (2025), *MMLU-ProX: A Multilingual Benchmark for Advanced Large Language Model Evaluation*. [Evaluation card](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/blob/691773a72b353486961d40e99a6c5cbe31c89c43/README.md) · [MMLU-ProX paper](https://arxiv.org/abs/2503.10497)

The evaluation authors attribute 136 blank outputs to Azure content filtering across all 68 Swahili mathematics problems for each of the two GPT models. The raw sample logs establish that those model responses are empty. The attribution to filtering comes from the authors' provider records. They attribute seven blank Gemini outputs to safety filtering and most of the remaining empty outputs to the token limit. These recorded blanks differ from a missing model record. [Authors' account](https://github.com/3ae3ae/mmlu-prox-lite-evals/blob/f36f932891872ffdae1cd0054f86b57cac950eca/README.md#results)

## Coverage checks

The matrix contains 58,800 recorded slots and no missing model records. Strict answer extraction produced 58,276 letters and 524 invalid markers across 356 panels. The 524 invalid responses comprise 298 blank outputs and 226 nonempty outputs from which the upstream extractor obtained no answer letter. Both GPT outputs were invalid on every Swahili mathematics panel. As an independent cross-check, the per-model accuracy computed from the fixture reproduced all 100 published model-by-language strict accuracies to the upstream table's displayed precision of one decimal place. [Published strict accuracies](https://github.com/3ae3ae/mmlu-prox-lite-evals/blob/f36f932891872ffdae1cd0054f86b57cac950eca/results/summary.md#strict-accuracy--by-language)
