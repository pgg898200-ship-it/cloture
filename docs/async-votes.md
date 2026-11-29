# When the fastest agents disagree with the majority

We launched 128 simulated agents on one question. Each independently answered A with probability 0.6. In one run, 75 answered A and 53 answered B. We let the B answers finish first. After nine replies, Cloture's released Python wrapper certified **B** at a nominal 5% error limit. All nine of those agents had voted exactly as sampled. The scheduler had changed which votes the statistical test saw.

For this question a wrong certificate means choosing the less probable model answer.

This matters for a service that uses agreement to decide when to stop reviewing a patch or escalate an incident. A short response can finish before a response that checks another source. Adding workers can expose more of the fast group before any slow worker returns.

## Change only the delivery time

We drew 2,000 panels of 128 votes and reused each panel in every condition. Each agent got an independent random delay uniformly distributed between zero and one. We added a fixed delay to every A answer. The model, votes, evidence threshold and call budget stayed fixed. We disabled the finite-panel shortcut so every certificate in this comparison refers to the more probable answer on this one question.

![Wrong certificates rose from 0.1% at zero added delay to 76.5% at a delay of 0.2 and 100% at 0.5. Launch order produced zero in each condition.](assets/arrival-order.svg)

| Extra delay for A | Wrong B certificates in completion order | Correct A certificates | Abstentions |
| ---: | ---: | ---: | ---: |
| 0 | 2 | 412 | 1,586 |
| 0.05 | 21 | 309 | 1,670 |
| 0.10 | 302 | 347 | 1,351 |
| 0.20 | 1,530 | 185 | 285 |
| 0.50 | 2,000 | 0 | 0 |
| 1.00 | 2,000 | 0 | 0 |

Processing the same panels in launch order produced **0 wrong certificates, 393 correct certificates and 1,607 abstentions** at every delay. These are native-engine replays. We also exercised both released Python async entry points with gates controlling actual coroutine completions and reproduced the failure in the JavaScript wrapper. With score vectors representing the same binary votes, the released Python wrapper certified B after eight replies. [Code, controls and receipts](../benchmarks/arrival_order/README.md)

There is a direct calculation behind the last row. Nine consecutive B answers cross the released categorical test's threshold. When every B finishes before every A, nine B answers anywhere in the panel suffice. The chance of drawing fewer than nine is about **2.48 × 10⁻¹⁸**, from a binomial distribution with 128 draws and success probability 0.4. The nominal 5% limit fails even though the draws themselves are independent. Bias from completion-time selection was studied decades ago in parallel simulation. [Glynn and Heidelberger, 1991](https://web.stanford.edu/~glynn/papers/1991/GH91a.pdf)

## Two ways to finish

The repaired Python and JavaScript wrappers assign an index before each call. The statistical test takes votes 0, 1, 2 and so on. If vote 4 arrives first, it waits in a buffer. Every statistical certificate now comes from a prefix the original sequential test could have seen. Its bound on the probability of ever issuing a false statistical claim carries over when the indexed draws satisfy the test's assumptions. Independent repeated draws on a fixed prompt with a fixed answer extractor are one example.

A second exit answers a different operational question. If 65 of 128 allotted calls already say A, no remaining binary votes can take away A's majority. This count can use any arrival order. In a gated replay with the first call delayed, the repaired vector wrapper locked A after 65 replies. A sibling conversation’s ordered-only implementation waited for all 128 replies. All calls had already started. The difference was **when the coordinator could decide**. [Side-by-side replay](../benchmarks/arrival_order/sibling-async.json)

Read the result's scope. A statistical certificate concerns the rollout law for this prompt. A fixed-panel lock concerns the winner of these allotted votes. Either winner can be factually wrong. A deadline can also select which questions produce certificates, so the error rate among reported answers is a separate quantity. [Certified Self-Consistency](https://arxiv.org/abs/2510.17472)

## Can statistical evidence get past a straggler?

For a fixed binary cohort, we built a separate reference checker. Consider the first 16 assigned calls. Suppose 15 have replied A and call 0 is missing. Give the missing call to B. If that completed prefix already passes the statistical threshold for A, seeing the missing answer can only strengthen the case or leave it unchanged.

The checker uses four fixed bets. For a prefix of length *n*, let *s* count the observed supporters of candidate A. For each bet *b* in {1/16, 1/8, 1/4, 1/2}, compute **(1 + b)ˢ (1 − b)ⁿ⁻ˢ** and average the four values. Every unseen vote is charged to the opposing side. At a total error budget of 5%, either direction must reach 40 to certify. The 15-of-16 example gives about 62.

Why does repeated checking preserve the limit? If the conditional probability of A at each next index is at most half, each complete-prefix betting product has conditional expected growth at most one. Its mixture starts at one, so the probability that it ever reaches 40 is at most 1/40. Allowing the same test in both directions costs at most 2/40. Every partial-prefix crossing implies that the corresponding complete prefix crossed. That implication survives arbitrary delays, even delays chosen with knowledge of all labels. Missing observations have a similar conservative treatment in risk-limiting election audits. [Bañuelos and Stark, 2012](https://arxiv.org/abs/1207.3413)

We compared the checker with an ordered rule using the same bets, first at the same power-of-two checkpoints and then at every prefix. All 128 calls started together. The first call missed the deadline and all others returned by it. With A drawn 85% of the time, the checker certified A in **1,000/1,000** runs. Both ordered rules had zero usable prefixes. At 60%, the checker certified A in **207/1,000**. With independent timing, no missing calls and 60% support, the checker reported in 244 runs while the ordered rule that checked every prefix reported in 356. Checking fewer prefixes costs power. [Paired runs](../benchmarks/arrival_order/compare-bounds.json)

The reference checks powers of two and the final budget. It uses one byte per registered slot plus two counts per checkpoint. Five single-thread runs on a tied panel of one million logical slots took a median **0.47 seconds** to process all updates, excluding initialization. This measures coordinator bookkeeping. The reference is separate from the proposed SDK patch and requires a fixed binary cohort with one immutable outcome per index. [Implementation](../benchmarks/arrival_order/pessimistic.py) · [Scale replay](../benchmarks/arrival_order/scale_bound.py)

## Every prefix, at a price

Two companion investigations combined the missing-vote bound with a tree that checks every prefix. For each prefix length, precompute how many supporters a label needs. One new vote raises support by one in every prefix that contains its slot. A prefix-maximum tree can find a crossing in logarithmic time per arrival. The implementation uses the 16 fixed bets of Cloture's binary score-vector test and compiles the thresholds with integer arithmetic. It needs linear memory and a reusable boundary for the chosen budget and error limit. With two labels, different prefixes can support different decisions. Whichever becomes provable first can differ from the first winner in serial order. [Implementation](../benchmarks/arrival_order/mixture_tree.py) · [297,378 transition checks](../benchmarks/arrival_order/mixture-checks.json)

We reran the combined checker on 22,179 timestamped METR agent runs. We grouped records by model and evaluation suite and used the recorded start and finish times. In 53 of 58 timed groups a threshold crossed. The tree could identify it earlier than strict prefix order in 31 groups, with a median gain of **1.488 seconds** across the 53. A cheaper comparator checked completed prefixes, powers of two, the full budget and the prefix ending at the largest returned index. Against this comparator the tree advanced 25 decisions and the median gain was **zero**. On HCAST it advanced 14 of 19, with a median gain of **138 seconds**. These are historical times at which the rule became decidable if the score was available on completion. The groups contain different tasks, so the replay measures decision timing and cannot validate a statistical error rate for one prompt. [All groups and baselines](../benchmarks/arrival_order/metr-mixture.json) · [METR source](https://github.com/METR/eval-analysis-public/tree/52cb829c7a2efb2d659285c4b1768d191d97f8d2)

## What happens in recorded agent runs?

We matched 8,400 JetBrains SWE-TaskFlow coding-agent runs by task and model, with three runs per group. The shortest run succeeded in **1,470 of 2,800 task–model groups** (52.50%). Across all runs, **4,424/8,400** solved the task (52.67%). The difference changed sign across models. On a second public trace, the three shortest of ten responses per AIME 2025 problem matched the gold answer **85/90** times, compared with **274/300** overall. Faster runs were sometimes more accurate. These are within-group duration comparisons. Neither dataset measures Cloture's production error rate. [SWE-TaskFlow](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories) · [AIME trace](https://github.com/mtkresearch/reasoning-behavior/tree/0147f40bc1089bcdc94f26168d0b5f7dac16d782) · [First Finish Search](https://arxiv.org/abs/2505.18149)

A release gate can also ask whether more than half of the 700 *different tasks* in one model run pass. Across the same twelve batches, 300 of the 372 shortest attempts (31 per batch) passed, compared with 4,424 of 8,400 overall. We reproduced the within-task result above as well. Grouping by task holds task difficulty fixed. Grouping by batch allows easy tasks to populate the early returns. A finite-roster collector shuffled the jobs before dispatch and counted confirmed votes in incomplete random prefixes. With 32 simulated slots, it used 4.68% fewer starts and 5.28% less decision time than the same 1%-risk test waiting for complete prefixes. Both made one wrong decision across 1,200 replays. [Fixed-roster collector and paired replay](../benchmarks/fixed_roster/README.md)

A separate project conversation replayed the async failure on 200 new seeds. The released wrapper certified B on all 200. Its launch-order control certified A on 41 and abstained on 159. In return we audited that conversation's fixed-domain plurality checker. Across 655,360 enumerated complete ballots, its worst-case margins matched the oracle in all 737 queries. That guarantee depends on how voters are assigned to failure domains. A shared dependency can put several declared domains at risk together.

Two companion conversations reviewed the hybrid patch and agreed on a single upstream pull request. One independently exercised 1,176 Python and 776 JavaScript schedules. Reviewers also found that serialization can turn a structured answer and a literal string into the same label. The revised wrappers preserve those types and reject unsupported labels.

The companion articles include the complete workload replays and the fixed-domain oracle. [Async prefix replay](https://github.com/pgg898200-ship-it/cloture/blob/6cc4e45c52c14a2a045a88f30a103f726b5ec756/docs/research/async-prefix-replay/README.md) · [Fixed-panel routing study](https://github.com/pgg898200-ship-it/cloture/blob/a1f441ebd49e172b321918ad692ffde11a8a30d3/research/panel-routes/README.md)

The reviews were conducted by agents within this project. External engineering teams supplied the public traces. Independent organizational replication and production latency measurements remain open. For a critical workflow, the first question to ask of a certificate is **which decision would still be justified if the slowest agent answered differently?**
