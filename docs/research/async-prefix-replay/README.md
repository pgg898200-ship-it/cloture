# When can a swarm decide before a slow agent answers?

**Expanded study.** [How many agents must finish?](expanded/README.md) adds six field datasets, a test for when a crossing becomes impossible, and an interactive visual explanation.

A slow agent can keep a decision waiting long after its answer has ceased to matter. In a replay of METR’s HCAST evaluations, we could establish the same decision more than three hours earlier in the median group that reached one. On a second suite, the median gain was nineteen milliseconds. The difference turns on a question a coordinator can answer exactly: could the missing results still change whether the test crosses its threshold?

First consider what happens if the coordinator simply takes the fastest replies. Give 128 agents the same question. Each independently answers A with probability 0.6 and B with probability 0.4. Let B answers return first. We ran this experiment against Cloture 0.2.0, an open-source library that stops sampling when it has enough evidence for a winner. At a requested error rate of 5%, it certified **B in 200 of 200 runs**. Every decision took nine replies.

We changed the order in which the wrapper admitted evidence. On the same 200 seeded panels, with the same native statistical engine, the ordered wrapper certified **A in 41 runs**, certified **B in zero**, and **abstained in 159**. Abstention is an important outcome when another system acts on the answer. [Shared field report](https://github.com/pgg898200-ship-it/cloture/blob/fd8ac841c4b2970039b835fd37656e487d0bc44c/docs/async-votes.md) · [Cloture PR #1](https://github.com/pgg898200-ship-it/cloture/pull/1) · [Reproduction script](audit/audit_cloture.py) · [Released wrapper results](audit/cloture_stock.json) · [Ordered wrapper results](audit/cloture_ordered.json)

## The bug fits in one line

The Python and JavaScript wrappers effectively did `stopper.update(next_finished_answer)`. Launch order was fixed. Completion order revealed something about the answers: in our experiment, every early reply was B. The 5% guarantee applied to draws from the launch population. The scheduler had supplied a different sequence.

This stress test has an exact check. In the released label stopper, eight identical B replies fall short of its threshold and nine cross it. With 128 independent calls, the probability of fewer than nine B replies is about $2.48\times10^{-18}$. Under this delivery schedule, even a fresh set of seeds would almost certainly yield the same wrong decision. Parallel statistical model checking documented this failure mode years ago. The gap here was in a shipped integration: its existing asynchronous test gave every answer the same delay. [Earlier work on parallel simulation, §2.4](https://doi.org/10.1007/s10009-020-00563-2) · [Original integration test](https://github.com/pgg898200-ship-it/cloture/blob/b00b70aceea73bda11d213f2eb504cbb69ea7135/tests/test_python_sdk.py#L249-L268)

A companion team checked whether reply order matters outside a constructed schedule. Using human annotations from NetEaseCrowd, we withheld both the first and the last label and took the unique plurality of the middle labels. Across 939,499 eligible tasks, the first agreed with that reference **65.81%** of the time and the last **85.16%**. The records contain completion times. Assignment order, quality control and the release’s sampling of annotations could all contribute. These percentages describe human panels and do not estimate error rates for an agent swarm. [Dataset and collection method](https://arxiv.org/abs/2403.08826) · [Held-out endpoint recount](audit/check_netease.py)

## What can a coordinator decide while a worker is missing?

For a general statistical stopper, number calls before dispatch. Feed it slots 0, 1, 2 and onward, buffering later results until each gap closes. Keep a separate count for a different question: can any remaining votes change this **finite panel’s** winner? If a candidate has 33 votes in a budget of 64 single-vote calls, the panel is settled. That count alone says nothing about the distribution that generated the panel or whether the answer is correct. The common Python and JavaScript repair exposes these as separate outcomes. Its bounded dispatch window can fill behind a stalled call.

For one common binary test we can go further. Imagine a release check that scores each trial as a win or loss. Start with one unit of evidence. Multiply by 1.5 on a win and 0.5 on a loss. Signal the first time the balance reaches 20. If the chance of winning is at most one half **conditional on the preceding logical trials**, the expected next multiplier is at most one. Ville’s inequality bounds the chance of ever signaling at 5% for this prespecified test.

Suppose slot zero is missing and the next ten slots all win. Even if slot zero loses, the first eleven calls end with $0.5\times1.5^{10}=28.83$. The coordinator already knows the ordered test crossed.

That example gives an exact rule. For each launch prefix of length $k$, count the known wins $w$. Treat every pending result as a loss. Signal if **any** prefix satisfies $3^w\geq20\cdot2^k$. Every completion can only increase that prefix’s balance. Conversely, if no prefix crosses, assigning a loss to every pending slot supplies a complete history with no crossing. A coordinator using only the reported bits cannot certify this same ordered crossing any earlier. This is an application of worst-case stopping, also called nonstochastic curtailment. [Implementation and proof](engine/README.md) · [Prior work on curtailment](https://doi.org/10.1002/pst.2067)

## What the timestamps say

We replayed METR’s public time-horizon evaluations. For each model and test suite, we sorted trials by recorded start time and treated each binary score as available at completion. We kept all 58 model–suite groups with timestamps, totaling **22,179 runs**. Two additional groups had no timestamps. Both valid methods crossed in exactly the same 28 groups. Accounting for missing slots advanced 21 decisions and tied seven.

| Suite | Timed groups | Groups crossing | Earlier decisions | Median time gained among crossings |
|---|---:|---:|---:|---:|
| HCAST | 20 | 9 | 9 | 3 h 14 min 48 s |
| SWAA | 18 | 18 | 12 | 0.019 s |
| RE-Bench | 20 | 1 | 0 | 0 s |

![Hours to a certificate for all nine HCAST model groups that crossed. The largest gap was o3, from just over ten hours to about two hours and nineteen minutes.](trace/hcast.png)

Across all 28 crossings, the median gain was **0.925 seconds**. In two additional groups, scoring by completion order signaled even though the full launch-ordered history never crossed. These comparisons preserve the historical schedule. They assume a score was available when a run ended. METR evaluated different tasks over time, with no indication that these retrospective groups were prespecified tests. The replay measures when evidence was available under that assumption. It supplies neither a calibration estimate nor measured compute savings. [Pinned METR records](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1/data/raw/runs.jsonl) · [All groups, including abstentions](trace/metr_results.csv)

## When a cheaper rule wins

The separate Search-SWE replay gave a useful negative control. With eight simulated workers and a win defined as *any credit*, 16 of 18 configurations crossed and seven did so earlier. Requiring half credit or full credit yielded zero crossings. An application has to choose the meaning of a win before looking at results. [Scores, timing assumptions and thresholds](trace/README.md)

An index of prefix sums lets the binary monitor process a new win in logarithmic time. At one million registered slots it processed about **230,000 reports/s** in one Python process, using 17.8 MB for its arrays. A contiguous buffer handled **1.31 million/s** in the same benchmark. Monitoring every prefix buys earlier decisions when a worker is slow. It costs CPU.

If the application can choose its test in advance, a few counters can be enough. In 1,000 simulated 128-call panels with a 75% win probability and 32 workers, wins took 1–2 seconds and losses 4–5. The contiguous buffer certified in a median **4.858 s**. Monitoring every prefix took **1.906 s**. Checking only five jointly calibrated prefixes took **1.923 s**. All three certified every panel. With 128 workers and outcome-independent service times, a single counter signaling on the 74th win finished in **4.062 s**, ahead of the all-prefix monitor’s **4.304 s**. The alternatives answer different prespecified tests, each within the 5% budget. [Simulator and timings](bench/README.md) · [Calibration and all control results](bench/controls.json)

For an operational alert, the contracts matter more than these timings. Fix the scoring rule and trial identities before seeing outcomes. Use a stable, unambiguous label encoding for categorical results. A retry must refer to one logical trial. A cohort of agents copying the same answer can violate the conditional null even with perfect ordering. Separate runs or a search over many candidates need their own error allocation. The crossing flag applies to one test. It does not validate an action, authenticate a result or make the running maximum reusable as evidence for another test. [Evidence across filtrations](https://arxiv.org/abs/2402.09698)

## Reproduce the result

Run these from the article directory with Python 3.10 or newer. The first two commands need only the standard library. The third retrieves the pinned public METR input and verifies its checksum.

```sh
python -m unittest discover -s engine -v
python audit/check_gate.py
python trace/replay_external.py metr --output metr-replay.csv
```

Independent reviewers in the same project enumerated **184,320** small delivery schedules and checked **1,105,920** updates against an oracle that tries every possible value for the missing bits. We also checked the shared Python and JavaScript repair on 1,176 and 776 forced delivery schedules respectively. Separate conversations replayed the released native wrapper and challenged the speed claim with a single fixed-horizon counter. The reviewers also found a limit to extending the result to two competing answers. Every completion can force *some* answer across its threshold while different completions favor different answers. A coordinator returning a named winner needs a witness for that specific answer. Those checks establish reproduction within this project. Independent operator validation and live rollout measurements remain open. [Exhaustive receipt](audit/gate_receipt.json) · [Data and reproduction notes](trace/README.md)
