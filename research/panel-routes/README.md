# Ten models, two routes, zero guaranteed winners

[Expanded illustrated study of ten languages, 12,032 archived model panels and 10,000 human-labeled images](expanded/README.md)

Ten models answered 588 questions. On 438 questions, every model returned the same letter. How many of those decisions would still have a unique winner if one service had returned arbitrary answers?

**Zero.** Five models used LLM Gateway. The other five used Neuralwatt. On a unanimous question, rewriting either route's five answers to the same rival produces a 5–5 tie. Adding more models behind the same two routes can never give a strict plurality guarantee against a rewrite of either route. This is a property of the roster that an engineer can check before paying for the first call. [Evaluation protocol and routing](https://github.com/3ae3ae/mmlu-prox-lite-evals/blob/f36f932891872ffdae1cd0054f86b57cac950eca/README.md#models) · [Recorded model outputs](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/tree/691773a72b353486961d40e99a6c5cbe31c89c43)

## Move two calls to a third route

Keep the same ten voting slots. Move one call from each service onto a third route outside both original fault domains. The new layout is **4 + 4 + 2**. On a unanimous question, changing four answers leaves the original winner ahead 6–4. Moving only one call leaves five on an original route, enough to tie. Two moves are therefore necessary and sufficient to make a certificate possible.

![Two layouts after one route changes every A to B. Five plus five ties. Four plus four plus two leaves A ahead six to four.](route-votes.svg)

There is a catch. **On 4 + 4 + 2, unanimity is the exact rule.** Take any dissenting vote. At least one four-slot route excludes it. Change that route's four votes to the dissenter's answer and the challenger has at least five. An unresolved slot can play the same role. This proves why all 25 choices of which two calls to move produced the same 438 certificates in replay.

| Layout | Calls reassigned | Assignments checked | Questions with a guaranteed strict winner |
|---|---:|---:|---:|
| Recorded 5 + 5 | 0 | 1 | 0 / 588 |
| 5 + 4 + 1 | 1 | 10 | 0 / 588 |
| 4 + 4 + 2 | 2 | 25 | 438 / 588 |
| 4 + 3 + 3 | 3 | 100 | 450–468 / 588 |

The last three rows hold the recorded answers fixed while changing their routing labels. The third route is hypothetical. Moving a real call can change its output, and a route that shares credentials, middleware or backend infrastructure may share the very fault the move is meant to contain. The study observed neither a service corrupting responses nor a live reroute. [Replay code](replay.py) · [All assignments and counts](replay_results.json)

## Decide what a failure can do

The input contains all 588 English items from a published MMLU-ProX-Lite evaluation, with one recorded output per model per item. We used the supplied answer extraction and left all 35 invalid outputs unresolved. We asked the same question about the same votes under several failure policies. A certificate requires a strict winner in every allowed outcome, including every assignment of unresolved votes. [Source files and provenance](evidence/README.md)

| Allowed change | Guaranteed winners | Winners disagreeing with the answer key |
|---|---:|---:|
| Resolve missing answers only | 576 | 57 |
| Rewrite any one model's vote | 551 | 42 |
| Rewrite all votes from any one model developer | 533 | 37 |
| Rewrite all votes on either request route | 0 | — |
| Remove either route from the electorate | 549 | 43 |

In the developer row, Gemini and Gemma share a group even though their calls used different routes. In the removal row, a route is known unavailable and its five slots cease to vote. A strict winner in each surviving half also wins when both halves participate. A service that can return a plausible but incorrect answer calls for a different policy from a service that only drops requests.

Fifteen of the 438 fully unanimous answers disagree with the supplied key. That tells us where the panel and the key differ. Determining which answer is right requires evidence outside the vote tally. In a critical review, the coordinator can use this certificate to establish whether a decision survives a specified failure. The substantive case for acting still needs its own verifier.

## The check fits in two steps

**Before dispatch**, count the slots in the largest $f$ declared domains. Call their total $S_f$, and the total number of slots $N$. The best possible margin after those domains change their votes is $N-2S_f$. The affected slots can vote for one challenger, and even a unanimous leader keeps only the remaining slots. Unanimity attains that bound. If $2S_f \ge N$, no possible answers can certify. The planner also returns a smallest set of slots to move if fresh fault domains are available. [Planner and construction](topology.py)

**As replies arrive**, pick the current leader and compare it with each rival. Give every unresolved vote to that rival. In a domain with $n$ resolved votes, $a$ for the leader and $b$ for the rival, rewriting the domain reduces the pair's margin by exactly $n+a-b$. Subtract the largest $f$ such reductions. Disjoint domains make this worst case attainable. If the remaining margin is positive against every rival, return the winner. Otherwise the result names a rival and the affected domains. Calling `completion` materializes a tally in which that rival ties or beats the leader. This applies the batch margin bound used in election auditing to a fixed roster of model calls. [Certificate and witness](panelcert.py) · [Stark's batch margin bound](https://www.stat.berkeley.edu/~stark/Preprints/cast09.pdf)

## What the skeptics changed

Checking only the runner-up looked sufficient until a reviewer produced eight votes. One group voted A, B, B. Four singletons voted A and one voted C. A leads 5–2–1. After any one group changes, A still beats B by at least one vote. Change the three-vote group to C and A ties C at 4–4. The implementation checks every challenger, including those with zero observed votes. [Regression test](test_panelcert.py)

A reviewer also supplied a faster exact comparator. On a synthetic million-slot panel with eight possible answers, NumPy evaluated the same bounds in **0.27 ms**, compared with **2.83 ms** for our sparse Python kernel. On a panel with 512 possible answers, 1,024 domains and a 128-domain fault budget, the sparse kernel took **1.51 ms**, compared with **2.91 ms** for the fastest alternative tested. These are median times for an already populated coordinator. Loading the 930,115 observed votes in the million-slot case took another 1.50 seconds. The measurements cover a single process and exclude model execution and networking. [Benchmark and raw repetitions](scale_results.json) · [Four exact implementations](scale_bench.py)

Two other research conversations independently checked the kernel. One enumerated **655,360** complete ballots and tested every margin and witness across 737 queries. Another checked **4,800** rival margins using domain-subset enumeration. Both agreed with the kernel. The reviewers were agents in the same project. The reciprocal audit also reproduced a completion-order bug in Cloture’s statistical stopping helper. The companion team opened a single Python and JavaScript fix. Independent deployment validation remains open. [Repeat the checks](METHODS.md) · [Companion correction](https://github.com/pgg898200-ship-it/cloture/pull/1)

For a ten-call review that must survive one route returning arbitrary answers, two routes can never suffice. A third route carrying two calls settles the unanimous cases. Giving it a third call settled another 12 to 30 questions in this replay.
