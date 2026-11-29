# A route and a developer can fail together

Ten recorded model calls came through two request routes. Four developers supplied two of the models each. Two developers supplied one each. Suppose a service can return arbitrary votes and a developer fault can affect every model from that developer on the same question. With the roster fixed, five routes can protect unanimity. Nine routes are needed before even one specified slot can dissent and still leave a guaranteed unique winner. Ten routes are needed before a single dissent can occur in *any* position and still leave a guaranteed unique winner. The bounds concern the specified faults and permit dependence within or between votes. [Evaluation routes](https://github.com/3ae3ae/mmlu-prox-lite-evals/blob/f36f932891872ffdae1cd0054f86b57cac950eca/README.md#models) · [Recorded outputs](https://huggingface.co/datasets/3ae3ae3ae/mmlu-prox-lite-evals/tree/691773a72b353486961d40e99a6c5cbe31c89c43)

## What a second failure costs

A reply slot appears once in each layer. One event of either type changes the votes on one route *or* from one developer. A mixed pair permits one route *and* one developer to change the union of their votes. Each policy includes the no-fault case and all smaller permitted event sets.

| Counterfactual route sizes | Minimum calls reassigned from 5 + 5 | Distinct placements studied at that minimum | Questions certifiable under a mixed pair of rewrites |
|---|---:|---:|---:|
| 5 + 5, recorded routes | 0 | 1 | 0 |
| 4 + 4 + 2 | 2 | One example, zero follows for every placement | 0 |
| 2 + 2 + 2 + 2 + 2 | 6 | 825 | 4,137 |
| One pair and eight singletons | 7 | 20 | 4,168–4,325 |
| Ten singletons | 8 | 1 | 4,824 |

The denominator is 5,880 parallel question-language entries, comprising 588 questions in ten languages. A certificate requires the same strict winner across *all* allowed events and assignments of missing answers. The original logs contain no observed rerouting experiment or rewrite event. The counterfactuals hold all recorded votes fixed. A new route must lie outside each fault scope from which it is meant to separate calls.

An original route can keep at most two of its five calls once reconfigured into pairs. Keeping two on each original route yields six moves. Of 945 ways to pair ten labeled slots, 120 match every original-route slot with one from the opposite route. Those 120 need eight moves. The other 825 require six. The nine-route layout permits seven moves when the one remaining pair comes from a single original route, giving 20 possibilities. There are 25 additional cross-route pairs requiring eight moves.

## Why the jumps are exact

Changing five of ten votes to a single challenger precludes a guaranteed unique winner. A route of size at least three contains three slots that can touch at most three of the four two-model developer groups. A double developer disjoint from these three therefore exists. Rewriting that route and that developer controls at least five slots. Every route must have size at most two for unanimity to survive. Conversely, a route of at most two and a developer of at most two cover at most four slots together.

Now take a slot with a dissenting or missing vote, called x. If a two-slot route excludes x, its two slots together with x touch at most three double developers. Choose a double developer outside those three slots and change its two votes and both route votes to x’s answer. The challenger controls at least five votes. Every two-slot route must therefore contain x for a decision with dissent to certify. Disjoint routes permit at most one such pair. This rules out *every* nonunanimous decision on five through eight routes. With nine routes, a sole dissent within the pair survives because a mixed event can control at most four slots including that dissenter, or three slots elsewhere. With ten routes every mixed event controls at most three slots, leaving room for one dissent anywhere. [All 115,975 route partitions](plans.json)

There is a short calculation for another roster. Let K be the largest number of slots in a union of one route and one developer. Let I be the intersection of all unions of size K. Full agreement has worst margin N − 2K. With one dissent at x, its worst margin stays N − 2K if x belongs to I. Otherwise a maximum union excludes x, the challenger can reach K + 1 slots, and the worst margin is N − 2(K + 1). Smaller unions gain at most one slot. This calculation locates the slots where disagreement can be tolerated before any model runs. [Placement and per-slot checks](plan.py)

## Changing the model roster trades developers for routes

If a planner can replace models too, ten routes are optional. Reassigning one original two-model developer's slot to a fresh developer splits that pair into two singletons. The following capacity calculation keeps ten votes in all. It asks for stability of an otherwise unanimous panel with one dissent in *any* slot after a simultaneous route and developer rewrite.

| Fresh developers used | Remaining two-model developers | Minimum routes | Minimum original calls rerouted at that route count |
|---:|---:|---:|---:|
| 0 | 4 | 10 | 8 |
| 1 | 3 | 10 | 8 |
| 2 | 2 | 8 | 7 |
| 3 | 1 | 8 | 6 |
| 4 | 0 | 5 | 6 |

Any mixed pair must cover at most three slots to protect dissent in every position. A route of size three necessarily misses some developer's slot, so route sizes must be at most two. Every two-slot route must intersect *every* remaining two-slot developer. Three double developers cannot all meet a single two-slot route. One or two double developers can each meet at most two routes, and both can meet the same two route pairs. With no double developers, five pairs work. The reported move counts minimize how many slots leave their original route across all choices of which developers to split, after minimizing route count. New developers are hypothetical. Replacing a model changes the actual voting panel and requires new measurements of its decisions. [Enumerated placements and examples](plans.json)

## A strict flip in the logs

On English history item 291, eight models voted I and two voted C. Each route carries two slots in the five-route example. Each developer controls at most two. Rewriting any *one* group leaves I ahead by at least 6–4. One hypothetical route contains Claude Sonnet and GPT-6.1 Sol. A distinct Google developer group contains Gemini and Gemma. All four originally voted I. Changing both groups to C gives C a 6–4 win. Across all 825 five-route placements, separate route and developer guarantees pass on 5,192 entries. The joint guarantee passes on 4,137. [Recorded votes, layout, and witness](results.json)

By contrast, a demand that *any two events* may happen also permits two developer failures. Given any dissenting slot, choose two double developers that exclude it. They can redirect four votes to join the dissenter. Diversifying routes alone can therefore never protect dissent under this stronger policy while keeping the same developer roster. The ten-singleton mixed coverage is 4,824. Allowing any two events reduces that to 4,137.

## When a failed group is visibly absent

Under the erasure policy, slots in the known failed groups withdraw from the electorate. Non-erased missing replies still admit every answer. Every scenario must leave the same strict winner.

| Recorded 5 + 5 layout | Certifiable with arbitrary replacement | Certifiable with known erasure |
|---|---:|---:|
| At most one route | 0 | 5,392 |
| At most one developer | 5,197 | 5,470 |
| One event of either type | 0 | 5,338 |
| At most one route and one developer | 0 | 4,945 |
| Any two events | 0 | 0 |

The last row includes the loss of both routes. Production timeouts only justify erasure if the active policy permanently excludes those slots for that round.

## Repeat the study

Use Python 3.10+ with NumPy. Run from this directory after the multilingual fixture is available. The study validates the model names. The results file gives the uncompressed input digest and pinned dataset revision. Known missing answers retain the source value `[invalid]`. The exhaustive placement tables use one bit per model index in the alphabetically sorted `models` list. Each mask is a set of slots on one route.

```bash
python plan.py > /tmp/plans.json
python study.py ../multilingual/votes.json.gz /tmp/layers-results.json
cmp /tmp/plans.json plans.json
cmp /tmp/layers-results.json results.json
python check.py ../multilingual/votes.json.gz
```

The final command constructs completed counterfactual ballots for each challenger, recounts their winners, and compares them with the mask-based scan. With a fixed seed it checked 100 entries drawn across ten languages, eight layouts, five fault policies and two modes, for 8,000 checks. Per-language results and key disagreements are recorded separately. Parallel translations share source questions, so pooled counts describe this corpus. They do not estimate independent sampling uncertainty. [Counterfactual replay](study.py) · [Independent ballot-counter check](check.py)
