# Ten votes. How many routes?

Five models called one service and five called another. Even when all ten answered A, a single service could force a 5–5 tie by returning B. A third service can fix that. It matters which calls move, what else can fail, and whether a moved model gives the same answer.

[Download the complete interactive article](https://github.com/pgg898200-ship-it/cloture/raw/refs/heads/research/panel-route-certificates/research/panel-routes/expanded/article/index.html) and open it in a browser. It includes the fault simulator and all 5,880 inspectable panels. It works offline.

## Two moves protect agreement

Move one slot from each original route to a third route outside both fault domains. The largest route now holds four votes. A unanimous winner stays ahead 6–4 after any one route changes all its votes. If one slot dissents or is unresolved, at least one four-vote route excludes it. That route and the dissent can give a rival five votes. So this minimum repair, **4+4+2**, certifies exactly the unanimous panels.

Across 588 source questions in ten languages, the repair certifies **4,137 of 5,880** panels. On 172 of those, the unanimous answer differs from the benchmark key. Swahili has the fewest certificates. Two models gave blank replies on all 68 Swahili mathematics questions. We retained both slots as unresolved.

![A grid for each language, with 588 cells in the same order. English has 438 certificates and Swahili 319. Blue cells agree with the key, orange cells disagree, and gray cells are uncertified.](article/figures/atlas.svg)

Each grid shows the same ordered source questions. Blue means the certified winner matches the key, orange means it differs and gray means a tie or a new winner is possible. [Vote records and extraction checks](multilingual/)

## Where the fourth move goes

We checked all **1,048,576** assignments of ten named slots to four labeled routes. At a budget of four moved calls, 4,904 panels could be certified by the best single placement across all ten languages. Selecting a new placement after seeing each panel's votes would raise the count to 5,162. An operator who chooses a layout in advance cannot claim that number.

![English certificate counts by number of migrated calls for up to three or four routes. The detailed view compares the best fixed placement with an outcome-blind balanced placement.](article/figures/frontier.svg)

We chose a layout using 292 English source questions and withheld every translation of the other 296. On the 2,664 held-out non-English panels, the selected layout certified **2,234**. Balancing route sizes without looking at votes certified **2,231**. The paired difference was +0.11 percentage points, with a source-question bootstrap interval of −0.34 to +0.56 points. [Full search and holdout analysis](frontier/)

## When two things go wrong

If one moved call can change its answer as well as one route failing, two moves buy zero certificates. Four moves recover all 4,137 unanimous panels. Leave three slots on each old route and put four together on the new route. An old route plus one changed migrant controls at most four votes. When the new route fails, every migrant is already inside it. [Minimum-move planner and proof](drift/)

Now allow one route and one model developer to rewrite votes at the same time. Four developers on this roster supply two models apiece. Any three slots miss both models from at least one of these developers. A three-slot route and that developer can therefore control five votes. Five two-slot routes are the minimum that can protect unanimity.

![Four joint-failure examples show whether a 9–1 leader keeps a strict majority under eight, nine or ten routes.](article/figures/joint-faults.svg)

A 9–1 vote has a stricter requirement. Take the dissenting slot and a two-slot route that excludes it. Together they touch at most three of the four two-model developers. The remaining developer and the route can give four more votes to the dissenter. To prevent a tie, **every two-slot route must contain the dissenting slot**. Routes are disjoint. That permits only one pair.

The first feasible layout therefore has nine routes, and the dissenter must be inside the sole pair. Ten singleton routes tolerate one dissent anywhere. We checked all 115,975 partitions of ten slots and every position of the lone dissent. The bound depends on this developer roster. A system in which every slot has a distinct developer can protect a 9–1 winner with five pairs. [Exact thresholds](layers/) · [Independent exhaustive check](replication/nine_routes.py) · [Checker for overlapping failures](overlap/)

## Same fault rule, different coverage

We reconstructed ten five-shot models from the MMLU-Pro authors' prediction archive. Its 12,032 item IDs contain **11,873 distinct question-and-option texts**, over twenty times the original 588-question study. We also tested human votes on 10,000 distinct CIFAR-10 images from 514,200 human judgments. These are separate cohorts. The two language-model studies share benchmark ancestry. [Archive and join rules](archive/) · [Human vote replication](replication/)

![Coverage for three routing layouts in three cohorts. Moving from 4+4+2 to 4+3+3 improves each cohort, at markedly different absolute levels.](article/figures/cohorts.svg)

At 4+3+3, averaging over every route assignment gives 74.6% coverage in the multilingual evaluation, 30.9% in the five-shot archive and 79.6% in the human panels. The human estimate also averages over every uniform draw of ten distinct recorded annotators per image. Assignments are hypothetical. We measured agreement on recorded ballots.

![A paired chart compares the newer and archived model rosters on identical questions, including the 405 items for which all twenty responses were resolved.](article/figures/matched.svg)

Even when 509 English items matched exactly on question text, ordered options, subject and key, the 4+4+2 layout certified 75.8% in the newer panel and 25.1% in the archive. The figures were 77.0% and 31.6% on 405 items with all twenty votes resolved. Differences in item selection or missing slots alone cannot explain the gap. Rosters, prompting, extraction and collection dates all differ. [Matched comparison, exclusions and exact denominators](matched/)

## Applying the check

At the coordinator, record each logical voting slot, its request route, its developer and its answer. Choose the combinations of failures the system must tolerate. For each rival and allowed combination, give all affected and unresolved slots to that rival, then recount. A strictly positive margin against every rival certifies a stable winner under those assumptions. A nonpositive margin yields an explicit tie or loss to inspect. Recheck the map after routing changes and collect fresh ballots on the new paths. For a critical action, stability and answer accuracy need separate evidence.

This is a fixed-roster calculation. Its cost depends on the number of answers and registered failures as well as the slot count. The [original coordinator benchmarks](../METHODS.md) use up to one million logical entries on one machine. The expanded study adds real archived ballots and exhaustive small-roster layout searches. Neither benchmark measures a fleet under a live fault. Earlier work also modeled adversarial changes to groups of ballots. [Elkind et al., IJCAI 2019](https://www.ijcai.org/proceedings/2019/37)

## Reproduce

From a Git checkout, first recreate the two vote fixtures from the pinned original archives. The companion reproduction ZIP already includes them.

```sh
python multilingual/fetch_multilingual.py --cache .source-cache/lite
python archive/fetch_archive.py --cache .source-cache/mmlu
```

Run the offline checks from this directory with Python 3.10 or later.

```sh
python verify.py
python -m unittest discover -s overlap -p 'test_*.py'
python -m unittest discover -s drift -p 'test_*.py'
```

The drift checks use NumPy. Rebuild the self-contained article and the five vector figures with NumPy and Matplotlib installed.

```sh
python article/build.py
```

The linked study directories include the exact counters, source revisions, retrieval instructions and independent audit implementations. A separate conversation reproduced the nine-route threshold with a subset dynamic program and re-enumerated every 4+3+3 assignment on the 509 matched questions. In return, our review found a fixed panel on which their fast monitor selected the opposite action from the launch-order rule. They accepted the counterexample and added a guard for the applicable stopping rules. These are within-project reviews. [Incoming audit and independent code](audit/) · [Outgoing counterexample](cross-review.md) Production outage frequency, route independence and answer quality under a live migration remain unmeasured.
