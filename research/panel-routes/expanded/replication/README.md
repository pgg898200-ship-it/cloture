# One more route on 10,000 independently collected image-label panels

Peterson, Battleday, Griffiths and Russakovsky collected repeated human labels for every image in the CIFAR-10 test set. We replayed the full release. After removing its 25,710 attention checks, it contains 514,200 ordinary ratings from 2,571 annotators, with 50–63 distinct annotators per image. The classification task has ten choices. The raw observations and reference keys come from the authors. The ten-member panels and gateway assignments are ours. [Dataset at the pinned commit](https://github.com/jcpeterson/cifar-10h/tree/389f22d9d300ec71a4c44735d46f550c94b957ab) · [Original paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Peterson_Human_Uncertainty_Makes_Classification_More_Robust_ICCV_2019_paper.html)

For each image, take the first ten raters ordered by a SHA-256 hash of a fixed prefix, image index and rater ID. Slot order does not use answer, timing, key or worker accuracy. Assign the slots to two original routes containing five each. Move one slot from each to a new route. Then move one additional slot from the second route to that third route. The same 100,000 recorded answers feed every comparison.

An item certifies if its unique winner survives every reassignment of all votes in any one route. The simulated fault can change some or all of the votes in the route to any classes. A tie blocks certification. Counts refer to complete panels.

| Layout | Certified of 10,000 | Certified wins disagreeing with CIFAR key |
| --- | ---: | ---: |
| 5/5 | 0 | 0 |
| 4/4/2 | 7,215 | 4 |
| 4/3/3 | 7,922 | 5 |

Ordinary plurality returned a unique answer on 9,951 items, of which 90 differed from the reference key. It tied on 49. Items varied markedly in difficulty. On images where at least 90% of the **unused** annotators agreed with each other, 4/3/3 certified 7,585 of 8,769 images. On the remaining images it certified 337 of 1,231. The CIFAR key is an existing data label and human disagreement can reflect ambiguous images.

## Exactly averaging over panels

All four remaining slots in the large route of a 4/3/3 panel can be changed together. The six unaffected votes must therefore be unanimous for a candidate. With those six fixed, removal of either route of three leaves three of their votes intact. The four in the large route may contain zero dissents, one dissent, or two dissents for distinct rivals. A second vote for the same rival blocks certification. Three dissents also block it. In 4/4/2 the complements of both routes of four must each be unanimous, which forces the full panel to be unanimous.

Consider all ordered uniform draws of ten distinct **recorded raters** for one image. Let n be the total number of raters and v the count voting for class a. Write n_b for individual class counts. The number of certifying configurations with winner a for 4/3/3, with the six outside the largest route and the four inside treated as unordered sets, is

```
choose(v,6) * [
    choose(v-6,4)
    + choose(v-6,3)*(n-v)
    + choose(v-6,2)*sum(n_b*n_c for distinct rival pairs b<c)
]
```

If v < 6, this count is zero. Divide by choose(n,6) × choose(n-6,4) and sum over candidate winners. For 4/4/2 the corresponding probability is the sum of choose(v,10)/choose(n,10) over classes. Under 5/5 a fault can force at least a tie even on a unanimous panel.

This gives an exact finite-population average for each image, using integer counts before division. All images receive equal weight. Coverage averaged **72.3692%** under 4/4/2 and **79.6041%** under 4/3/3. No sampling model about raters' correctness enters that calculation. The paired gain is Bernoulli per draw because unanimity certifies in both layouts. The receipt also reports the standard deviation for the total gain under independent resampling of one panel per image. It quantifies variation in panel selection on these fixed images. It gives no interval for a new image population, systematic fault or new annotators.

## Reproduce

From this directory, with Python 3.10 or later and network access to GitHub, run

```sh
python cifar.py --output cifar_results.json
```

For an offline run, add `--archive /path/to/cifar10h-raw.zip` with the archive from the pinned commit. Its SHA-256 is `4b0283f9b2ae72a616eeb4a2a38474cc2a238eb041bfb8df5ead3a8a47f35aa3`. The receipt pins a second digest for the selected panels. The script checks the layout rule by explicit route removal against each rival on all 59,049 three-label ten-slot sequences in each of three layouts. A second exhaustive check covers all 115,975 equality patterns of ten slots, including the pattern with all ten labels distinct, in each of the three layouts. It also enumerates actual ten-member draws and placements for four small multisets and checks the combinatorial expressions, including key mismatches. The original raw archive remains available from its authors under the conditions in their repository.

These results test vote arithmetic against independently collected ballots. They do not measure the frequency of gateway failures, the effect of real rerouting on responses, or performance on LLM-generated answers.

## Cross-check of the archived ten-model MMLU-Pro panel

`audit_mmlu.py` independently reopens the model ZIPs, verifies all ten archive hashes and rejoins predictions to the reference prompt, option order, subject and answer letter. It compares all 120,320 resulting slot values with the supplied compact fixture. It then recomputes all 102 combinations of subject or completeness group and route layout. The independent method distributes the observed class counts and unresolved votes into labeled bins. For each route assignment, it counts realizations with binomial coefficients, tests the worst rival on the retained votes, and divides out permutations of equal-sized routes. Every integer numerator, error numerator and denominator agrees with the primary mask-enumeration method. [Original evaluation repository](https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/f418b116db00b065c2aea046518d8fcf74d39872/eval_results)

```sh
python audit_mmlu.py --study ../archive --zips /path/to/upstream/archive_cache --output mmlu_audit.json
```

Omit `--zips` to run the independent enumeration using the supplied fixture only. Among 12,032 item IDs, there are 11,873 distinct question-and-ordered-option texts. The 159 duplicate pairs have matching keys, although 56 pairs have differing model ballots. Keeping only the lowest ID per text gives 30.890% coverage at 4/3/3 (30.885% on all IDs). All six levels change by at most 0.064 percentage points. On chemistry item 3983 the anchor archive's answer letter C disagrees with its numeric answer index 1 (B). Its six C votes, two D votes and two unresolved slots admit a tie even if each of ten routes contains just one slot. Neither key changes any reported certificate or certified disagreement for the six layouts.

## Why one dissent needs nine routes under a joint rewrite

Take ten unit-weight slots from four two-slot developers and two one-slot developers. The fault can change the union of any one complete route and any one complete developer. At most eight disjoint routes can certify only a fully reported unanimous ballot under this rule.

Any three slots on the same route miss an entire developer pair. Together they cover at least five slots, enough to force a tie even on a unanimous vote. Thus all routes must have size at most two. Let s be a dissenting slot in a 9–1 vote. Every two-slot route misses at least two of the four developer pairs. If the route excludes s, choose a missed developer pair that also excludes s. Send all four of those votes to s's choice. The rival reaches five, again enough to block certification. Consequently every two-slot route must contain s. A disjoint partition can have only one such route, giving at least nine routes. A panel with additional dissents would also have to certify when all but one dissenter switch to the leader. For an unresolved slot, first complete it with a dissenting vote. Those reductions extend the lower bound to partial and multiclass ballots.

At nine routes, the sole two-slot route can contain a single dissenter. Every failing union of size four then contains that dissenter, and each smaller union is too small to overturn the 9–1 tally. If two slots dissent, both must be in that pair and choose distinct rivals. An app that needs to certify a 9–1 tally regardless of **where** the dissent arrives needs all ten singleton routes.

```sh
python nine_routes.py --output nine_routes.json
```

The enumerator covers all 115,975 route partitions and ten possible sole-dissent locations. With nine routes each of 45 partitions certified exactly two of the ten single-dissent placements. It also checks 4,050 combinations of nine-route partition, two dissent locations and same/different rival. Only 45 certified, each with distinct rivals inside the sole shared route.
