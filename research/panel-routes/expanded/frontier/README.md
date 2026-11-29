# What does another route buy?

Replay 5,880 recorded ten-model vote panels on every mapping to four labeled routes. Two routes come from the evaluation configuration. Two are hypothetical. A move assigns one logical model slot to any route other than its original route. A design stays fixed across all questions unless explicitly marked clairvoyant. The model identities, answer letters and missing-answer markers stay fixed when assignments change.

The original routes each held five models. Replacing any one five-vote route makes a strict plurality impossible to certify on a ten-vote panel. On these records, four moves to a four-route design recover most of the attainable coverage. An outcome-blind balanced placement certifies 4,879 of 5,880 panels. The best single assignment among all 20,686 labeled designs within the same cost cap certifies 4,904. Choosing a different assignment after inspecting each question's answers would give 5,162.

## Reproduce

From this directory run the following commands with Python 3.10 or later and NumPy.

```sh
python frontier.py --fixture ../multilingual/votes.json.gz --out results
python check_frontier.py --fixture ../multilingual/votes.json.gz --out results
```

The checker counts each allowed budget independently by enumerating labeled vectors. It tests both selected designs on held-out question IDs, then verifies 123,480 question–partition evaluations by recounting ordinary votes with each route failed.

## What the enumeration covers

For each of the 1,024 subsets of ten model slots, treat the chosen slots and every unresolved surviving ballot as rewritable. For each question, its observed plurality leader survives this failure if its number of retained votes exceeds the strongest retained rival plus all rewritable slots. Any other result permits a tie or loss by giving every such slot to that rival. The candidate set contains the ten answer letters. Each candidate has zero votes before observation.

Store one bit per question indicating stability against each subset. A fixed layout's certificate set is the intersection of the bitsets of its occupied routes. Bitsets let all 5,880 questions share the layout search. Enumerate 43,947 set partitions into at most four groups. Each partition in turn enumerates all injections of the occupied groups into the four named routes. The resulting 1,048,576 vectors include plans with empty old routes, unused new routes and swaps between the two original routes. Routes 2 and 3 have distinct names. Swapping those names counts twice in labeled distributions and yields the same certificate. Medians among balanced alternatives use unique partitions.

## Selecting a deployable mapping

The cost cap for transfer was set at four moved slots and two new paths before the multilingual run. Use a subject-stratified split of the 588 underlying source questions. Within each subject, sort by a salted SHA-256 of the subject and original source ID and train on the first half, rounded down. This puts 292 items into training and 296 into evaluation. All ten translations of an original item stay on the same side.

The fitted mapping maximizes coverage on the English training rows alone. Ties favor fewer moves, then the lexicographically smallest route vector in the fixture's sorted model order. The outcome-blind comparator minimizes the sorted descending vector of route loads, then moves, then the same lexicographic route vector. Both choose 3+3+2+2. The gold answer key enters only the reported key-disagreement counts. A positive robustness certificate establishes stability of a panel winner under the declared rewrite policy.

The fitted mapping certifies 2,234 of 2,664 held-out non-English panels. The comparator certifies 2,231. Among the 300 distinct 3+3+2+2 partitions satisfying the same movement limit, the median is 2,234. The paired 95% bootstrap interval for the difference from the comparator runs from −0.34 to +0.56 percentage points. The resampling unit is a held-out source question with its nine non-English translations. The interval describes sensitivity to sampling these questions within this model panel.

## Reading the tables

- `frontier.csv` gives maxima under cumulative caps on new paths and moved slots. `oracle_pooled` is the highest total over the complete fixture from one shared layout. Each `oracle_LANG` separately optimizes a single layout on that language's complete records. Their sum may use different layouts. `clairvoyant_pooled` counts questions certified by at least one allowed layout after observing all outputs. The mean, median and minimum are over all admissible *labeled* layouts for the English fixture and include physically fragile ones. Route vectors follow the order in `meta.json`; read them as strings to preserve leading zeros.
- `partitions.csv.gz` retains a separate row for every unlabeled partition. Mask bit `i` identifies roster entry `i`, with empty masks written as zero. Scores include the pooled fixture, the English training split, and each language's complete fixture. Assigning occupied masks to each distinct subset of labeled routes reconstructs every physical layout and cost without storing repeated copies of the same counts.
- `balanced_distribution.csv` compares outcomes across distinct 3+3+2+2 partitions that meet the four-move limit.
- `transfer.csv` reports eligibility, certifications, key disagreements and discordant pairs for the fitted and outcome-blind assignments by language and split. In those column names `train` means the mapping selected on English training items.
- `paired_invalid.csv` audits a post-hoc Swahili subgroup. Both GPT slots had invalid outputs on 79 Swahili questions. On 57, the other eight ballots were valid and unanimous. Grouping at most two of those eight known ballots per route suffices to certify all 57. The pooled-optimal four-move and five-move plans meet this condition on zero and 57 of these questions respectively. Each plan is optimized independently from the original roster. A five-move budget does not imply a one-edit upgrade from a particular four-move mapping.

A hypothetical route change could alter model outputs, upstream availability, costs and latency. These calculations quantify fixed-output counterfactuals. The logs report neither an injected failure nor a causal link between same-question parser failures.
