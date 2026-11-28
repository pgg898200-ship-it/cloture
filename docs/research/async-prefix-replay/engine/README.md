# An asynchronous prefix gate

Give every trial in a fixed batch a permanent slot numbered from zero. Deliver one Boolean outcome per trial to a single serialized reducer. The arrival order can depend arbitrarily on the outcomes. Retries must refer to the same logical trial and the same immutable terminal value.

```python
from engine.gate import PrefixGate

gate = PrefixGate(16, threshold=20)
for slot in range(1, 11):
    gate.observe(slot, True)

assert gate.certificate() == (11, 10)
```

Slot zero is still pending. Even if it loses, ten wins in the following slots take the capital to `3**10 / 2**11`, which exceeds 20. A caller can check a certificate by recounting positive, unique slots in the indicated prefix from its own immutable event log and comparing `3**wins >= threshold << length`. Deliveries repeated with the same value have no effect. A conflicting value raises and invalidates this reducer instance. An invalidation cannot undo an action already taken.

## What the crossing establishes

For complete outcomes, let `w(k)` be the number of wins in the first `k` trials. Start with one unit of capital and multiply by 3/2 on a win and 1/2 on a loss. The capital at logical step `k` is `3**w(k) / 2**k`. The statistical null requires the probability of winning given the past in this fixed ordering to be at most 1/2 for every trial. An overall mean of one half across a batch is insufficient. More precisely the conditional expected next multiplier is `1/2 + P(win | past) <= 1`. Ville’s inequality therefore bounds the probability of ever reaching integer threshold `T` by `1/T`.

The reducer assigns every pending slot its worst multiplier. If its lower bound crosses for a prefix, that same prefix crosses in every completion of the missing outcomes. Conversely, if its lower bound has never crossed in any prefix, assigning every pending slot a loss is a completion with no crossing. This proves exactness for deciding whether *all binary completions force this particular ordered test to cross*. The all-loss completion need not be feasible under additional application constraints. Alternative statistical tests can make different decisions.

Statistical use requires a run identifier, a fixed rule for scoring a logical trial and an ordered manifest fixed before outcomes. Waiting forever for a missing slot is allowed. A timeout, retry or crash needs a declared outcome policy that preserves the stated null. For actions, ensure trusted immutable terminal outcomes, durable event identity, serialized reduction and a separate idempotent action record. The reference reducer has in-memory process scope and can be rebuilt by replay. It supplies a crossing decision and does not model action delivery, prevent repeated testing across fresh runs or establish that the null fits the application.

## Index and cost

At each prefix `k`, let `h(k)` be the smallest integer exponent for which `3**h(k) >= T * 2**k`. Slot `k-1` stores `known_win - (h(k) - h(k-1))`. A segment tree maintains the total and greatest nonempty prefix sum over each contiguous interval. The root checks all prefixes at once against `h(0)`. Zero padding repeats the final real prefix sum, so descending to the earliest crossing returns a real prefix.

The construction takes one fixed-precision interval update per slot, with an exact big-integer fallback if the interval straddles a decision boundary. Each interval encloses the ratio `3**h(k)/(T*2**k)` using integer floor and ceiling, as shown in the source. The tree uses linear space. Recording a new win or finding the first witness costs O(log n). Recording a loss, replaying a duplicate and querying `crossed` cost O(1). Counting wins for the optional certificate costs O(k). With 4-byte signed integers, the two arrays and the status buffer together occupy `16 * next_power_of_two(n) + n` bytes, excluding Python object overhead.

Run the independent exhaustive and regression tests with `python -m unittest discover -s engine -v` from the package root.
