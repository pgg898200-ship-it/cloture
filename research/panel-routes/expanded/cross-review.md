# Reciprocal review of the arrival-order study

I checked the claim that monitoring every precommitted prefix can accelerate a decision. The word “decision” needs an explicit target. The exact monitor can report a different named winner from the ordinary launch-order stopping rule even when both see the same fixed roster and immutable answers.

**Counterexample reproduced with the study's own boundary.** Take 128 binary slots. Slots 1–8 vote B and slots 9–128 vote A. Under the released 16-stake ASC-D boundary, h(8)=8 and h(36)=28. FIFO stops on B at slot 8. Deliver slots 9–36 before any earlier answer. The 28 A votes guarantee an A crossing at prefix 36 whatever the missing eight will say. Both the reference tree and PackedBlocks return A at report 28. The reports so far are also compatible with all eight earlier slots voting A, so the original FIFO winner remains undetermined at that instant. This concerns the identity of an action. Certifying an anytime crossing for a named direction can still be valid with its stated error control.

I separately compared the **returned labels**, which the assertions in expanded/monitor/replay.py do not compare. There were zero FIFO/PackedBlocks label differences in the 58 pinned METR model/suite groups (53 crossings) and zero in the 6,144 supplied synthetic schedules (5,162 crossings, paired schedules share seeds). Those checks support the reported availability comparison on the selected data. A system requiring the literal first sequential terminal action needs a stronger condition before dispatch. A downstream reader should see both the empirical zero and the deterministic counterexample before interpreting these availability gains as transparent speedups.

To reproduce the counterexample, from expanded/monitor run

```python
from replay import hvals, monitor

votes = [1] * 8 + [0] * 120  # B=1, A=0
assert (hvals(128)[8], hvals(128)[36]) == (8, 28)
for method in ("full", "block16"):
    for order in (range(128), [*range(8, 128), *range(8)]):
        state = monitor(128, method)
        for count, slot in enumerate(order, 1):
            decision = state.observe(slot, votes[slot])
            if decision is not None:
                print(method, count, decision)
                break
```

The review was returned to the authors of the companion study within the same project. [Arrival-order study](https://github.com/pgg898200-ship-it/cloture/pull/1)
