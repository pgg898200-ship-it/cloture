# When can a fixed batch stop?

Fix the order of a roster before any outcomes arrive. After the first `k` slots, the specified test with `w` wins and `k-w` losses has capital `3**w / 2**k`. Answer YES if every completion of the pending slots crosses the threshold somewhere, NO if no completion crosses before the roster ends, and WAIT otherwise. Reordering wall-clock arrivals cannot change the meaning of a slot.

Evaluate two walks in logical order. The lower walk treats every missing slot as a loss. The upper walk treats every missing slot as a win. A lower crossing suffices for YES, and an upper miss suffices for NO. Every other partial roster has a completion of each type. This follows from monotonicity in every slot. NO applies only to this finite test. The statistical interpretation of YES additionally requires the original conditional null. For threshold `T`, the chance of a crossing is at most `1/T` when each logical next trial has conditional win probability at most 1/2. These monitors perform no network I/O or agent inference.

## Two exact implementations

```python
from scale2.sparse_gate import SparseGate

g = SparseGate(10**12, threshold=20)
g.observe(10**12 - 1, False)
for i in range(1, 11):
    g.observe(i, True)
assert g.status == "YES"
assert g.yes_witness() == (11, 10)
```

In this example the first job remains pending. Ten observed wins among the first eleven give a lower capital of `3**10 / 2**11`. Both gates take fixed logical slot IDs and terminal Booleans. Identical retries are idempotent, while conflicting outcomes invalidate all further queries. In-process state requires a single writer. A dispatcher must independently bind run identities, immutable assignments and scores, durable replay, and action delivery.

Let `h(k)` be the least integer `w` with `3**w >= T*2**k`. Each difference `h(k)-h(k-1)` is zero or one. Crossing means a prefix reaches `wins-h(k) >= 0`.

**Packed index.** Keep bitmaps for known wins, possible wins and the changes in `h(k)`. Summarize every 128 slots by its total increment and maximum prefix sum. A 64 KiB table gives the maximum over eight slots for each pair of outcome and barrier bytes. A binary tree merges adjacent summaries using `peak(AB) = max(peak(A), total(A)+peak(B))`. A report changes at most one of the two trees. At ten million slots the three bitmaps and four signed-integer array buffers occupy 7,944,304 bytes (with 4-byte integers), in addition to the shared table, Python objects and interpreter. Setup visits every slot. Update costs O(16 + log(number of blocks)). A YES witness finds its earliest prefix in O(log(number of blocks) + 128) steps, then scans the packed wins through that prefix to report the count.

**Sparse index.** Only two kinds of position can determine the answer. On the lower walk, a crossing can first occur when a known win arrives in logical order. At its zero-based slot `i`, the surplus is `1 + (# earlier known wins) - h(i+1)`. On the upper walk, between known losses every slot is a possible win, so the surplus never decreases. Its maximum is achieved immediately before some known loss or at the roster end. Just before a known loss at zero-based slot `i`, the surplus is `i - (# earlier known losses) - h(i)`. At the end it is `N - (# known losses) - h(N)`. These formulas cover the empty run of wins before a loss at slot zero.

Store the known wins and losses in separate AVL trees ordered by slot. Each node keeps its local candidate, its subtree size, and the maximum candidate over that subtree after correcting for rank within it. Joining a right subtree adds the count of entries preceding it for the win tree, or subtracts it for the loss tree. This gives O(log m) comparisons and tree operations per report, O(1) decision queries, O(log m) YES witness lookup, and O(m) live records for `m` unique reports. No array or setup loop depends on the roster length. The Python implementation supports sizes below `2**63`. Arithmetic cost also depends on the bit length of the positions, threshold and precision needed to isolate an integer crossing boundary.

The sparse index computes `ceil((ln T + k ln 2)/ln 3)` on demand. It brackets correctly rounded standard-library decimal logarithms with adjacent decimal values, converts bounds to integer fractions with outward rounding, and returns a ceiling only when both endpoints agree. Ambiguous bounds trigger doubled precision. At `k=0` it uses exact integer powers. At `k>0`, `T*2**k` is even and `3**w` is odd, so an exact integer boundary is impossible and refinement terminates mathematically. The tests include thresholds within one of enormous power boundaries, forcing refinement. Extreme inputs can cost more time and memory.

## Reproduce

Run at the root of the research bundle (it also contains `engine/gate.py` and the dense reference in `dual/gate.py`).

```bash
python -m unittest scale2.test_dual_gate scale2.test_sparse_gate -v
python -m scale2.scale_bench --methods packed buffered sparse scan dense --out scale2/scale.json
python -m scale2.scale_bench --size 1000000000000 --methods sparse --out scale2/trillion.json
```

The default workload uses an injective arithmetic permutation to submit 100,000 unique reports against a ten-million-slot fixed roster, with alternating outcomes in logical order. Each timed update includes event generation, validation where implemented, the decision, and recording its status. The scalar rescan runs three reports since every report scans all ten million slots. The buffered comparator drains the contiguous prefix, retains observed later results, and detects futility from the all-win suffix of that prefix. It receives the same distinct input sequence. It ignores out-of-order evidence until the gaps close and does not implement conflict detection. The dense exact reference runs at one million slots. The ten-million reference run was terminated by signal 9 during setup; its arrays alone require 556,870,912 bytes. Peak RSS includes the interpreter. The permutation workload stays in WAIT, so these timings measure monitor maintenance, not decision latency or saved work. The complete per-trial JSON files contain elapsed wall and CPU times for each fresh Linux process.

## Measured cost

Medians from three fresh Python 3.12.14 processes on the shared Linux host. CPU time excludes time waiting for the host scheduler. Wall throughput includes it and varied substantially between runs. RSS is whole-process peak in MiB. All methods received the same start of the permutation at each horizon.

| Reducer | Fixed slots | Reports per run | Setup CPU s | Reporting CPU s | Reports/wall s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed dual | 10 million | 100,000 | 2.849 | 1.525 | 16,013 | 17.6 |
| Sparse dual | 10 million | 100,000 | 0.002 | 1.796 | 10,432 | 32.6 |
| Buffered contiguous prefix | 10 million | 100,000 | 1.903 | 0.060 | 258,376 | 29.1 |
| Full dual counter scan | 10 million | 3 | 1.783 | 3.323 | 0.137 | 29.1 |
| Dense dual reference | 1 million | 100,000 | 1.016 | 1.365 | 12,960 | 44.4 |
| Sparse dual | 1 trillion | 100,000 | 0.003 | 2.521 | 5,378 | 33.3 |
| Sparse contiguous prefix | 1 trillion | 100,000 | 0.002 | 0.058 | 418,083 | 20.5 |

The last comparator uses a dictionary and computes the boundary only as the contiguous prefix advances. It handles the trillion-slot horizon easily. Earlier decisions across holes require maintaining additional information, which costs memory and CPU per delivery. Use `python -m scale2.scale_bench --size 1000000000000 --methods sparse_buffered --out scale2/trillion-buffered.json` for that control.
