"""Single-process CPython throughput for a fixed manifest and shuffled completions."""
import argparse
import gc
import json
import platform
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.gate import PrefixGate, _barrier_steps


class BufferedPrefix:
    """Lower-overhead comparison using the same exact boundary generator."""
    def __init__(self, n, threshold=20):
        self.rows = bytearray(n)
        self.front = 0
        self.steps = _barrier_steps(n, threshold)
        self.margin = 0
        power = 1
        while power < threshold:
            self.margin -= 1
            power *= 3
        self.crossed = False
        self.valid = True

    def observe(self, slot, won):
        if not self.valid:
            raise ValueError('conflicting terminal outcomes')
        if type(slot) is not int or not 0 <= slot < len(self.rows) or type(won) is not bool:
            raise ValueError('invalid observation')
        code = 1 + won
        old = self.rows[slot]
        if old and old != code:
            self.valid = False
            raise ValueError('conflicting terminal outcomes')
        self.rows[slot] = code
        while self.front < len(self.rows) and self.rows[self.front]:
            self.margin += self.rows[self.front] - 1 - next(self.steps)
            self.crossed |= self.margin >= 0
            self.front += 1
        return self.crossed


def measure(n, repeats):
    slots = list(range(n))
    Random(19203).shuffle(slots)
    metrics = {}
    for cls in (BufferedPrefix, PrefixGate):
        metrics[cls.__name__] = measure_stream(n, slots, cls, repeats)
    return {'slots': n, 'reducers': metrics}


def measure_stream(n, slots, cls, repeats):
    init, update = [], []
    for _ in range(repeats):
        gc.collect()
        start = perf_counter()
        gate = cls(n, 20)
        ready = perf_counter()
        # Every other worker wins, so no logical prefix reaches the threshold.
        for slot in slots:
            if gate.observe(slot, slot % 2 == 0):
                raise AssertionError('unexpected crossing')
        done = perf_counter()
        init.append(ready - start)
        update.append(done - ready)
        del gate
    return {'init_seconds': init, 'observe_seconds': update,
            'median_observations_per_second': round(n / median(update))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[100_000, 1_000_000])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = {'python': sys.version, 'machine': platform.machine(),
              'repeats': args.repeats, 'runs': [measure(n, args.repeats) for n in args.sizes]}
    output = json.dumps(result, indent=2) + '\n'
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end='')
