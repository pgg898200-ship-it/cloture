"""Replay a fixed sequence of logical Bernoulli trials on a parallel worker pool."""
import argparse
from bisect import insort
import heapq
import json
from fractions import Fraction
from math import comb, inf, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.gate import PrefixGate


def boundaries(n, threshold):
    """Small-horizon reference, exact arbitrary-precision integers."""
    wins = 0
    power = 1
    result = [None]
    for k in range(1, n + 1):
        while power < threshold * (1 << k):
            power *= 3
            wins += 1
        result.append(wins)
    return result


def exact_null(n, threshold):
    """Count fair binary sequences that cross at least once before horizon n."""
    h = boundaries(n, threshold)
    surviving = [1]
    for k in range(1, n+1):
        following = [0] * (k+1)
        for w, sequences in enumerate(surviving):
            if w < h[k]:
                following[w] += sequences
            if w+1 < h[k]:
                following[w+1] += sequences
        surviving = following
    # Full-window, strictly faster positives: all wins arrive first.
    all_wins_boundary = next((k for k in range(1, n+1) if k >= h[k]), n+1)
    ordered = Fraction(2**n - sum(surviving), 2**n)
    arrival = Fraction(sum(comb(n, k) for k in range(all_wins_boundary, n+1)), 2**n)
    return {'full_logical': str(ordered), 'full_logical_decimal': float(ordered),
            'full_window_fast_wins_arrival': str(arrival),
            'full_window_fast_wins_non_crossing': str(1 - arrival),
            'minimum_consecutive_wins': all_wins_boundary}


def schedule(labels, service_coins, jitter, window, mode):
    # Fixed FIFO queue and logical IDs. Scheduling continues after a hypothetical
    # stop so that all methods see exactly the same event stream.
    free = [0] * window
    finish = []
    for i, label in enumerate(labels):
        start = heapq.heappop(free)
        quick = label if mode == 'fast wins' else service_coins[i]
        elapsed = (1000 if quick else 4000) + jitter[i]
        end = inf if i == 0 and mode == 'lost slot 0' else start + elapsed
        heapq.heappush(free, end)
        finish.append(end)
    return finish


def reference(labels, finish, h):
    # Independent offline oracle. At prefix k, the earliest certificate is
    # exactly the arrival of its h[k]-th win. Missing labels arrive at infinity.
    wins_by_time = []
    latest = 0
    best = contiguous = inf
    full_crossed = False
    for k, (won, t) in enumerate(zip(labels, finish), 1):
        latest = max(latest, t)
        if won:
            insort(wins_by_time, t)
        if len(wins_by_time) >= h[k]:
            full_crossed = True
            best = min(best, wins_by_time[h[k] - 1])
            contiguous = min(contiguous, latest)
    return full_crossed, contiguous, best


def online(labels, finish, h, threshold):
    gate = PrefixGate(len(labels), threshold)
    completion = envelope = inf
    finished = wins = 0
    for t, i in sorted((t, i) for i, t in enumerate(finish) if isfinite(t)):
        finished += 1
        wins += labels[i]
        if wins >= h[finished]:
            completion = min(completion, t)
        if envelope == inf and gate.observe(i, labels[i]):
            envelope = t
    return completion, envelope


def fraction(x, n):
    z = 1.959963984540054
    p = x / n
    divisor = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / divisor
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / divisor
    return {'count': x, 'rate': round(p, 6),
            'wilson95': [round(max(0, middle-radius), 6), round(min(1, middle+radius), 6)]}


def run(p, window, mode, n, runs, seed, threshold):
    rng = Random(seed)
    h = boundaries(n, threshold)
    full = raw = ordered = safe = strictly_earlier = 0
    paired = []
    safe_times = []
    ordered_times = []
    for _ in range(runs):
        labels = [rng.random() < p for _ in range(n)]
        coins = [rng.random() < p for _ in range(n)]
        jitter = [rng.randrange(1000) for _ in range(n)]
        finish = schedule(labels, coins, jitter, window, mode)
        all_crossed, ordered_t, oracle_t = reference(labels, finish, h)
        raw_t, envelope_t = online(labels, finish, h, threshold)
        if envelope_t != oracle_t or envelope_t > ordered_t:
            raise AssertionError((envelope_t, oracle_t, ordered_t))
        if mode != 'lost slot 0' and bool(all_crossed) != isfinite(envelope_t):
            raise AssertionError('complete-data crossing disagrees')
        full += all_crossed
        raw += isfinite(raw_t)
        ordered += isfinite(ordered_t)
        safe += isfinite(envelope_t)
        if isfinite(envelope_t):
            safe_times.append(envelope_t)
        if isfinite(ordered_t):
            ordered_times.append(ordered_t)
            paired.append(ordered_t / envelope_t)
            strictly_earlier += envelope_t < ordered_t
    return {
        'p': p, 'window': window, 'service': mode, 'runs': runs,
        'full_logical_crossing': fraction(full, runs),
        'arrival_crossing': fraction(raw, runs),
        'contiguous_crossing': fraction(ordered, runs),
        'envelope_crossing': fraction(safe, runs),
        'contiguous_median_ms_among_crossings': median(ordered_times) if ordered_times else None,
        'envelope_median_ms_among_crossings': median(safe_times) if safe_times else None,
        'median_paired_contiguous_over_envelope': round(median(paired), 4) if paired else None,
        'strictly_earlier_among_paired': fraction(strictly_earlier, len(paired)) if paired else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=47912)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    n, threshold = 128, 20
    cases = [(0.5, 1, 'fast wins'), (0.5, 4, 'fast wins'), (0.5, 32, 'fast wins'),
             (0.5, 128, 'fast wins'), (0.5, 128, 'independent'),
             (0.75, 1, 'fast wins'), (0.75, 4, 'fast wins'), (0.75, 32, 'fast wins'),
             (0.75, 128, 'fast wins'), (0.75, 128, 'independent'), (0.75, 32, 'lost slot 0')]
    doc = {'n': n, 'threshold': threshold, 'seed': args.seed,
           'duration_units': 'synthetic milliseconds', 'exact_fair_null': exact_null(n, threshold),
           'cases': [run(p, w, m, n, args.runs, args.seed, threshold) for p, w, m in cases]}
    output = json.dumps(doc, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
