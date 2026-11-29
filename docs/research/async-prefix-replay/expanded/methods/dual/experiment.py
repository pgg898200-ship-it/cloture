"""Paired decision times for one finite, frozen, ordered crossing event."""
from argparse import ArgumentParser
from bisect import bisect_left, insort
from collections import defaultdict
import heapq
import json
from math import ceil, inf, isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.replay import boundaries, fraction
from dual.gate import DualGate


def full_oracle(labels, finish, h):
    # A prefix becomes impossible upon its (k-h+1)-th observed loss.
    # All prefixes must be impossible to resolve NO; a single prefix suffices for YES.
    wins = []
    losses = []
    yes, no = inf, 0
    crossed = False
    for k, (won, time) in enumerate(zip(labels, finish), 1):
        insort(wins if won else losses, time)
        if len(wins) >= h[k]:
            crossed = True
            yes = min(yes, wins[h[k] - 1])
        losses_needed = k - h[k] + 1
        if losses_needed > 0:
            stop = losses[losses_needed-1] if len(losses) >= losses_needed else inf
            no = max(no, stop)
    return crossed, yes, no


def contiguous(labels, finish, h):
    # Strong contiguous baseline: after each prefix it also evaluates
    # impossibility with every later slot assumed to win.
    n = len(labels)
    time = wins = 0
    if h[n] > n:
        return False, 0
    for k, (won, t) in enumerate(zip(labels, finish), 1):
        wins += won
        time = max(time, t)
        if wins >= h[k]:
            return True, time
        if wins + n - k < h[n]:
            return False, time
    raise AssertionError('full stream must settle')


def reports(labels, jitter, coins, window, mode, lost_first):
    free = [0] * window
    result = []
    for slot, (won, j, coin) in enumerate(zip(labels, jitter, coins)):
        if mode == 'fast wins':
            fast = won
        elif mode == 'fast losses':
            fast = not won
        elif mode == 'independent':
            fast = coin
        else:
            fast = True
        elapsed = 1000 if mode == 'equal' else ((1000 if fast else 4000) + j)
        end = heapq.heappop(free) + elapsed
        if lost_first and slot == 0:
            end = inf
        heapq.heappush(free, end)
        result.append(end)
    return result


def bucketed(labels, events, h, edges, fallback):
    # Forget within-bin slot identities for the bound. For YES, wins last
    # minimizes every prefix. For NO, possible wins first maximizes every prefix.
    lower = [0] * len(edges)
    upper = [b-a for a,b in zip([0]+edges,edges)]
    for t, slot in events:
        j = bisect_left(edges, slot + 1)
        if labels[slot]:
            lower[j] += 1
        else:
            upper[j] -= 1
        left = wins = possible = 0
        can_cross = False
        for k, known_here, possible_here in zip(edges,lower,upper):
            wins += known_here
            if wins >= h[k]:
                return True, t
            peak = left + possible_here
            possible += possible_here
            if peak and possible >= h[peak]:
                can_cross = True
            left = k
        if not can_cross:
            return False, t
    return fallback


def trial(labels, finish, h, threshold):
    events = sorted((t,slot) for slot,t in enumerate(finish) if isfinite(t))
    truth, yes, no = full_oracle(labels, finish, h)
    exact = min(yes,no)
    actual = DualGate(len(labels), threshold)
    status, measured = actual.decision, 0
    if status is None:
        measured = inf
        for position, (t, slot) in enumerate(events, 1):
            status = actual.observe(slot,labels[slot])
            if status is not None:
                measured = t
                break
    if measured != exact or (status is not None and status != truth):
        raise AssertionError(('oracle', truth, yes, no, status, measured))

    all_done = max(finish)
    if isfinite(all_done):
        fallback = (truth, all_done)
    else:
        fallback = (None, inf)
    comparisons = {'all': fallback, 'yes_or_all': (truth,min(yes,all_done)),
                   'contiguous_both':contiguous(labels,finish,h),
                   'one_bin':bucketed(labels,events,h,[len(labels)],fallback),
                   'five_bins':bucketed(labels,events,h,[8,16,32,64,128],fallback)}
    # Exact rescans at a coarser cadence preserve the trigger event.
    # At all-done, both comparators evaluate immediately.
    if measured == 0:
        every_eight = poll_second = 0
    elif isfinite(measured):
        next_batch = 8 * ((position + 7) // 8)
        every_eight = events[next_batch-1][0] if next_batch <= len(events) else all_done
        poll_second = min(all_done, 1000 * ceil(measured / 1000))
    else:
        every_eight = poll_second = inf
    comparisons['rescan_every_8_reports'] = (truth,every_eight)
    comparisons['rescan_every_second'] = (truth,poll_second)
    data = {'dual': exact}
    for key, (result,time) in comparisons.items():
        if time < exact or (isfinite(time) and result != truth):
            raise AssertionError((key, result, time, truth, exact))
        data[key] = time
    return truth, data


def describe(times, gold):
    resolved = [t for t in times if isfinite(t)]
    pairs = [(t, g) for t,g in zip(times,gold) if isfinite(t) and isfinite(g)]
    return {'resolved': fraction(len(resolved),len(times)),
            'median_ms_if_resolved': median(resolved) if resolved else None,
            'p90_ms_if_resolved': sorted(resolved)[ceil(.9*len(resolved))-1] if resolved else None,
            'jointly_resolved_with_dual':len(pairs),
            'median_paired_baseline_over_dual':round(median(t/g for t,g in pairs),4) if pairs else None,
            'strictly_later_than_dual': sum(t>g for t,g in pairs)}


def run(n,threshold,p,mode,window,lost,runs,seed):
    rng = Random(seed)
    h = boundaries(n, threshold)
    out = {k:defaultdict(list) for k in ('all','yes','no')}
    for _ in range(runs):
        labels = [rng.random() < p for _ in range(n)]
        coins = [rng.random() < p for _ in range(n)]
        jitter = [rng.randrange(1000) for _ in range(n)]
        finish = reports(labels,jitter,coins,window,mode,lost)
        truth,times = trial(labels,finish,h,threshold)
        for method,t in times.items():
            out['yes' if truth else 'no'][method].append(t)
            out['all'][method].append(t)
    counts = {group:len(methods['dual']) for group,methods in out.items()}
    return {'p':p, 'service':mode,'workers':window,'lost_first':lost,'run_counts':counts,
            'results':{group:{k:describe(v,methods['dual']) for k,v in methods.items()}
                       for group,methods in out.items() if counts[group]}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=1000)
    parser.add_argument('--seed',type=int,default=47912)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    cases = [(p,mode,32,False) for p in (.25,.5,.6,.75)
             for mode in ('fast wins','fast losses','independent')]
    cases += [(.5,'equal',128,False),(.5,'independent',1,False),
              (.5,'independent',128,False),(.5,'independent',32,True),
              (.75,'independent',32,True)]
    output = json.dumps({'n':128,'threshold':20,'runs_per_case':args.runs,'seed':args.seed,
                         'cases':[run(128,20,*case,args.runs,args.seed) for case in cases]},
                        indent=2,allow_nan=False)+'\n'
    if args.out:
        args.out.write_text(output)
    else:
        print(output,end='')


if __name__ == '__main__':
    main()
