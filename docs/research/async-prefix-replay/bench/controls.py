"""Compare full prefix scanning with predetermined, cheaper stopping targets."""
import argparse
from fractions import Fraction
import json
from math import comb, inf, isfinite
from pathlib import Path
from random import Random
from statistics import median

from replay import boundaries, fraction, reference, schedule


def crossing_mass(n, cuts):
    """Exact fair-coin probability of a boundary hit at a permitted prefix."""
    surviving = [1]
    for k in range(1, n+1):
        nxt = [0] * (k+1)
        boundary = cuts.get(k, k+1)
        for w, count in enumerate(surviving):
            if w < boundary:
                nxt[w] += count
            if w+1 < boundary:
                nxt[w+1] += count
        surviving = nxt
    return Fraction(2**n - sum(surviving), 2**n)


def tail_probabilities(k):
    tail = 0
    result = {}
    for w in range(k, -1, -1):
        tail += comb(k, w)
        result[w] = Fraction(tail, 2**k)
    return result


def sparse_binomial_rule(n, points, alpha):
    # Calibrate a common one-sided binomial p-value cutoff against exact joint
    # crossing counts. The points and alpha are fixed before generating trials.
    tails = {k: tail_probabilities(k) for k in points}
    levels = sorted({p for table in tails.values() for p in table.values() if p <= alpha})
    selected = {k:k+1 for k in points}
    for level in levels:
        rule = {k:min((w for w,p in table.items() if p <= level), default=k+1)
                for k,table in tails.items()}
        if crossing_mass(n, rule) > alpha:
            break
        selected = rule
    return selected


class CheckpointGate:
    """Single writer, prespecified count boundaries, immutable terminal labels."""

    def __init__(self, size, cuts):
        self.rows = bytearray(size)
        self.cuts = sorted(cuts.items())
        self.counts = [0] * len(self.cuts)
        self.crossed = False
        self.valid = True

    def observe(self, slot, won):
        if not self.valid:
            raise ValueError('invalid run')
        if type(slot) is not int or not 0 <= slot < len(self.rows):
            raise ValueError('invalid slot')
        if type(won) is not bool:
            raise ValueError('invalid outcome')
        code = 1 + won
        old = self.rows[slot]
        if old and old != code:
            self.valid = False
            raise ValueError('conflicting terminal outcomes')
        if not old:
            self.rows[slot] = code
            if won:
                for i, (k, needed) in enumerate(self.cuts):
                    if slot < k:
                        self.counts[i] += 1
                        if self.counts[i] >= needed:
                            self.crossed = True
        return self.crossed


def first_times(labels, finish, rules):
    # A count threshold at k is known the instant that many of its wins have
    # arrived, even if all other outcomes remain unknown.
    needed = sorted({k for rule in rules.values() for k in rule})
    win_times = {k:sorted(t for i,(won,t) in enumerate(zip(labels,finish)) if i < k and won)
                 for k in needed}
    out = {}
    for name,rule in rules.items():
        out[name] = min((win_times[k][count-1] for k,count in rule.items()
                         if len(win_times[k]) >= count), default=inf)
    return out


def summarize(values, target):
    seen = [v for v in values if isfinite(v)]
    paired = [(v, r) for v,r in zip(values,target) if isfinite(v) and isfinite(r)]
    return {'crossed': fraction(len(seen),len(values)), 'median_ms_among_crossings': median(seen) if seen else None,
            'both_crossed_with_full_prefix': len(paired),
            'crossed_only_this': sum(isfinite(v) and not isfinite(r) for v,r in zip(values,target)),
            'crossed_only_full_prefix': sum(isfinite(r) and not isfinite(v) for v,r in zip(values,target)),
            'median_paired_this_over_full_prefix': round(median(v/r for v,r in paired),4) if paired else None,
            'earlier_than_full_prefix_among_paired': sum(v<r for v,r in paired)}


def run(n, p, window, mode, runs, seed, h, rules):
    rng = Random(seed)
    values = {name:[] for name in ['full_prefix','contiguous',*rules]}
    for _ in range(runs):
        labels = [rng.random()<p for _ in range(n)]
        coins = [rng.random()<p for _ in range(n)]
        jitter = [rng.randrange(1000) for _ in range(n)]
        finish = schedule(labels,coins,jitter,window,mode)
        _, contiguous, envelope = reference(labels,finish,h)
        times = first_times(labels,finish,rules)
        ordered_reports = sorted((t,i) for i,t in enumerate(finish) if isfinite(t))
        for name, cuts in rules.items():
            gate = CheckpointGate(n, cuts)
            observed = next((t for t,i in ordered_reports if gate.observe(i, labels[i])), inf)
            if times[name] != observed:
                raise AssertionError('online checkpoint and order statistic disagree')
        if times['sparse_same_barrier'] < envelope:
            raise AssertionError('subset of prefixes crossed first')
        for k,v in dict(full_prefix=envelope,contiguous=contiguous,**times).items():
            values[k].append(v)
    return {'p':p,'window':window,'service':mode,
            'results':{k:summarize(v,values['full_prefix']) for k,v in values.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed',type=int,default=47912)
    parser.add_argument('--runs',type=int,default=1000)
    args = parser.parse_args()
    n, alpha = 128, Fraction(1,20)
    points = [8,16,32,64,128]
    h = boundaries(n,20)
    rules = {'fixed_binomial':sparse_binomial_rule(n,[n],alpha),
             'sparse_same_barrier':{k:h[k] for k in points},
             'sparse_joint_binomial':sparse_binomial_rule(n,points,alpha)}
    fair = {key:crossing_mass(n,r) for key,r in rules.items()}
    fair['full_prefix'] = crossing_mass(n,{k:h[k] for k in range(1,n+1)})
    doc = {'n':n,'runs_per_case':args.runs,'seed':args.seed,'alpha':float(alpha),'rules':rules,
           'exact_fair_crossing_rates':{k:float(v) for k,v in fair.items()},
           'cases':[run(n,p,w,m,args.runs,args.seed,h,rules)
                    for p in [0.5,0.60,0.75] for w,m in [(32,'fast wins'),(32,'independent'),(128,'independent')]]}
    output = json.dumps(doc,indent=2,allow_nan=False)+'\n'
    if args.out:
        args.out.write_text(output)
    else:
        print(output,end='')


if __name__ == '__main__':
    main()
