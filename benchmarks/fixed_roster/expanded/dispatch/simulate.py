"""Run the preregistered paired bounded-worker simulations. Python 3.12, NumPy."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
from heapq import heapify, heappop, heappush
import io
import json
from math import comb
from pathlib import Path
import platform
from time import perf_counter
from random import Random
from statistics import median
import sys

import numpy as np

METRICS = ("started", "arrivals", "seconds", "committed", "consumed")
METHODS = ("partial", "complete", "exact")
CAPACITIES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 700)
FIELDS = ["condition", "panel", "lanes", "seed", "method", "verdict", "wrong", *METRICS]


def cutoffs(n, source_root):
    sys.path.insert(0, str(source_root))
    from anytime import AnytimePlan
    plan = AnytimePlan(n, range(1,n+1))
    for boundary, limits in [(n//2, plan.yes_cutoffs), ((n-1)//2, plan.no_cutoffs)]:
        alts = sorted({max(boundary+1, round(n*p/100)) for p in (51,55,65,80,95)})
        def crosses(k, x):
            if x<0 or x>k:
                return False
            if x>boundary:
                return True
            if k-x>n-boundary:
                return False
            def mass(total):
                return comb(total,x)*comb(n-total,k-x)
            return sum(mass(a) for a in alts) >= 100*len(alts)*mass(boundary)
        for k,x in enumerate(limits,1):
            assert x == k+1 or crosses(k,x), (k,x)
            assert not crosses(k,x-1), (k,x-1)
    return np.array(plan.yes_cutoffs), np.array(plan.no_cutoffs)


def event_stream(durations, lanes):
    n = len(durations)
    queue = [(float(durations[i]), i) for i in range(lanes)]
    heapify(queue)
    times = np.empty(n)
    rank = np.empty(n, dtype=int)
    consumed = np.empty(n)
    # Integral of the number of occupied lanes until the decision time.
    previous = total = 0.
    for j in range(n):
        busy = len(queue)
        elapsed, r = heappop(queue)
        total += (elapsed-previous)*busy
        times[j], rank[j], consumed[j] = elapsed, r, total
        previous = elapsed
        nxt = j+lanes
        if nxt<n:
            heappush(queue,(elapsed+durations[nxt],nxt))
    return times, rank, consumed


def stopping_counts(votes, rank, yes_cut, no_cut):
    n = len(votes)
    counts = np.arange(1,n+1)
    arrival = np.empty(n, dtype=int)
    arrival[rank] = counts
    # For every fully observed prefix, its earliest wall-clock witness is
    # the maximum arrival rank within it. Choose the earliest eligible witness.
    prefix_ends = np.maximum.accumulate(arrival)
    y = np.cumsum(votes)
    z = counts-y
    def earliest(candidates):
        return int(candidates.min()) if candidates.size else n+1
    def pick(first_yes, first_no):
        # At a first crossing, that receipt added evidence for only its side.
        assert first_yes != first_no and min(first_yes,first_no) <= n
        return min(first_yes,first_no), int(first_yes<first_no)

    arrived_yes = np.cumsum(votes[rank])
    exact_y = earliest(counts[arrived_yes>n//2])
    exact_n = earliest(counts[counts-arrived_yes>=n-n//2])
    exact = pick(exact_y,exact_n)
    eligible=(y>=yes_cut) | (z>=no_cut)
    first_full=earliest(prefix_ends[eligible])
    if exact[0]<=first_full:
        complete=exact
    else:
        # Closing one hole can reveal certificates in both directions at
        # different prefixes. Match the reference's shortest-prefix priority.
        earliest_prefix=int(np.flatnonzero(eligible & (prefix_ends==first_full))[0])
        complete=(first_full,int(y[earliest_prefix]>=yes_cut[earliest_prefix]))

    def partial_side(k):
        eligible = arrival<=k
        y = np.cumsum(eligible & votes)
        z = np.cumsum(eligible & ~votes)
        # The terminal prefix covers the deterministic quorum too.
        return bool((y>=yes_cut).any()), bool((z>=no_cut).any())
    lo, hi = 0, complete[0]
    while hi-lo>1:
        mid = (hi+lo)//2
        ey,en = partial_side(mid)
        if ey or en:
            hi=mid
        else:
            lo=mid
    ey,en = partial_side(hi)
    assert ey != en
    return {"partial":(hi,int(ey)), "complete":complete, "exact":exact}


def replay(data, seeds, lanes, source_root, raw):
    yes_cut,no_cut=cutoffs(700,source_root)
    # Extractions are one directory per prompt regime, one CSV per model/run.
    files = sorted(data.glob('*/*.csv'))
    expected = {
        (condition, model+'-run'+str(run))
        for condition in ('single_prompt','split_prompt','qa_tfas_optimized_sol')
        for model in ('gemini_3_7_flash','luna','mini','terra') for run in (1,2,3)
    }
    found = {(path.parent.name,path.stem) for path in files}
    if found != expected:
        raise ValueError(f"Expected the 36 published panels; missing={sorted(expected-found)}, extra={sorted(found-expected)}")
    identity = []
    for path in files:
        condition, panel = path.parent.name,path.stem
        with path.open() as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r:int(r['instance_id']))
        if [r['instance_id'] for r in rows] != [str(i) for i in range(700)]:
            raise ValueError(f"Incomplete or duplicate roster in {path}")
        if any(r['resolved'] not in ('0','1') for r in rows):
            raise ValueError(f"Invalid binary task score in {path}")
        vote = np.array([int(r['resolved']) for r in rows],dtype=bool)
        duration = np.array([float(r['elapsed_seconds']) for r in rows])
        if min(duration)<0 or not np.isfinite(duration).all():
            raise ValueError(f"Invalid service time in {path}")
        truth = int(2*sum(vote)>len(vote))
        identity.append(dict(condition=condition,panel=panel,n=700,yes=int(sum(vote)),
                             total_service_seconds=float(duration.sum())))
        for seed in range(seeds):
            order = Random(f'bounded-v1/{panel}/{seed}').sample(range(700),700)
            votes, durations=vote[order],duration[order]
            committed = np.cumsum(durations)
            for c in lanes:
                times,rank,consumed = event_stream(durations,c)
                stop = stopping_counts(votes,rank,yes_cut,no_cut)
                p,f,e=(stop[m][0] for m in METHODS)
                assert p<=f<=e and (c!=1 or p==f)
                assert stop['exact'][1] == truth
                for method,(arrived,decision) in stop.items():
                    launched = min(len(votes),c+arrived-1)
                    t=times[arrived-1]
                    use=consumed[arrived-1]
                    work=committed[launched-1]
                    assert use<=work+1e-6*work
                    raw.writerow((condition,panel,c,seed,method,decision,int(decision!=truth),
                                  launched,arrived,t,work,use))
    return identity


class Group:
    def __init__(self):
        self.n = 0
        self.totals={m:{k:0 for k in ('wrong',*METRICS)} for m in METHODS}
        self.gains={other:{k:[] for k in METRICS} for other in METHODS[1:]}
        self.truth_differences={other:[0,0] for other in METHODS[1:]}

    def add(self, values):
        self.n+=1
        p=values['partial']
        for m,v in values.items():
            t=self.totals[m]
            for k in t:
                t[k]+=v[k]
            if m=='partial':
                continue
            for k in METRICS:
                gain = 0 if v[k]==p[k] else 1-p[k]/v[k]
                self.gains[m][k].append(gain)
            self.truth_differences[m][0]+=int(v['wrong']<p['wrong'])
            self.truth_differences[m][1]+=int(v['wrong']>p['wrong'])

    def row(self,condition,panel,lanes,other):
        lhs=self.totals['partial']
        rhs=self.totals[other]
        row=dict(condition=condition,panel=panel,lanes=lanes,comparator=other,
                 schedules=self.n,partial_errors=lhs['wrong'],comparator_errors=rhs['wrong'],
                 only_partial_wrong=self.truth_differences[other][0],
                 only_comparator_wrong=self.truth_differences[other][1])
        for k in METRICS:
            dist=self.gains[other][k]
            row.update({k+'_partial_total':round(lhs[k],5), k+'_comparator_total':round(rhs[k],5),
                        k+'_savings':round(1-lhs[k]/rhs[k],8) if rhs[k] else 0.,
                        k+'_median_savings':round(median(dist),8),
                        k+'_min_savings':round(min(dist),8),
                        k+'_max_savings':round(max(dist),8),
                        k+'_wins':sum(x>0 for x in dist),k+'_ties':sum(x==0 for x in dist),
                        k+'_losses':sum(x<0 for x in dist)})
        return row


def write_summary(raw, summary):
    grouped=defaultdict(Group)
    with gzip.open(raw,'rt') as f:
        reader=csv.DictReader(f)
        for p in reader:
            rows=(p,next(reader),next(reader))
            condition,panel=p['condition'],p['panel']
            lanes=int(p['lanes'])
            values={r['method']:{k:float(r[k]) if k in ('seconds','committed','consumed') else int(r[k])
                                 for k in ('wrong',*METRICS)} for r in rows}
            assert list(values)==list(METHODS)
            keys=[(condition,panel,lanes),(condition,'ALL',lanes),('ALL','ALL',lanes)]
            if condition!='single_prompt':
                keys.append(('HELD_OUT','ALL',lanes))
            for key in keys:
                grouped[key].add(values)
    records=[v.row(*k,m) for k,v in sorted(grouped.items()) for m in METHODS[1:]]
    with summary.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=records[0])
        out.writeheader()
        out.writerows(records)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('dataset',type=Path,help='directory containing one directory per condition')
    ap.add_argument('--seeds',default=100,type=int)
    ap.add_argument('--lanes',default=CAPACITIES,type=int,nargs='+')
    ap.add_argument('--study',default=Path(__file__).resolve().parents[2],type=Path)
    ap.add_argument('--output',default=Path(__file__).parent,type=Path)
    args=ap.parse_args()
    if args.seeds<=0 or not all(0<c<=700 for c in args.lanes):
        ap.error('expected positive seed count and capacities between 1 and 700')
    args.output.mkdir(exist_ok=True,parents=True)
    before=perf_counter()
    raw=args.output/'schedules.csv.gz'
    with raw.open('wb') as handle, gzip.GzipFile(filename='',fileobj=handle,mode='wb',mtime=0) as gz:
        with io.TextIOWrapper(gz, newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(FIELDS)
            identities=replay(args.dataset,args.seeds,args.lanes,args.study,writer)
    (args.output/'panels.json').write_text(json.dumps(identities,indent=2)+'\n')
    simulation_seconds=perf_counter()-before
    write_summary(raw,args.output/'summary.csv')
    runtime=dict(python=platform.python_version(),numpy=np.__version__,machine=platform.machine(),
                 schedules=len(identities)*args.seeds*len(args.lanes),
                 simulation_and_raw_output_seconds=round(simulation_seconds,3),
                 summary_seconds=round(perf_counter()-before-simulation_seconds,3))
    (args.output/'run_info.json').write_text(json.dumps(runtime,indent=2)+'\n')
