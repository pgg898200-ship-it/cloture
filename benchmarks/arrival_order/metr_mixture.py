"""Historical availability replay of a binary 16-bet gate on the METR time-horizon records.

Each retrospective group uses a variety of tasks. The calculations measure
when a threshold became decidable assuming the score arrived on completion.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import urllib.request

from mixture_tree import compile_boundary, MixtureGate

REV = '52cb829c7a2efb2d659285c4b1768d191d97f8d2'
URL = f'https://raw.githubusercontent.com/METR/eval-analysis-public/{REV}/reports/time-horizon-1-1/data/raw/runs.jsonl'
SHA = '609f904f4b6ae32129388da89d036e00bac511ad94223d2be1e58fc2b45b55cd'


def analyze(blob):
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError('input SHA-256 differs from the pinned METR export')
    groups=defaultdict(list)
    for line in blob.splitlines():
        d=json.loads(line)
        if d['alias']!='human':
            groups[d['alias'],d['task_source']].append(d)
    results=[]
    for (model,suite),rows in sorted(groups.items()):
        n=len(rows)
        if all(row['started_at'] is None and row['completed_at'] is None for row in rows):
            results.append(dict(model=model,suite=suite,n=n,timed=False))
            continue
        assert len({row['run_id'] for row in rows})==n
        rows.sort(key=lambda r:(r['started_at'],r['run_id']))
        t0=rows[0]['started_at']
        assert all(x['started_at'] is not None and x['completed_at']>x['started_at'] for x in rows)
        assert all(r['score_binarized'] in (0,1) for r in rows)
        assert all(isinstance(r['score_cont'], (float,int)) and 0<=r['score_cont']<=1 for r in rows)
        labels=[int(r['score_binarized']) for r in rows]
        fractional=sum(r['score_cont'] is not None and r['score_cont'] not in (0,1) for r in rows)
        duplicate_starts=n-len({r['started_at'] for r in rows})
        duplicate_ends=n-len({r['completed_at'] for r in rows})
        end=[r['completed_at']-t0 for r in rows]
        threshold=1
        prefix_seen_at=0
        count=[0,0]
        fifo_at=fifo_label=mask_at=mask_label=None
        for i,step in enumerate(compile_boundary(n)):
            threshold+=step
            label=labels[i]
            count[label]+=1
            prefix_seen_at=max(prefix_seen_at,end[i])
            if count[label]>=threshold:
                fifo_at,fifo_label=prefix_seen_at,label
                break
        # Strong cheap comparator: completed FIFO prefixes, highest delivered-ID
        # prefix, and powers-of-two plus the total budget. Every comparison uses
        # the very same exact integer 16-bet support thresholds as the tree.
        h=[1]
        for step in compile_boundary(n):
            h.append(h[-1]+step)
        checkpoints=sorted({n, *(1<<i for i in range(n.bit_length()))})
        checkpoint_support={j:[0,0] for j in checkpoints}
        hi=0
        counts=[0,0]
        partial_at=None
        for i in sorted(range(n),key=lambda j:(end[j],j)):
            label=labels[i]
            hi=max(hi,i+1)
            counts[label]+=1
            pass_tip = counts[label]>=h[hi]
            pass_check=False
            for j,support in checkpoint_support.items():
                if i<j:
                    support[label]+=1
                    pass_check |= support[label]>=h[j]
            if pass_tip or pass_check:
                partial_at=end[i]
                break
        cheap_at=min((v for v in (fifo_at,partial_at) if v is not None),default=None)
        gate=MixtureGate(n)
        for i in sorted(range(n),key=lambda j:(end[j],j)):
            label=gate.observe(i,labels[i])
            if label is not None:
                mask_at,mask_label=end[i],label
                break
        assert (fifo_label is None) == (mask_label is None)
        assert (cheap_at is None)==(mask_at is None)
        assert mask_at is None or mask_at<=cheap_at<=fifo_at
        results.append(dict(model=model,suite=suite,n=n,timed=True,
                            fractional_continuous_scores=fractional,extra_tied_starts=duplicate_starts,
                            extra_tied_completions=duplicate_ends,cheap_time_ms=cheap_at,
                            fifo_time_ms=fifo_at,mask_time_ms=mask_at,
                            fifo_label=fifo_label,mask_label=mask_label))
    timed=[x for x in results if x['timed']]
    crossed=[x for x in timed if x['mask_time_ms'] is not None]
    def agg(rs):
        savings=[r['fifo_time_ms']-r['mask_time_ms'] for r in rs]
        incremental=[r['cheap_time_ms']-r['mask_time_ms'] for r in rs]
        return dict(crossing_groups=len(savings),earlier=sum(x>0 for x in savings),
                    earlier_than_cheap=sum(x>0 for x in incremental),
                    median_gain_vs_cheap_s=median(incremental)/1000 if incremental else None,
                    max_gain_vs_cheap_s=max(incremental)/1000 if incremental else None,
                    median_time_gained_s=median(savings)/1000 if savings else None,
                    max_time_gained_s=max(savings)/1000 if savings else None,
                    different_first_label=sum(r['fifo_label']!=r['mask_label'] for r in rs))
    return dict(revision=REV,input_sha256=SHA,timed_groups=len(timed),
                timed_trials=sum(x['n'] for x in timed),
                fractional_continuous_scores=sum(x['fractional_continuous_scores'] for x in timed),
                extra_tied_starts=sum(x['extra_tied_starts'] for x in timed),
                extra_tied_completions=sum(x['extra_tied_completions'] for x in timed),untimed_groups=len(results)-len(timed),
                all_timed_groups=agg(crossed),suites={suite:agg([r for r in crossed if r['suite']==suite])
                      for suite in sorted({x['suite'] for x in timed})}, groups=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input', type=Path)
    args=parser.parse_args()
    blob=args.input.read_bytes() if args.input else urllib.request.urlopen(URL,timeout=60).read()
    print(json.dumps(analyze(blob),indent=2))
