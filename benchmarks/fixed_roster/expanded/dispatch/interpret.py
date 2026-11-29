"""Write a compact capacity curve, held-out contrasts and paired measurement notes."""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import median
from math import sqrt
from collections import defaultdict

import numpy as np

METHODS=('partial','complete','exact')


def pct(x):
    return f'{100*float(x):.2f}%'


def main(folder):
    with (folder/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    curves=[r for r in rows if r['panel']=='ALL']
    columns=['condition','lanes','comparator','schedules','partial_errors','comparator_errors',
             'only_partial_wrong','only_comparator_wrong',
             *[m+k for m in ('started','seconds','committed','consumed')
                   for k in ('_savings','_median_savings')]]
    measures=('started','seconds','committed','consumed')
    seed_totals=defaultdict(lambda:np.zeros((len(METHODS),len(measures))))
    with gzip.open(folder/'schedules.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            values=np.array([float(r[k]) for k in measures])
            method=METHODS.index(r['method'])
            groups=[r['condition'],'ALL']
            if r['condition']!='single_prompt':
                groups.append('HELD_OUT')
            for g in groups:
                seed_totals[g,r['lanes'],int(r['seed'])][method]+=values
    for r in curves:
        cond,lane=r['condition'],r['lanes']
        cubes=np.stack([v for (g,c,_),v in seed_totals.items() if (cond,lane)==(g,c)])
        for j,key in enumerate(measures):
            pvals=cubes[:,0,j]
            cvals=cubes[:,METHODS.index(r['comparator']),j]
            rat=pvals.sum()/cvals.sum()
            r[key+'_mcse']=round(float(np.std(pvals-rat*cvals,ddof=1)/(sqrt(len(cvals))*np.mean(cvals))),8)
    columns.extend(k+'_mcse' for k in measures)
    with (folder/'capacity_curve.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        out.writeheader()
        out.writerows(curves)
    def select(condition,lanes,other):
        return next(r for r in curves if r['condition']==condition and int(r['lanes'])==lanes and r['comparator']==other)
    held=select('HELD_OUT',32,'complete')
    held_exact=select('HELD_OUT',32,'exact')
    held32=[r for r in rows if r['panel']!='ALL' and r['condition']!='single_prompt' and r['lanes']=='32' and r['comparator']=='complete']
    held36=[r for r in rows if r['condition']=='HELD_OUT' and r['comparator']=='complete']
    assert all(int(r['seconds_losses'])==int(r['committed_losses'])==0 for r in rows)
    table=[]
    for r in sorted(held36,key=lambda x:int(x['lanes'])):
        table.append('| '+' | '.join((r['lanes'],pct(r['seconds_savings']),pct(r['seconds_median_savings']),
              pct(r['started_savings']),pct(r['committed_savings']),pct(r['consumed_savings']),
              r['partial_errors']+'/'+r['comparator_errors']))+' |')
    best=max(held32,key=lambda r:float(r['seconds_savings']))
    worst=min(held32,key=lambda r:float(r['seconds_savings']))
    zeros=sum(float(r['seconds_savings'])==0 for r in held32)
    panel_statement=(f'All {len(held32)} held-out panels saved time.' if not zeros else
                     f'{zeros} of {len(held32)} panels stopped at the same time.')
    model_rows=[]
    for model in ('gemini_3_7_flash','luna','mini','terra'):
        group=[r for r in held32 if r['panel'].startswith(model+'-')]
        assert len(group)==6
        cp=sum(float(r['seconds_comparator_total']) for r in group)
        pp=sum(float(r['seconds_partial_total']) for r in group)
        allc=float(held['seconds_comparator_total'])
        allp=float(held['seconds_partial_total'])
        model_rows.append(dict(model=model,comparator_time_share=cp/allc,
                               elapsed_savings=1-pp/cp,excluding_model_elapsed_savings=1-(allp-pp)/(allc-cp)))
    with (folder/'model_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=model_rows[0])
        w.writeheader()
        w.writerows(model_rows)
    min_loo=min(r['excluding_model_elapsed_savings'] for r in model_rows)
    max_loo=max(r['excluding_model_elapsed_savings'] for r in model_rows)
    # Per-rollout risk budgets are conditional on a single immutable panel.
    # Reusing the same order across capacities links errors in multiple scenarios.
    unique={}
    with gzip.open(folder/'schedules.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if int(r['wrong']):
                unique.setdefault(r['method'],set()).add((r['condition'],r['panel'],r['seed']))
    seen=[s for s in unique.get('partial',()) if s[0]!='single_prompt']
    report=f'''# How much does an out-of-order collector save?

The two held-out prompt regimes contain 24 panels of 700 recorded coding-agent jobs. At 32 workers, counting confirmed votes before every sampled job had finished saved **{pct(held['seconds_savings'])} of simulated time and {pct(held['started_savings'])} of launches** against the identical test waiting for complete prefixes. It stopped earlier in {int(held['seconds_wins']):,} of {int(held['schedules']):,} paired replays and tied in {int(held['seconds_ties']):,}. The Monte Carlo standard error of the time-saving estimate was {100*float(held["seconds_mcse"]):.2f} percentage points on this frozen task set. Committed full task durations fell by {pct(held['committed_savings'])}. Against the error-free deterministic counter, elapsed time fell by {pct(held_exact['seconds_savings'])}. The randomized rule made {held['partial_errors']} wrong decisions in these 2,400 replays, versus {held_exact['comparator_errors']} for exact counting.

## Worker capacity on the two held-out regimes

Each row uses the same 2,400 panel–seed pairs. Savings are one minus the ratio of sums for partial versus complete prefix. The paired median instead treats each paired run equally. Time is the elapsed time through the decision. Committed service is the entire recorded duration of every launched task. Consumed service sums active worker time up to the decision, assuming instantaneous cancellation. The error columns count recorded disagreements with each panel's complete majority.

| Workers | Time saved | Median time saved | Fewer launches | Committed service saved | Consumed service saved | Wrong partial/complete |
|---:|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

At 32 workers the held-out panel averages ranged from {pct(worst['seconds_savings'])} ({worst['condition']}/{worst['panel']}) to {pct(best['seconds_savings'])} ({best['condition']}/{best['panel']}). {panel_statement} The median of the 24 panel time savings was {pct(median(float(r['seconds_savings']) for r in held32))}. Removing one model at a time gives aggregate time savings from {pct(min_loo)} to {pct(max_loo)}. Across all ten capacities, {len(seen)} distinct held-out panel–seed pairs ever yielded a wrong partial verdict. Reusing orders across capacities can repeat the same anomalous draw. These counts measure permutation variability on this fixed corpus.

## Accuracy and saturation

With one worker, completion order equals dispatch order and both randomized rules stop together. With 700 workers every job starts at time zero, so earlier completion saves zero launches and zero committed service. A deliberately constructed minority-heavy prefix in checks.json shows partial certification issuing the wrong verdict at arrival 12 while the complete and exact rules return the correct verdict at arrival 66. The per-round 1% risk guarantee averages over uniform draws for a frozen roster. Each draw carries an error risk, which accumulates with repeated deployments.

The simulator retains selected-attempt service times and task verdicts from the public TaskFlow records. Reruns model scheduler changes without queue overhead, worker interference, original retries or cancellation overhead. All 36 panels use the same 700 source tasks. The held-out evaluation applies to prompt regimes on this task set. Time and service in this table are simulations, distinct from measured deployment latency or a billing record.
'''
    (folder/'RESULTS.md').write_text(report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    main(ap.parse_args().output)
