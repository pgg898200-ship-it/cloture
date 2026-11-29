"""Independently replay three capacities in every panel and verify published summaries."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
from random import Random

import numpy as np

from check_simulator import reference, AnytimePlan


def run(data, output):
    n=700
    plan=AnytimePlan(n,range(1,n+1))
    expected={}
    checked=0
    methods={'partial','complete','exact'}
    with gzip.open(output/'schedules.csv.gz','rt') as f:
        seen=set()
        for row in csv.DictReader(f):
            key=(row['condition'],row['panel'],int(row['lanes']),int(row['seed']),row['method'])
            if key in seen:
                raise AssertionError(('duplicate scenario',key))
            seen.add(key)
            assert row['method'] in methods
            assert float(row['consumed'])<=float(row['committed'])+1e-4
            if row['method']=='exact':
                assert not int(row['wrong'])
            if int(row['lanes']) in (1,32,700) and int(row['seed'])==0:
                expected[key]=row
    assert len(seen)==108000
    for path in sorted(data.glob('*/*.csv')):
        with path.open() as f:
            rows=sorted(csv.DictReader(f),key=lambda r:int(r['instance_id']))
        perm=Random(f'bounded-v1/{path.stem}/0').sample(range(700),700)
        votes=np.array([int(rows[i]['resolved']) for i in perm],dtype=bool)
        durations=np.array([float(rows[i]['elapsed_seconds']) for i in perm])
        for lanes in (1,32,700):
            for method,(j,v,t,launched,used,work) in reference(durations,votes,lanes,plan).items():
                row=expected[path.parent.name,path.stem,lanes,0,method]
                assert (j,v,launched)==tuple(int(row[k]) for k in ('arrivals','verdict','started'))
                for got,k in [(t,'seconds'),(used,'consumed'),(work,'committed')]:
                    assert abs(got-float(row[k]))<max(1e-5,1e-10*abs(got)),(path,lanes,k)
                checked+=1
    original=json.loads((Path(__file__).parent/'original32.json').read_text())['totals']
    with (output/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    record=next(r for r in rows if r['condition']=='single_prompt' and r['panel']=='ALL' and
                r['lanes']=='32' and r['comparator']=='complete')
    for name,base in [('partial','mix_all_partial'),('comparator','mix_all_complete')]:
        for k in ['started','arrivals','seconds']:
            assert abs(float(record[k+'_'+name+'_total'])-original[base][k])<0.001
        assert int(record[name+'_errors'])==original[base]['wrong']
    for r in rows:
        for k in ('started','committed','seconds','consumed','arrivals'):
            assert not int(r[k+'_losses'])
            if (int(r['lanes'])==1 and r['comparator']=='complete') or (
                    int(r['lanes'])==700 and k in ('started','committed')):
                assert float(r[k+'_savings'])==0
    return dict(scenario_method_records=len(seen),independent_real_schedule_replays=checked//3,
                original_panel_seed_matches=1200,group_comparisons=len(rows))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('dataset',type=Path)
    ap.add_argument('--output',type=Path,default=Path(__file__).parent)
    a=ap.parse_args()
    result=run(a.dataset,a.output)
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
