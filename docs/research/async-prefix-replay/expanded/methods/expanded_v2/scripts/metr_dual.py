"""Reproduce retrospective decision times and minimum certificates on METR v1.1."""
import argparse
import csv
import hashlib
import json
from bisect import insort
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from witness import barriers, receipt, verifies

URL='https://raw.githubusercontent.com/METR/eval-analysis-public/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1/data/raw/runs.jsonl'
SHA='609f904f4b6ae32129388da89d036e00bac511ad94223d2be1e58fc2b45b55cd'

def replay(records):
    records=sorted(records, key=lambda r:(r['started_at'],r['run_id']))
    n=len(records)
    origin=records[0]['started_at']
    times=[(r['completed_at']-origin)/1000 for r in records]
    values=[bool(r['score_binarized']) for r in records]
    h=barriers(n)
    wins,losses=[],[]
    t_yes,t_no,t_cont=float('inf'),0,float('inf')
    prefix_time=0
    for k,(won,time,cut) in enumerate(zip(values,times,h),1):
        prefix_time=max(prefix_time,time)
        insort(wins if won else losses,time)
        if len(wins)>=cut:
            t_yes=min(t_yes,wins[cut-1])
            t_cont=min(t_cont,prefix_time)
        needed=k-cut+1
        if needed>0:
            t_no=max(t_no,losses[needed-1] if len(losses)>=needed else float('inf'))
        # Once the actual ordered prefix has never crossed, its optimistic future is monotone.
        if len(wins)+n-k < h[-1]:
            t_cont=min(t_cont,prefix_time)
    if n<h[-1]:
        t_cont=0
    t=min(t_yes,t_no)
    assert t<float('inf') and (t_yes==float('inf')) != (t_no==float('inf')) and t<=t_cont
    slots=[v if e<=t else None for e,v in zip(times,values)]
    verdict,ids=receipt(slots)
    assert verifies(n,verdict,[(i,slots[i]) for i in ids])
    assert verdict==('yes' if t_yes<t_no else 'no')
    return dict(n=n,positive=sum(values),decision=verdict,dual_s=t,ordered_s=t_cont,
                wait_all_s=max(times),gain_s=t_cont-t,launch_span_s=(records[-1]["started_at"]-origin)/1000,known_at_decision=n-slots.count(None),receipt_size=len(ids))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    raw=args.input.read_bytes() if args.input else urlopen(URL,timeout=100).read()
    assert hashlib.sha256(raw).hexdigest()==SHA
    groups=defaultdict(list)
    for line in raw.splitlines():
        r=json.loads(line)
        if r['alias']!='human':
            groups[r['alias'],r['task_source']].append(r)
    rows=[]
    for (model,suite),group in sorted(groups.items()):
        if not all(r['started_at'] is not None and r['completed_at'] is not None for r in group):
            assert all(r['started_at'] is None and r['completed_at'] is None for r in group)
            continue
        rows.append(dict(model=model,suite=suite,**replay(group)))
    with args.out.open('w') as f:
        writer=csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':
    main()
