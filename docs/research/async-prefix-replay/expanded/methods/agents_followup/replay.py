"""Replay definitive crossing and noncrossing on actual start/end-coded agent runs.

python agents_followup/replay.py terminal /path/to/00000.parquet /path/to/00001.parquet
python agents_followup/replay.py taskflow /path/to/data/**/*.parquet
"""
import argparse
from bisect import insort
from collections import Counter, defaultdict
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual.gate import DualGate
from dual.experiment import bucketed

EPOCH = datetime(1970,1,1,tzinfo=timezone.utc)
TB_HASHES = {'e95bc8dc9f3e1b2f3c6c383d0a060064205d87e93e9ac9541847d1c511effdfa',
             '00d61614054bedcbadda9974cef30fe1e07d1701e7126edfa210f99840ae99b2'}


def parse_us(value):
    dt = datetime.fromisoformat(value.replace('Z','+00:00'))
    if dt.tzinfo is None:
        raise ValueError('found timestamp without UTC offset')
    age = dt - EPOCH
    return (age.days * 86400 + age.seconds) * 1000000 + age.microseconds


def required_wins(n):
    power = 1
    wins = 0
    thresholds = []
    for k in range(1,n+1):
        while power < 20 << k:
            wins += 1
            power *= 3
        thresholds.append(wins)
    return thresholds


def offline(rows, threshold):
    # Closed-form event-time oracle for each prefix. All n results available eventually.
    success, failure = [], []
    first_yes = None
    all_no = rows[0][0]  # No possible crossing may be knowable at time 0.
    for k, ((_, finish, _, won), required) in enumerate(zip(rows,threshold), 1):
        insort(success if won else failure, finish)
        if len(success) >= required:
            clock = success[required - 1]
            first_yes = clock if first_yes is None else min(clock, first_yes)
        need_losses = k - required + 1
        if need_losses > 0 and len(failure) >= need_losses:
            all_no = max(all_no, failure[need_losses-1])
    return (True,first_yes) if first_yes is not None else (False,all_no)


def replay(group, raw):
    rows = sorted(raw,key=lambda r:(r[0],r[2]))
    n = len(rows)
    birth = rows[0][0]
    if any(start>end for start,end,_,_ in rows):
        raise ValueError('negative trial duration')
    threshold = required_wins(n)
    target, oracle = offline(rows,threshold)
    # Strong FIFO rule: any known prefix crossing implies YES. Otherwise, if even
    # an all-win continuation misses at the final slot, every prefix must miss.
    wins = 0
    last = birth
    if n < threshold[-1]:
        fifo = birth
    else:
        for i,(_,finish,_,won) in enumerate(rows,1):
            wins += won
            last = max(last,finish)
            if wins >= threshold[i-1] or wins+n-i < threshold[-1]:
                fifo = last
                break
    gate = DualGate(n)
    outcome = gate.decision
    clock = birth
    for finish,i in sorted((row[1],i) for i,row in enumerate(rows)):
        if outcome is not None:
            break
        clock = finish
        outcome = gate.observe(i, bool(rows[i][3]))
    assert (outcome,clock) == (target,oracle), (outcome,clock,target,oracle)
    assert clock <= fifo
    edges=sorted({(n + denom-1)//denom for denom in (16,8,4,2,1)})
    labels=[r[3] for r in rows]
    events=sorted((row[1], i) for i,row in enumerate(rows))
    bucket_result, bucket_clock=bucketed(labels,events,[0]+threshold,edges,(target,fifo))
    assert bucket_result == target
    hybrid = min(fifo,bucket_clock)
    assert hybrid >= clock
    registration = rows[-1][0]
    first=Counter(r[0] for r in rows)
    return dict(group=group, n=n, wins=sum(r[3] for r in rows), crossing=target,
                start_ties=sum(v-1 for v in first.values()), gain_seconds=(fifo-clock)/1e6,
                fifo_seconds=(fifo-birth)/1e6, gate_seconds=(clock-birth)/1e6,
                five_bins_fifo_seconds=(hybrid-birth)/1e6,
                five_bins_gain_seconds=(hybrid-clock)/1e6,
                launch_span_seconds=(registration-birth)/1e6,
                post_last_launch_gain_seconds=(max(fifo,registration)-max(clock,registration))/1e6,
                post_last_launch_five_bins_gain_seconds=(max(hybrid,registration)-max(clock,registration))/1e6,
                all_seconds=(max(r[1] for r in rows)-birth)/1e6,
                launched_by_gate=sum(r[0]<=clock for r in rows),
                completed_by_gate=sum(r[1]<=clock for r in rows))


def read(kind,paths):
    groups=defaultdict(list)
    total=missing=0
    hashes={}
    ids=set()
    all_groups=set()
    for path in sorted(paths):
        with path.open('rb') as stream:
            digest=sha256()
            for block in iter(lambda:stream.read(4 << 20), b''):
                digest.update(block)
        filehash=digest.hexdigest()
        hashes[path.parent.name+'/'+path.name] = filehash
        if kind=='terminal':
            if filehash not in TB_HASHES:
                raise ValueError('Unexpected Terminal-Bench input')
            columns=['agent','model','trial_id','started_at','ended_at','reward']
        else:
            columns=['condition','model','run','instance_id','started_at','finished_at','resolved']
        table=pq.read_table(path,columns=columns)
        for row in table.to_pylist():
            if kind=='terminal':
                group=(row['agent'],row['model'])
                trial=row['trial_id']
                start,end,won=row['started_at'],row['ended_at'],row['reward']
            else:
                group=(row['condition'],row['model'],str(row['run']))
                trial='|'.join((*group,row['instance_id']))
                start,end,won=row['started_at'],row['finished_at'],row['resolved']
            total+=1
            all_groups.add(group)
            if not start or not end:
                missing+=1
                continue
            if not trial or trial in ids or won not in (0,1):
                raise ValueError('Invalid trial identity or outcome')
            ids.add(trial)
            groups[group].append((parse_us(start),parse_us(end),trial,bool(won)))
    if kind=='taskflow':
        manifest=json.loads(Path(__file__).with_name('taskflow_inputs.json').read_text())
        if hashes!=manifest:
            raise ValueError('Need all 36 pinned SWE-TaskFlow partitions, with condition directories preserved')
    if kind=='terminal' and set(hashes.values())!=TB_HASHES:
        raise ValueError('Need both complete partitions')
    return groups,dict(all_rows=total,missing_timestamp=missing,timed=total-missing,
                       all_groups=len(all_groups),timed_groups=len(groups),input_hashes=hashes)


def summarize(results):
    return dict(groups=len(results),rows=sum(r['n'] for r in results),
                earlier=sum(r['gain_seconds']>0 for r in results),
                ties=sum(r['gain_seconds']==0 for r in results),
                comparisons={key:dict(earlier=sum(r[key]>0 for r in results),
                          ties=sum(r[key]==0 for r in results),median_s=median(r[key] for r in results),
                          max_s=max(r[key] for r in results)) for key in
                          ('gain_seconds','five_bins_gain_seconds','post_last_launch_gain_seconds',
                           'post_last_launch_five_bins_gain_seconds')},
                median_seconds_gained=median(r['gain_seconds'] for r in results),
                max_seconds_gained=max(r['gain_seconds'] for r in results),
                median_completed_fraction=median(r['completed_by_gate']/r['n'] for r in results))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('kind',choices=('terminal','taskflow'))
    cli.add_argument('paths',nargs='+',type=Path)
    cli.add_argument('--output',required=True,type=Path)
    cli.add_argument('--fixture',type=Path,help='Write the largest post-registration gap, for illustrating that extreme.')
    args=cli.parse_args()
    groups,meta=read(args.kind,args.paths)
    results=[replay('|'.join(group),rows) for group,rows in sorted(groups.items())]
    if args.fixture:
        exemplar=max(results,key=lambda r:r['post_last_launch_five_bins_gain_seconds'])
        raw=sorted(groups[tuple(exemplar['group'].split('|'))],key=lambda r:(r[0],r[2]))
        origin=raw[0][0]
        fixture=dict(source=args.kind, selection='largest post-final-launch gain versus five-bin/FIFO comparator',
                     group=exemplar['group'],threshold=20,
                     columns=['start_seconds','finish_seconds','won'],
                     rows=[[(start-origin)/1e6,(end-origin)/1e6,int(won)] for start,end,_,won in raw],
                     clock=exemplar)
        args.fixture.write_text(json.dumps(fixture,separators=(',',':'))+'\n')
    with args.output.with_suffix('.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    result=dict(meta=meta,summary=summarize(results),
                by_outcome={str(b):summarize([r for r in results if r['crossing']==b])
                            for b in (True,False) if any(r['crossing']==b for r in results)})
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='meta'},indent=2))


if __name__=='__main__':
    main()
