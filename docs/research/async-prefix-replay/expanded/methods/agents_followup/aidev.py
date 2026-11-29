"""Replay whether a fixed monitor of merges within seven days must cross.

Population is the AIDev-pop v5 PR table. Analyze the next 64 creations in
each agent's historical stream, including open PRs with complete followup.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import sqlite3
import tempfile

import pyarrow.parquet as pq

from replay import parse_us, replay, summarize

REVISION='b8dc67df93e7c11f6f20c84129db7232eb1ec253'
INPUT_SHA='a9341e2ef692ae4220830b046da228000becc623a1591c5634728d78c331c32b'
CUTOFF=parse_us('2026-04-01T00:00:00Z')
HORIZON=7*86400*1000000
BLOCK=64


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parquet',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    hash_=sha256()
    with args.parquet.open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):
            hash_.update(chunk)
    if hash_.hexdigest()!=INPUT_SHA:
        raise ValueError('unexpected input version')
    totals=Counter()
    per=Counter()
    flags=Counter()
    cohorts=[]
    with tempfile.TemporaryDirectory() as tmp:
        db=sqlite3.connect(str(Path(tmp)/'times.sqlite'))
        db.execute('create table episodes (id integer primary key, agent text, opened integer, finished integer, win integer)')
        names=['id','agent','created_at','merged_at']
        for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=1024, columns=names,use_threads=False):
            ingest=[]
            for id_,agent,opened,merged in zip(*(batch.column(i).to_pylist() for i in range(len(names)))):
                totals['release_rows']+=1
                opened=parse_us(opened)
                end=opened+HORIZON
                # Outcomes whose seven-day window ends at or after the cutoff are immature.
                if end>=CUTOFF:
                    totals['excluded_right_censored']+=1
                    continue
                merge=parse_us(merged) if merged else None
                if merge is not None and merge<opened:
                    totals['excluded_reversed_dates']+=1
                    continue
                won=merge is not None and merge<=end
                ingest.append((id_,agent,opened,merge if won else end,int(won)))
            db.executemany('insert into episodes values (?,?,?,?,?)',ingest)
        db.commit()
        for (agent,) in db.execute('select distinct agent from episodes order by agent'):
            rows=[]
            index=0
            for id_,start,finish,win in db.execute('select id,opened,finished,win from episodes where agent=? order by opened,id',(agent,)):
                rows.append((start,finish,id_,bool(win)))
                per[agent]+=1
                if len(rows)==BLOCK:
                    cohorts.append(replay(f'{agent}|{index:05}',rows))
                    flags[agent]+=sum(r[-1] for r in rows)
                    index+=1
                    rows=[]
            totals['excluded_incomplete_tail']+=len(rows)
        db.close()
    totals['analyzed_prs']=len(cohorts)*BLOCK
    assert sum(totals[k] for k in ['excluded_right_censored','excluded_reversed_dates','excluded_incomplete_tail','analyzed_prs'])==totals['release_rows']
    with args.output.with_suffix('.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=cohorts[0].keys())
        writer.writeheader()
        writer.writerows(cohorts)
    result=dict(source_revision=REVISION,sha256=INPUT_SHA,cutoff_exclusive='2026-04-01T00:00:00Z',
                horizon_days=7,block_size=64,flow=totals,
                summary=summarize(cohorts),
                outcomes={str(w):summarize([x for x in cohorts if x['crossing']==w]) for w in (True,False)},
                agents={a:summarize([x for x in cohorts if x['group'].split('|')[0]==a]) for a in per})
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in ['flow','summary']},indent=2))


if __name__=='__main__':
    main()
