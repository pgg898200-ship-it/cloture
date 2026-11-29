"""Independent AIDev recount using DuckDB and integer completion-time bisection."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from statistics import median
import duckdb
import numpy as np
from verdict_oracle import cutoffs


def simulate(groups, days, offset, by_repo):
    blocks=[]; keys=[]
    for key, entries in groups.items():
        if by_repo!=(len(key)==2): continue
        for i in range(offset,len(entries)-63,64):
            blocks.append(entries[i:i+64]); keys.append(f'{key[0]}|{i//64:05}')
    data=np.array(blocks,dtype=np.int64)
    start,merge=data[:,:,0],data[:,:,1]
    deadline=start+days*86400
    won=(merge>=0)&(merge<=deadline)
    end=np.where(won,merge,deadline)
    h=np.array(cutoffs(64,20)[1:])
    tmin=np.zeros(len(end),dtype=np.int64)
    sorted_t=np.sort(end,axis=1)
    n=len(h)
    serial_t=[]
    for terminal in [end,np.maximum.accumulate(end,axis=1)]:
        lo=tmin.copy()-1; hi=lo.copy()+n
        ix=np.arange(len(lo))
        while (hi-lo).max()>1:
            k=(lo+hi)//2
            seen=terminal<=sorted_t[ix,k,None]
            low=np.cumsum(seen & won,axis=1)
            high=np.cumsum(~seen | won,axis=1)
            decided=(low>=h).any(axis=1) | (high<h).all(axis=1)
            still_searching=hi-lo>1
            hi=np.where(still_searching & decided,k,hi)
            lo=np.where(still_searching & ~decided,k,lo)
        serial_t.append(sorted_t[ix,hi])
    tree,fifo=serial_t
    crossing=(np.cumsum(won,axis=1)>=h).any(axis=1)
    assert (fifo>=tree).all()
    assert (fifo[~crossing]==tree[~crossing]).all()
    d=fifo-tree
    launch=start[:,-1]
    safe=np.maximum(fifo,launch)-np.maximum(tree,launch)
    # Relative to issue creation, computed separately for each cohort.
    rows={key:(bool(x),int(t-o),int(f-o)) for key,x,t,f,o in zip(keys,crossing,tree,fifo,start[:,0])}
    daysummary={'scope':'agent_repo' if by_repo else 'agent','days':days,'offset':offset,
                'cohorts':len(d),'strict':int(np.count_nonzero(d)),'yes':int(crossing.sum()),
                'median_fifo_minus_dual_seconds':float(np.median(d)),
                'median_if_admitted_seconds':float(np.median(safe)),
                'strict_if_admitted':int(np.count_nonzero(safe)),
                'zero_gain_among_all_no':int((~crossing).sum())}
    return daysummary,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parquet')
    p.add_argument('claimed_csv')
    a=p.parse_args()
    with open(a.parquet,'rb') as f:
        sha=file_digest(f,'sha256').hexdigest()
    assert sha=='a9341e2ef692ae4220830b046da228000becc623a1591c5634728d78c331c32b'
    c=duckdb.connect()
    records=c.execute("""SELECT agent, repo_id, epoch(created_at::TIMESTAMPTZ)::BIGINT AS start_sec,
       COALESCE(epoch(merged_at::TIMESTAMPTZ)::BIGINT,-1) AS merge_sec
       FROM read_parquet(?) WHERE created_at::TIMESTAMPTZ+INTERVAL '7 day'<TIMESTAMPTZ '2026-04-01 00:00:00+00'
       AND (merged_at is null OR merged_at::TIMESTAMPTZ>=created_at::TIMESTAMPTZ)
       ORDER BY start_sec,id""",[a.parquet]).fetchall()
    groups=defaultdict(list)
    for agent,repo,start,merged in records:
        for key in ((agent,),(agent,repo)):
            groups[key].append((start,merged))
    summary=[]
    with open(a.claimed_csv) as f:
        target={r['group']:(r['crossing']=='True',float(r['gate_seconds']),float(r['fifo_seconds']))
                for r in csv.DictReader(f)}
    for days in (7,1):
        for stratified in (False,True):
            for offset in (0,32):
                row,values=simulate(groups,days,offset,stratified)
                summary.append(row)
                if days==7 and not stratified and not offset:
                    assert values==target
    print(json.dumps({'sha256':sha,'eligible_rows':len(records),
                      'primary_clocks_and_verdict_matched':len(target),'cases':summary},indent=2))


if __name__=='__main__':
    main()
