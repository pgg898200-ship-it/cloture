"""Join the independent C++ replay to both reference per-panel tables."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HPC = {
    'CEA Curie':'CEA-Curie-2011-2.1-cln.swf','Cornell SP2':'CTC-SP2-1996-3.1-cln.swf',
    'HPC2N Seth':'HPC2N-2002-2.2-cln.swf','PIK iDataPlex':'PIK-IPLEX-2009-1.swf',
    'RIKEN RICC':'RICC-2010-2.swf','SDSC Blue Horizon':'SDSC-BLUE-2000-4.2-cln.swf',
    'SDSC SP2':'SDSC-SP2-1998-4.2-cln.swf',
}


def compare(primary, hpc, burst):
    with open(primary) as f:
        independent={}
        groups=defaultdict(list)
        for row in csv.DictReader(f):
            site=row.pop('source')
            vals={k:int(v) for k,v in row.items()}
            key=(site,vals['index'],vals['flipped'])
            assert key not in independent
            independent[key]=vals
            corpus='HPC' if site.endswith('.swf') else 'BurstGPT'
            for stratum in ('all',f"verdict,{vals['yes']}"):
                groups[(corpus,vals['flipped'],stratum)].append(vals)
    counts=Counter()
    for source,path in [('hpc',hpc),('burst',burst)]:
        with gzip.open(path,'rt') as f:
            for row in csv.DictReader(f):
                if source=='burst':
                    key=(row['model']+' '+row['log_type'],int(row['slot_start']),int(row['endpoint']=='empty'))
                    actual=(row['yes']=='True',int(row['dual_s']),int(row['contiguous_s']),int(row['hybrid_s']))
                else:
                    key=(HPC[row['site']],int(row['panel'])*128,int(row['rule']=='adverse'))
                    actual=(row['outcome']=='YES',int(row['envelope_s']),int(row['fifo_s']),int(row['sparse_fifo_s']))
                q=independent.pop(key)
                expect=(q['yes'],q['dual']-q['first_start'],q['fifo']-q['first_start'],q['five_bins']-q['first_start'])
                assert actual==expect,(key,actual,expect)
                counts[source]+=1
    assert not independent, len(independent)
    pools=[]
    for (corpus,flip,stratum),rows in groups.items():
        r=dict(corpus=corpus,flipped=str(flip),stratum=stratum,panels=len(rows))
        for label in ('fifo','five_bins','width8','width32'):
            gains=sorted(q[label]-q['dual'] for q in rows)
            r[label]=dict(later=sum(x>0 for x in gains),median=median(gains),p90=gains[(len(gains)-1)*9//10])
        gains=[max(q['last_start'],q['fifo'])-max(q['last_start'],q['dual']) for q in rows]
        r['roster_at_last_start']=dict(later=sum(x>0 for x in gains),median=median(gains),
                                        before_last_start=sum(q['dual']<q['last_start'] for q in rows))
        pools.append(r)
    return {'independently_matched_rows':dict(counts),'pool_results':pools}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('primary')
    ap.add_argument('hpc')
    ap.add_argument('burst')
    a=ap.parse_args()
    print(json.dumps(compare(a.primary,a.hpc,a.burst),indent=2))
