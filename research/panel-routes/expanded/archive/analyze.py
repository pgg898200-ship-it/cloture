"""Exact expectation over permutations of a fixed ten-vote roster. No independence assumption."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import gzip,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SHAPES=[(5,5),(4,4,2),(4,3,3),(3,3,2,2),(2,2,2,2,2),(1,)*10]
MASKS=np.arange(1024)
BITS=np.array([[bool(m & (1<<i)) for i in range(10)] for m in MASKS],dtype='int16')
SIZE=BITS.sum(axis=1)

@lru_cache(None)
def layouts(shape):
    """Partition ten named positions, quotienting permutations of equal-size routes."""
    def visit(slots,rest,chosen):
        if not rest:
            yield chosen
            return
        for group in combinations(slots,rest[0]):
            mask=sum(1<<i for i in group)
            if chosen and rest[0]==shape[len(chosen)-1] and mask<chosen[-1]:
                continue
            yield from visit(tuple(s for s in slots if s not in group),rest[1:],(*chosen,mask))
    return np.array(list(visit(tuple(range(10)),shape,())),dtype='int16')

def canonical(ballot):
    counts=Counter(ballot); pending=counts.pop('?',0)
    return (tuple(sorted(counts.values(),reverse=True)),pending)

@lru_cache(None)
def frequencies(pattern):
    counts,pending=pattern
    if not counts or (len(counts)>1 and counts[0]==counts[1]):
        return [0]*len(SHAPES)
    labels=np.array([j for j,n in enumerate(counts) for _ in range(n)]+[-1]*pending)
    # Surviving lead must beat every rival plus the whole failed group and unresolved survivors.
    other=[(1-BITS)[:,labels==j].sum(axis=1) for j in range(1,len(counts))]
    rival=np.maximum.reduce(other) if other else np.zeros(1024,dtype=int)
    safe=(1-BITS)[:,labels==0].sum(axis=1) > SIZE+rival+(1-BITS)[:,labels<0].sum(axis=1)
    return [int(safe[layouts(shape)].all(axis=1).sum()) for shape in SHAPES]

def summarize(rows):
    buckets=defaultdict(Counter)
    for (subject,gold,ballot) in rows:
        counts=Counter(v for v in ballot if v!='?')
        leader=counts.most_common(1)[0][0] if counts else None
        for group in ('all',subject,'complete' if '?' not in ballot else 'incomplete'):
            buckets[group][(canonical(ballot),leader==gold)]+=1
    output={}
    for group,patterns in buckets.items():
        n=sum(patterns.values()); records=[]
        for j,shape in enumerate(SHAPES):
            denom=len(layouts(shape))
            wins=sum(freq*frequencies(p)[j] for (p,_),freq in patterns.items())
            wrong=sum(freq*frequencies(p)[j] for (p,correct),freq in patterns.items() if not correct)
            records.append(dict(shape='+'.join(map(str,shape)),distinct_partitions=denom,
                certified_item_assignments=wins,key_disagreements_item_assignments=wrong,expected_certified=wins/denom,
                coverage=wins/(denom*n),key_disagreement_rate_among_certified=wrong/wins if wins else None))
        output[group]={'items':n,'layouts':records}
    return output

if __name__=='__main__':
    r=json.load(gzip.open(HERE/'votes.json.gz'))
    summary=summarize([(row[2],row[3],row[4]) for row in r['rows']])
    out={'models':r['models'],'join_issues':r['join_issues'],'unique_items':len(r['rows']),'groups':summary}
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(v['shape'],round(v['coverage'],4)) for v in summary['all']['layouts']])
