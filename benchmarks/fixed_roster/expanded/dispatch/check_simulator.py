"""Independent event-by-event cross-check; adversarial example where earlier is wrong."""
from heapq import heappop,heappush
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

from simulate import cutoffs,event_stream,stopping_counts

base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base))
from anytime import AnytimePlan,AnytimeAudit


def reference(durations,votes,lanes,plan):
    n=len(votes)
    audit=AnytimeAudit(plan,range(n))
    launches=[]
    queue=[]
    def launch(r,t):
        heappush(queue,(t+durations[r],r))
        launches.append(t)
    for r in range(lanes):
        launch(r,0)
    arrived={}
    votes_yes=0
    results={}
    while queue:
        t,r=heappop(queue)
        v=bool(votes[r])
        arrived[r]=v
        votes_yes+=v
        decision=audit.record(r,v)
        partial=None if decision=='UNRESOLVED' else int(decision=='YES')
        exact=None
        if votes_yes>n//2:
            exact=1
        elif len(arrived)-votes_yes>=n-n//2:
            exact=0
        complete=exact
        if complete is None:
            y=0
            for i in range(n):
                if i not in arrived:
                    break
                y+=arrived[i]
                if y>=plan.yes_cutoffs[i] or i+1-y>=plan.no_cutoffs[i]:
                    complete=int(y>=plan.yes_cutoffs[i])
                    break
        for m,side in [('exact',exact),('partial',partial),('complete',complete)]:
            if side is not None and m not in results:
                used=sum(min(durations[i],t-s) for i,s in enumerate(launches))
                results[m]=(len(arrived),side,t,len(launches),used,sum(durations[:len(launches)]))
        if len(results)==3:
            break
        if len(launches)<n:
            launch(len(launches),t)
    return results


def validate():
    total=0
    for n in (12,37,100):
        plan=AnytimePlan(n,range(1,n+1))
        for seed in range(30):
            rng=Random(f'event-check/{n}/{seed}')
            votes=np.array([rng.random()<(.3,.5,.8)[seed%3] for _ in range(n)])
            # Include simultaneous arrivals and zero-duration jobs.
            duration=np.array([rng.randrange(10) for _ in range(n)],dtype=float)
            for c in sorted({1,2,n//3,n}):
                times,ranks,used=event_stream(duration,c)
                cuts=stopping_counts(votes,ranks,np.array(plan.yes_cutoffs),np.array(plan.no_cutoffs))
                ref=reference(duration,votes,c,plan)
                for m,(j,side) in cuts.items():
                    started=min(n,c+j-1)
                    expect=(j,side,times[j-1],started,used[j-1],sum(duration[:started]))
                    assert ref[m]==expect,(n,seed,c,m,ref[m],expect)
                total+=1
    return total


def minority_prefix():
    n=100
    plan=AnytimePlan(n,range(1,n+1))
    # Truth: 60 YES. First position is a straggling YES. The following
    # 15 NOs are fast. All remaining YES jobs finish before rank zero.
    votes=np.ones(n,dtype=bool)
    votes[1:16]=False
    votes[75:]=False
    duration=np.full(n,2.)
    duration[0]=4.
    duration[1:16]=1.
    duration[75:]=3.
    result=reference(duration,votes,n,plan)
    assert result['partial'][:2]==(12,0)
    assert result['complete'][1]==result['exact'][1]==1
    return dict(n=n,yes=int(votes.sum()),methods={
        name:dict(arrived=x[0],yes_decision=x[1],time=x[2],started=x[3]) for name,x in result.items()})


def simultaneous_certificates():
    # Delaying rank zero unlocks two complete-prefix witnesses at once.
    n=100
    plan=AnytimePlan(n,range(1,n+1))
    votes=np.ones(n,dtype=bool)
    votes[10:50]=False
    duration=np.full(n,3.)
    duration[1:50]=1.
    duration[0]=2.
    _,ranks,_=event_stream(duration,n)
    got=stopping_counts(votes,ranks,np.array(plan.yes_cutoffs),np.array(plan.no_cutoffs))
    ref=reference(duration,votes,n,plan)
    assert got['complete']==ref['complete'][:2]==(50,1)
    return got['complete']


if __name__=='__main__':
    print(json.dumps(dict(independent_matches=validate(),conditional_counterexample=minority_prefix(),
                          simultaneous_full_crossings=simultaneous_certificates()),indent=2))
