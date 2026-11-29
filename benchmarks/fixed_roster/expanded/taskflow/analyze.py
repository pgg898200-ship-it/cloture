"""Replication of duration selection effects across the complete pinned TaskFlow release."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median

CONDITIONS = ('single_prompt', 'split_prompt', 'qa_tfas_optimized_sol')


def read(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    if len(data) != 700 or sorted(int(r['instance_id']) for r in data) != list(range(700)):
        raise ValueError(f"unexpected IDs in {path}")
    return [(int(r['instance_id']), float(r['elapsed_seconds']), int(r['resolved']), r['finished_at'])
            for r in sorted(data, key=lambda r:int(r['instance_id']))]


def auc_fast(rows):
    """Probability a random resolved job is shorter than a random unresolved job."""
    hits = sum(y for _,_,y,_ in rows)
    if hits in (0,len(rows)):
        return None
    # Count completed-duration ties as 0.5.
    durations = {}
    for _,seconds,y,_ in rows:
        bucket = durations.setdefault(seconds,[0,0])
        bucket[y] += 1
    later_fails = len(rows)-hits
    wins2 = 0
    for _,(fails,successes) in sorted(durations.items()):
        later_fails -= fails
        wins2 += successes*(2*later_fails+fails)
    return wins2/(2*hits*(len(rows)-hits))


def describe(rows):
    ordered = sorted(rows, key=lambda r:(r[1],r[0]))
    chronological = sorted(rows, key=lambda r:(r[3],r[0]))
    truth = sum(r[2] for r in rows)
    n = len(rows)
    def head(sort,k):
        ys = sum(r[2] for r in sort[:k])
        return {'yes':ys,'error':(2*ys>k)!=(2*truth>n),'bias_pp':100*(ys/k-truth/n)}
    deciles=[]
    for j in range(10):
        lo,hi=j*n//10,(j+1)*n//10
        block=ordered[lo:hi]
        deciles.append({'n':len(block),'yes':sum(r[2] for r in block),
                        'duration_min_s':block[0][1], 'duration_max_s':block[-1][1]})
    return dict(n=n,yes=truth,elapsed_first_31=head(ordered,31),finish_first_31=head(chronological,31),
                elapsed_first_9=head(ordered,9),elapsed_deciles=deciles,auc_shorter=auc_fast(rows),
                median_elapsed_success=median(r[1] for r in rows if r[2]),
                median_elapsed_failure=median(r[1] for r in rows if not r[2]))


def aggregate(panels):
    n=sum(p['n'] for p in panels)
    return dict(panels=len(panels), n=n,yes=sum(p['yes'] for p in panels),
                duration31_wrong=sum(p['elapsed_first_31']['error'] for p in panels),
                finish31_wrong=sum(p['finish_first_31']['error'] for p in panels),
                duration9_wrong=sum(p['elapsed_first_9']['error'] for p in panels),
                duration31_yes=sum(p['elapsed_first_31']['yes'] for p in panels),
                wrong_yes=sum(p['elapsed_first_31']['error'] and p['elapsed_first_31']['yes']>=16 for p in panels),
                wrong_no=sum(p['elapsed_first_31']['error'] and p['elapsed_first_31']['yes']<16 for p in panels),
                duration31_bias_up=sum(p['elapsed_first_31']['bias_pp']>0 for p in panels),
                earliest_finish31_yes=sum(p['finish_first_31']['yes'] for p in panels),
                min_mean_max_panel_bias_pp=[min(p['elapsed_first_31']['bias_pp'] for p in panels),
                      sum(p['elapsed_first_31']['bias_pp'] for p in panels)/len(panels),
                      max(p['elapsed_first_31']['bias_pp'] for p in panels)],
                auc_shorter_median=median(p['auc_shorter'] for p in panels),
                panel_auc_above_half=sum(p['auc_shorter']>.5 for p in panels),
                deciles=[{'n':sum(p['elapsed_deciles'][j]['n'] for p in panels),
                          'yes':sum(p['elapsed_deciles'][j]['yes'] for p in panels)} for j in range(10)])


def paired(reps):
    """Within each (condition,model,task), compare three same-task repetitions."""
    counts=Counter()
    task_scores=[]
    for triple in zip(*reps, strict=True):
        wins=ties=losses=0
        for a,b in combinations(triple,2):
            if a[0]!=b[0]:
                raise ValueError("task alignment")
            if a[2]==b[2]:
                continue
            pos,neg=(a,b) if a[2] else (b,a)
            if pos[1] < neg[1]:
                wins+=1
            elif pos[1] == neg[1]:
                ties+=1
            else:
                losses+=1
        counts.update(wins=wins,ties=ties,losses=losses)
        if wins+ties+losses:
            task_scores.append((wins+.5*ties)/(wins+ties+losses))
    return dict(counts,discordant_task_triples=len(task_scores),
                fraction_success_shorter=(counts['wins']+.5*counts['ties'])/sum(counts.values()),
                task_weighted_mean=sum(task_scores)/len(task_scores))


def main(folder):
    raw={c:{p.stem:read(p) for p in sorted((folder/c).glob('*.csv'))} for c in CONDITIONS}
    if any(len(v)!=12 for v in raw.values()):
        raise ValueError('all 36 projections required')
    panels={c:{k:describe(v) for k,v in vv.items()} for c,vv in raw.items()}
    group={c:aggregate(list(v.values())) for c,v in panels.items()}
    pairs={}
    for c,v in raw.items():
        pairs[c]={}
        for m in sorted({k.rsplit('-run',1)[0] for k in v}):
            pairs[c][m]=paired([v[f'{m}-run{i}'] for i in (1,2,3)])
    overlap={}
    for k,split in raw['split_prompt'].items():
        qa=raw['qa_tfas_optimized_sol'][k]
        overlap[k]={a:describe([row for row,other in zip(qa,split,strict=True) if (row==other)==same])
                    for a,same in [('same_projection',True),('changed_projection',False)]}
    out=dict(conditions=group,panels=panels,within_task=pairs,
             split_qa_overlap=overlap,additional_24=aggregate(list(panels[CONDITIONS[1]].values())+
                                                            list(panels[CONDITIONS[2]].values())),
             qa_changed_only=aggregate([p['changed_projection'] for p in overlap.values()]),
             pooled_all=aggregate([p for v in panels.values() for p in v.values()]))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(main(a.folder),indent=2)+'\n')
