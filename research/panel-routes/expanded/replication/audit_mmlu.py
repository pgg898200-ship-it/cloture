"""Independent MMLU-Pro audit. Uses Python's integer arithmetic only.

python audit_mmlu.py --study ../archive --output mmlu_audit.json
To independently rejoin the original raw files too, add --zips /path/to/archives
(after running ../archive/fetch_archive.py with that cache).
"""
import argparse
from collections import Counter,defaultdict
from functools import cache
import gzip
from hashlib import sha256
import itertools
import json
from math import prod,comb,factorial
from pathlib import Path
import zipfile

SHAPES = [(5,5),(4,4,2),(4,3,3),(3,3,2,2),(2,)*5,(1,)*10]
SLUGS = ["claude-3-5-haiku","claude-3-5-sonnet","deepseek-chat","gemini-1.5-flash",
         "gemini-1.5-pro","Meta-Llama-3_1-8B","Meta-Llama-3_1-70B","gpt-4o-20","gpt-4o-mini","Qwen1.5"]
MODEL_NAMES = ["Claude Haiku","Claude Sonnet","DeepSeek V2.5","Gemini Flash","Gemini Pro","Llama 3.1 8B",
               "Llama 3.1 70B","GPT-4o","GPT-4o mini","Qwen 72B"]


def check_join(path, data):
    """Read raw IDs, full prompt options, answer key and prediction again."""
    assert data['models']==MODEL_NAMES
    canonical={r[0]:(r[1],r[2],r[3],r[4]) for r in data['rows']}
    unresolved = {}
    conflicting_indices = defaultdict(list)
    for i,slug in enumerate(SLUGS):
        p, = path.glob('*'+slug+'*.zip')
        assert sha256(p.read_bytes()).hexdigest()==data['archive_sha256'][p.name]
        verified={}
        with zipfile.ZipFile(p) as src:
            entry,=[x for x in src.namelist() if x.endswith('.json') and not x.startswith('__MACOSX/')]
            for row in json.loads(src.read(entry)):
                idx=row['question_id']
                assert idx not in verified
                target=canonical[idx]
                # Do not compare extracted free text. The test is for the
                # archived parsed answer field under the exact question and key.
                fingerprint=sha256(json.dumps([row['question'],row['options']],separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
                if row['answer']!=chr(65+row['answer_index']):
                    conflicting_indices[slug].append(idx)
                matches=(fingerprint,row['category'],row['answer'])==target[:3]
                answer=row['pred']
                valid=isinstance(answer,str) and len(answer)==1 and 65<=ord(answer)<65+len(row['options'])
                verified[idx]=answer if matches and valid else '?'
        unresolved[slug]=0
        for idx, data_row in canonical.items():
            actual=verified.get(idx,'?')
            assert actual==data_row[3][i],(idx,slug,actual,data_row[3][i])
            unresolved[slug]+=actual=='?'
    return {"unresolved":unresolved,"inconsistent_answer_index":dict(conflicting_indices)}


def compositions(capacity,k):
    if len(capacity)==1:
        if k<=capacity[0]:
            yield (k,)
        return
    for x in range(max(0,k-sum(capacity[1:])),min(k,capacity[0])+1):
        for tail in compositions(capacity[1:], k-x):
            yield (x,)+tail


@cache
def count_valid(counts,shape):
    """Count labeled assignments to ordered bins by multiplicity DP.

    counts has a coordinate for each observed class plus a final pending count;
    the first class leads. A bin's admissibility depends on its contents and the
    ORIGINAL panel. Each route's unknown reports are reassigned only once.
    """
    if len(counts)<2 or counts[0]<=max(counts[1:-1],default=0):
        return 0
    @cache
    def solve(capacity, remaining_bins):
        if not remaining_bins:
            return 1
        n=remaining_bins[0]; total=0
        for g in compositions(capacity,n):
            outside=tuple(x-y for x,y in zip(counts,g))
            margin=outside[0]-max(outside[1:-1],default=0)-outside[-1]
            if margin<=n: continue
            rest=tuple(x-y for x,y in zip(capacity,g))
            total+=prod(comb(x,y) for x,y in zip(capacity,g))*solve(rest,remaining_bins[1:])
        return total
    return solve(counts,shape)


def dedup_stats(rows):
    grouped=defaultdict(list)
    for row in rows: grouped[row[1]].append(row)
    kept=[min(cluster,key=lambda x:x[0]) for cluster in grouped.values()]
    return kept,dict(unique_question_option_pairs=len(grouped),extra_item_ids=len(rows)-len(grouped),
                     groups_with_multiple_ids=sum(len(x)>1 for x in grouped.values()),
                     groups_with_conflicting_keys=sum(len({r[3] for r in x})>1 for x in grouped.values()),
                     groups_with_different_ballots=sum(len({r[4] for r in x})>1 for x in grouped.values()))


def audit(rows,group_specs=None):
    out={}
    grouped=defaultdict(list)
    for _,_,subject,correct,ballot in rows:
        for name in (subject,'all','incomplete' if '?' in ballot else 'complete'):
            grouped[name].append((correct,ballot))
    for name,group in grouped.items():
        items=len(group)
        if group_specs: assert items==group_specs[name]['items']
        hist=Counter()
        for correct,ballot in group:
            votes=Counter(ballot)
            pending=votes.pop('?',0)
            leader=max(votes,key=votes.get,default=None)
            pattern=tuple(sorted(votes.values(),reverse=True))+(pending,)
            hist[pattern,leader!=correct]+=1
        group_out=[]
        for i,shape in enumerate(SHAPES):
            order=factorial(10)//prod(map(factorial,shape))
            relabelings=prod(map(factorial,Counter(shape).values()))
            yes=wrong=0
            for (pattern,disagrees),n in hist.items():
                success=count_valid(pattern,shape)*n
                yes+=success; wrong+=success*disagrees
            if group_specs:
                saved=group_specs[name]['layouts'][i]
                assert order==saved['distinct_partitions']*relabelings
                assert yes==saved['certified_item_assignments']*relabelings
                assert wrong==saved['key_disagreements_item_assignments']*relabelings
                assert abs(yes/(order*items)-saved['coverage'])<1e-14
            group_out.append(dict(shape='/'.join(map(str,shape)),coverage=yes/(order*items),
                                  expected_key_disagreements=wrong/order))
        out[name]=group_out
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--zips',type=Path)
    parser.add_argument('--output',type=Path,default=Path('mmlu_audit.json'))
    args=parser.parse_args()
    fixture=json.load(gzip.open(args.study/'votes.json.gz'))
    saved=json.loads((args.study/'results.json').read_bytes())
    join=check_join(args.zips,fixture) if args.zips else None
    rows=fixture['rows']
    validated=audit(rows,saved['groups'])
    kept,dedup=dedup_stats(rows)
    census=audit(kept)
    out=dict(archive_join=join, total_item_ids=len(rows),deduplication=dedup,
             independently_verified_per_group_layout_counts=len(validated)*len(SHAPES),
             primary=validated['all'],unique_question_options_keep_lowest_id=census['all'])
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
