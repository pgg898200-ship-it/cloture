"""Exhaust all six-move placements and combine route and developer failures."""
import argparse
import gzip
from functools import cache
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np


MODEL_DOMAINS = {
    'claude-haiku-5-5': ('Gateway', 'Anthropic'),
    'claude-sonnet-5-5': ('Gateway', 'Anthropic'),
    'deepseek-v4.1-flash-flex': ('Neuralwatt', 'DeepSeek'),
    'gemini-3.8-flash': ('Gateway', 'Google'),
    'gemma-4-31b': ('Neuralwatt', 'Google'),
    'glm-5.3': ('Neuralwatt', 'Z.ai'),
    'glm-5.3-flash-flex': ('Neuralwatt', 'Z.ai'),
    'gpt-6-luna': ('Gateway', 'OpenAI'),
    'gpt-6.1-sol': ('Gateway', 'OpenAI'),
    'qwen-3.8-27b': ('Neuralwatt', 'Qwen'),
}
LABELS = "ABCDEFGHIJ"


def pack(bits):
    return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')


def partitions(models, column):
    groups = {}
    for i, model in enumerate(models):
        name = MODEL_DOMAINS[model][column]
        groups[name] = groups.get(name, 0) | (1 << i)
    return tuple(sorted(groups.values()))


def pairings(slots):
    if not slots:
        yield ()
        return
    first, *others = slots
    for i, second in enumerate(others):
        pair = (1 << first) | (1 << second)
        for tail in pairings(others[:i] + others[i + 1:]):
            yield (pair,) + tail


def menus(routes, developers):
    either = set(routes + developers)
    return {
        'route': sorted({0, *routes}),
        'developer': sorted({0, *developers}),
        'either': sorted({0, *either}),
        'mixed': sorted({0, *either, *(r | d for r, d in product(routes, developers))}),
        'any_two': sorted({0, *either, *(a | b for a,b in combinations(either, 2))}),
    }


class Trace:
    def __init__(self, rows, models):
        self.rows = rows
        self.n = len(models)
        self.q = len(rows)
        self.votes = np.array([[LABELS.index(v) if v in LABELS and len(v)==1 else -1
                                for v in row['votes']] for row in rows], dtype=np.int8)
        if any(v != '[invalid]' and (v not in LABELS or len(v)!=1) for row in rows for v in row['votes']):
            raise ValueError("Unrecognized answer encoding")
        counts = np.stack([(self.votes == i).sum(axis=1) for i in range(len(LABELS))],axis=1)
        self.leaders = counts.argmax(axis=1)
        self.all_bits = (1 << self.q) - 1
        languages = np.array([r.get('language','en') for r in rows])
        self.cohorts = {'all': self.all_bits, **{l:pack(languages == l) for l in sorted(set(languages))}}
        self.keydiff = pack(self.leaders != np.array([LABELS.index(row['target']) for row in rows]))

    @cache
    def certified_after(self, group, rewrite):
        kept = [i for i in range(self.n) if not group & 1 << i]
        if not kept:
            return 0
        votes = self.votes[:, kept]
        counts = np.stack([(votes == i).sum(axis=1) for i in range(len(LABELS))],axis=1)
        row = np.arange(self.q)
        lead = counts[row, self.leaders].copy()
        counts[row, self.leaders] = -1
        flexible = (votes < 0).sum(axis=1)
        if rewrite:
            flexible += group.bit_count()
        return pack(lead > counts.max(axis=1) + flexible)

    def test(self, groups, rewrite):
        certified = self.all_bits
        for g in groups:
            certified &= self.certified_after(g, rewrite)
            if not certified:
                break
        return certified


def summarize(trace, mask):
    return {name:{'certified':(mask & subset).bit_count(),
                  'disagree_key': (mask & subset & trace.keydiff).bit_count()}
            for name, subset in trace.cohorts.items()}


def details(trace, models, question, routes, developers):
    row = trace.rows[question]
    lead = LABELS[trace.leaders[question]]
    maximum_loss = trace.n + 1
    witness = None
    for r,d in product(routes, developers):
        selected = r|d
        for a in LABELS:
            if a == lead:
                continue
            rewritten = [a if (v=='[invalid]' or selected & 1 << i) else v for i,v in enumerate(row['votes'])]
            margin = rewritten.count(lead) - rewritten.count(a)
            if margin < maximum_loss:
                maximum_loss = margin
                name = lambda group: [models[i] for i in range(len(models)) if group & 1 << i]
                witness = {'rival': a, 'margin': margin, 'route':name(r),'developer':name(d),'completion':rewritten}
    return {'language':row.get('language','en'), 'subject':row['subject'], 'id':row['id'],
            'leader':lead,'recorded':row['votes'], 'witness':witness}


def report(data):
    models, rows = data['models'], data['rows']
    if set(models) != set(MODEL_DOMAINS) or len(models) != 10:
        raise ValueError("Unexpected model roster")
    trace = Trace(rows, models)
    old, dev = partitions(models,0), partitions(models,1)
    start = old[0]
    other = old[1]
    name = lambda layout: [[models[i] for i in range(len(models)) if g & 1 << i] for g in layout]
    def fixed(routes):
        return {mode:{key:summarize(trace,trace.test(masks,mode=='rewrite'))
                      for key,masks in menus(routes,dev).items()} for mode in ('rewrite','erase')}
    result = {'models':models,'cohorts':{k:v.bit_count() for k,v in trace.cohorts.items()},
              'original':fixed(old),'model_domains':MODEL_DOMAINS,'placements':{}}
    # Deterministic example for the minimal single-event repair.
    move_g = start & -start
    move_h = other & -other
    routes = (start ^ move_g, other ^ move_h, move_g | move_h)
    result['three_routes'] = {'routes':name(routes),'coverage':fixed(routes)}
    drift = trace.test(menus(routes,dev)['either'], True) & ~trace.test(menus(routes,dev)['mixed'], True)
    if drift:
        result['three_routes']['false_if_layers_combined'] = details(trace,models,(drift & -drift).bit_length()-1,routes,dev)
    # Show exact coverage for every unlabeled five-route placement achievable
    # using the minimum six moves. A pair wholly in each old route can stay.
    placements = []
    for layout in pairings(list(range(10))):
        if not (any(g & start == g for g in layout) and any(g & other == g for g in layout)):
            continue
        policy = menus(layout, dev)
        scores = {f'{fail}_{mode}':trace.test(policy[fail],mode=='rewrite')
                  for fail in ['route','either','mixed','any_two'] for mode in ['rewrite','erase']}
        placements.append((layout,scores))
    if len(placements) != 825:
        raise AssertionError("Expected 825 minimum-move matchings")
    result['placements']['count'] = len(placements)
    result['placements']['optimization'] = {}
    result['placements']['counts'] = []
    for layout,scores in placements:
        # Exact aggregate, English, and language-by-language counts; sufficient
        # to compare fixed placements or to select without consulting other sets.
        result['placements']['counts'].append({'routes':layout, 'counts':{
            key:{l:(bits & subset).bit_count() for l,subset in trace.cohorts.items()}
            for key,bits in scores.items()}})
    for key in placements[0][1]:
        totals = [(score[key].bit_count(),layout) for layout,score in placements]
        criterion=trace.cohorts['en']
        best = max((score[key]&criterion).bit_count() for layout,score in placements)
        layout,score = min((layout,score) for layout,score in placements if (score[key]&criterion).bit_count()==best)
        result['placements']['optimization'][key] = {
            'min_pooled':min(totals)[0],'max_pooled':max(totals)[0],
            'selected_on_english':name(layout), 'english_certified':best,
            'selected_per_language':summarize(trace,score[key]),
        }
    # Study the minimum topology that can certify any dissent. With one pair
    # and eight singleton routes, a pair originating on one old route leaves
    # two calls on that route and one on the other (seven moved calls).
    singletons = tuple(1 << i for i in range(10))
    result['singletons'] = {'coverage':fixed(singletons)}
    near = []
    for i,j in combinations(range(10),2):
        pair = (1 << i) | (1 << j)
        layout = (pair,) + tuple(bit for bit in singletons if bit & pair == 0)
        origin = 7 if pair & start in (0,pair) else 8
        bits = trace.test(menus(layout,dev)['mixed'],True)
        near.append({'pair':[models[i],models[j]],'moves':origin,'summary':summarize(trace,bits)})
    result['one_pair_routes'] = near
    # Compare same placement and same recorded items; report a witness for the
    # largest difference between checking the layers separately and together.
    delta,layout,scores = max(((s['either_rewrite'] & ~s['mixed_rewrite']).bit_count(),l,s)
                               for l,s in placements)
    selected = scores['either_rewrite'] & ~scores['mixed_rewrite']
    result['largest_separate_mixed_difference']={'difference':delta, 'routes':name(layout),
            'either':scores['either_rewrite'].bit_count(), 'mixed':scores['mixed_rewrite'].bit_count()}
    if selected:
        english = selected & trace.cohorts['en']
        # Prefer an actual dissent on a fully resolved item for the worked example.
        preferred = pack([r['subject']=='history' and '[invalid]' not in r['votes']
                          and len(set(r['votes'])) > 1 for r in rows]) & english
        pool = preferred or english or selected
        index = (pool & -pool).bit_length()-1
        result['largest_separate_mixed_difference']['example']=details(trace,models,index,layout,dev)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('votes',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    raw=args.votes.read_bytes()
    payload=gzip.decompress(raw) if args.votes.suffix=='.gz' else raw
    data=json.loads(payload)
    result=report(data)
    result['source']={k:data.get(k) for k in ('dataset','revision')}
    result['source']['uncompressed_sha256']=hashlib.sha256(payload).hexdigest()
    args.output.write_text(json.dumps(result, sort_keys=True, separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
