"""Exact probabilities of an unresolved finite crossing under fixed missing slots."""
from argparse import ArgumentParser
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.replay import boundaries


def stopped_probability(n, h, missing, fill, p):
    # Uncrossed histories only. Absorbed mass contributes to the complement.
    numerator, denominator = p.as_integer_ratio()
    states = [1]
    total = 1
    for i in range(n):
        down, up = denominator-numerator, numerator
        if i in missing:
            down, up = int(not fill), int(fill)
        total *= down + up
        nxt = [0] * (i+2)
        for w, mass in enumerate(states):
            if w < h[i+1]:
                nxt[w] += down*mass
            if w+1 < h[i+1]:
                nxt[w+1] += up*mass
        states = nxt
    return Fraction(total-sum(states),total)


def probabilities(n, h, missing, p):
    lo = stopped_probability(n,h,missing,False,p)
    hi = stopped_probability(n,h,missing,True,p)
    return {'yes':lo,'no':1-hi,'ambiguous':hi-lo}


def encode(row):
    return {k:{'exact':str(v),'rate':float(v)} for k,v in row.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('outages.json'))
    args = parser.parse_args()
    n = 128
    h = boundaries(n,20)
    masks = {'none':[],'first':[0],'middle':[n//2],'last':[n-1],
             'first_eight':list(range(8)),'last_eight':list(range(n-8,n)),
             'every_16th':list(range(0,n,16))}
    doc = {'slots':n,'threshold':20,'cases':[]}
    for p in (Fraction(1,4),Fraction(1,2),Fraction(3,5),Fraction(3,4)):
        row = {'p':str(p),'masks':{},'single_slot_ambiguity':[]}
        for name,mask in masks.items():
            row['masks'][name] = {'zero_based_ids':mask,**encode(probabilities(n,h,set(mask),p))}
        for i in range(n):
            result = probabilities(n,h,{i},p)
            row['single_slot_ambiguity'].append(float(result['ambiguous']))
        doc['cases'].append(row)
    args.out.write_text(json.dumps(doc,indent=2)+'\n')


if __name__ == '__main__':
    main()
