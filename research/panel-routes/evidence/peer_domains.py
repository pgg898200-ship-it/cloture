"""Independent domain-subset review adapted from the companion conversation. Run directly."""
import importlib.util
from itertools import combinations
from pathlib import Path
import random
import sys

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    out = importlib.util.module_from_spec(spec)
    sys.modules[name] = out
    spec.loader.exec_module(out)
    return out

def panels(path):
    panel_cls = module(path, 'other_panel').Panel
    rng = random.Random(1421)
    checks = 0
    for _ in range(400):
        n = rng.randrange(3,13)
        domains = [str(rng.randrange(1,6)) for i in range(n)]
        names = ('A','B','C','D')
        v = [rng.choice(names + (None,)) for i in range(n)]
        p = panel_cls({str(i):d for i,d in enumerate(domains)}, names)
        for i,l in enumerate(v):
            if l is not None:
                p.record(str(i),l)
        for f in range(4):
            d = p.certify(f)
            for rival,gap in d.bounds:
                # Enumerate all sets of faulty domains; reassign all votes in each
                # selected domain and all unresolved slots to this rival.
                worst = n+1
                for count in range(min(f,len(set(domains)))+1):
                    for faulty in combinations(sorted(set(domains)),count):
                        ballots = [rival if l is None or g in faulty else l
                                   for l,g in zip(v, domains)]
                        worst = min(worst, ballots.count(d.leader)-ballots.count(rival))
                assert worst == gap
                checks += 1
            completion = list(p.completion(d).values())
            assert completion.count(d.leader)-completion.count(d.rival)==d.margin
    return checks

if __name__ == "__main__":
    print(panels(Path(__file__).resolve().parents[1] / "panelcert.py"))
