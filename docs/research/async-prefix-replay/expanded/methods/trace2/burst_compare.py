"""Summarize paired clocks, before and after all launches become visible."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def compare(panels):
    results=[]
    for endpoint, frame in panels.groupby("endpoint"):
        strata=[("all","all",frame)]
        strata.extend((m,l,rows) for (m,l),rows in frame.groupby(["model","log_type"]))
        for model, log_type, pool in strata:
            for verdict,subset in (("all",pool),("YES",pool[pool.yes]),("NO",pool[~pool.yes])):
                if subset.empty:
                    continue
                for roster in ["predeclared","last_submission"]:
                    start=0 if roster=="predeclared" else subset.launch_span_s
                    exact=np.maximum(start,subset.dual_s)
                    for method in ("contiguous","hybrid","barrier"):
                        baseline=np.maximum(start,subset[method+"_s"])
                        saved=baseline-exact
                        assert (saved>=0).all()
                        results.append(dict(endpoint=endpoint,model=model,log_type=log_type,verdict=verdict,
                                            roster=roster,comparator=method,panels=len(subset),requests=int(subset.n.sum()),
                                            earlier=int((saved>0).sum()),ties=int((saved==0).sum()),
                                            gt2=int((saved>2).sum()),p50_s=float(saved.median()),
                                            p90_s=float(saved.quantile(.9)),p95_s=float(saved.quantile(.95)),
                                            p99_s=float(saved.quantile(.99)),max_s=int(saved.max()),
                                            sum_saved_s=int(saved.sum()),median_among_earlier_s=(
                                            float(saved[saved>0].median()) if (saved>0).any() else None)))
    return pd.DataFrame(results)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("."))
    folder=parser.parse_args().output
    compare(pd.read_csv(folder/"burst_panels.csv.gz")).to_csv(folder/"burst_comparisons.csv",index=False)
