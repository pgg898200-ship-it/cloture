"""Exact bounded prefix replay on BurstGPT v2, shard 3. Requires NumPy and pandas."""
import argparse
import hashlib
import json
import struct
from tempfile import TemporaryDirectory
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

URL = "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv"
SHA = "2299986a07388aa303ec2c41d1131e756db650a39ed6ef9dfe7cc3d7f9a43b8f"

def needed(size):
    """Minimum wins at each prefix length for the fixed factor-20 rule."""
    power, wins, answer = 1, 0, []
    for k in range(1, size + 1):
        while power < 20 << k:
            power *= 3
            wins += 1
        answer.append(wins)
    return np.asarray(answer)

def histogram_time(ends, wins, need, front):
    n=len(need)
    if need[-1]>n:
        return front.copy()
    cuts=sorted({k for k in (8,16,32,64,n) if k<=n})
    ix=np.asarray(cuts)-1
    full_barrier=np.r_[needed(1)[0],need]
    # Required zero-length wins is ceil(log_3(20)) = 3, and cannot be attained.
    full_barrier[0]=3
    times=np.sort(ends,axis=1)
    rows=np.arange(len(times))
    lo=np.full(len(rows),-1)
    hi=np.full(len(rows),n)
    while np.any(lo+1<hi):
        active=lo+1<hi
        mid=np.maximum(0,(hi+lo)//2)
        known=ends<=times[rows,np.minimum(mid,n-1)][:,None]
        w=np.cumsum(known & wins,axis=1)[:,ix]
        losses=np.cumsum(known & ~wins,axis=1)[:,ix]
        prev=np.pad(losses[:,:-1],((0,0),(1,0)))
        kink=np.asarray(cuts)[None,:]-(losses-prev)
        decided=(w>=need[ix]).any(axis=1) | (kink-prev < full_barrier[kink]).all(axis=1)
        hi=np.where(active & decided,mid,hi)
        lo=np.where(active & ~decided,mid,lo)
    return np.minimum(front,np.where(hi==n,front,times[rows,np.minimum(hi,n-1)]))

def solve(starts, ends, wins, hybrid=False):
    """Inputs are B by N. Every time and certificate is calculated exactly."""
    b, n = wins.shape
    row = np.arange(b)
    need = needed(n)
    prefixes = np.cumsum(wins, axis=1)
    hits = prefixes >= need
    final = hits.any(axis=1)
    # For YES the earliest sufficient contiguous prefix is the first hit.
    # For NO the strongest remaining completion is all wins. Its maximum
    # after the finished prefix occurs at N. Already observed prefixes miss.
    losses = np.arange(1, n+1) - prefixes
    sufficient = np.where(final[:, None], hits, losses > n - need[-1])
    first = np.argmax(sufficient, axis=1)
    front = np.maximum.accumulate(ends, axis=1)[row, first]
    if need[-1] > n:
        front = starts[:, 0].copy()
    # Binary search distinct information states over sorted completion times.
    # Compare every prefix to its exact integer barrier at each query.
    times = np.sort(ends, axis=1)
    low = np.full(b, -1)
    high = np.full(b, n-1)
    while np.any(low+1 < high):
        active = low + 1 < high
        mid = (low + high) // 2
        observed = ends <= times[row, mid][:, None]
        worst = np.cumsum(observed & wins, axis=1)
        best = np.cumsum(~observed | wins, axis=1)
        decided = np.where(final, (worst>=need).any(axis=1), ~(best>=need).any(axis=1))
        high = np.where(active & decided, mid, high)
        low = np.where(active & ~decided, mid, low)
    dual = times[row,high].copy()
    if need[-1] > n:
        dual = starts[:,0].copy()
    assert np.all(dual<=front) and np.all(front<=times[:,-1])
    order = np.argsort(ends, axis=1, kind="stable")
    arrives = np.take_along_axis(wins, order, axis=1).cumsum(axis=1)>=need
    extra={}
    if hybrid:
        h=histogram_time(ends,wins,need,front)
        assert np.all(dual<=h) and np.all(h<=front)
        extra["hybrid_s"]=h-starts[:,0]
    return dict(**extra,launch_span_s=starts[:,-1]-starts[:,0],yes=final, start_s=starts[:,0], wins=prefixes[:,-1],
                dual_s=dual-starts[:,0], contiguous_s=front-starts[:,0],
                barrier_s=times[:,-1]-starts[:,0], naive_yes=arrives.any(axis=1))

def blocks(t, end, good, size, offset):
    chunks = [(0,offset)] if offset else []
    full_stop = len(t)-(len(t)-offset)%size
    for lo in range(offset,full_stop,size*1024):
        chunks.append((lo,min(lo+size*1024,full_stop)))
    if full_stop<len(t):
        chunks.append((full_stop,len(t)))
    for lo,hi in chunks:
        count = min(size,hi-lo)
        if not count:
            continue
        shape=(-1,count)
        yield (lo, t[lo:hi].reshape(shape), end[lo:hi].reshape(shape), good[lo:hi].reshape(shape))

def measure(pool, streams, size, offset, endpoint, variant):
    t,term,positive=streams
    parts = []
    for base, starts, ends, has_tokens in blocks(t,term,positive,size,offset):
        wins = has_tokens if endpoint=="nonempty" else ~has_tokens
        out = pd.DataFrame(solve(starts,ends,wins,hybrid=(size==128 and offset==0 and variant=="original")))
        n=starts.shape[1]
        out["slot_start"]=np.arange(len(out))*n+base
        out["n"]=n
        if variant=="original" and size==128 and offset==0:
            out["peak_in_flight"]=[(np.searchsorted(s,s,side="right")-
                                    np.searchsorted(np.sort(e),s,side="right")).max()
                                   for s,e in zip(starts,ends)]
        parts.append(out)
    frame = pd.concat(parts,ignore_index=True)
    frame["model"], frame["log_type"] = pool
    frame["block_size"],frame["offset"] = size,offset
    frame["endpoint"],frame["variant"] = endpoint,variant
    assert frame.n.sum()==len(t)
    return frame

def summary(frame):
    rows=[]
    for name,items in [("all",frame),("YES",frame[frame.yes]),("NO",frame[~frame.yes])]:
        gain=items.contiguous_s-items.dual_s
        rows.append(dict(decision=name,panels=len(items),requests=int(items.n.sum()),
                         partial_panels=int((items.n<items.block_size).sum()),
                         earlier=int((gain>0).sum()),tied=int((gain==0).sum()),
                         gain_gt_1s=int((gain>1).sum()),gain_gt_2s=int((gain>2).sum()),
                         gain_p50_s=float(gain.median()) if len(gain) else None,
                         gain_p95_s=float(gain.quantile(.95)) if len(gain) else None,
                         gain_p99_s=float(gain.quantile(.99)) if len(gain) else None,
                         gain_max_s=int(gain.max()) if len(gain) else None,
                         gain_sum_s=int(gain.sum()),dual_sum_s=int(items.dual_s.sum()),
                         contiguous_sum_s=int(items.contiguous_s.sum()),barrier_sum_s=int(items.barrier_s.sum()),
                         arrival_only=int((items.naive_yes & ~items.yes).sum()),
                         launch_only=int((~items.naive_yes & items.yes).sum())))
    return rows

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,default=Path("BurstGPT_3.csv"))
    cli.add_argument("--output",type=Path,default=Path("."));args=cli.parse_args()
    if not args.input.exists():
        urllib.request.urlretrieve(URL,args.input)
    with args.input.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Source hash mismatch.")
    args.output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as temp:
        analyze(args,Path(temp))

def analyze(args,temp):
    # Keep identifiers out of the working arrays. Original rows with equal
    # submission timestamps are adjacent, so exact duplicate checks need
    # at most one second of full records in memory.
    handles={}
    record=struct.Struct("<iiBB")
    dtype=np.dtype([("timestamp","<i4"),("duration","<i4"),("positive","u1"),("duplicate","u1")])
    pools=[]
    counts=dict(request_rows=0,exact_duplicate_rows=0,positive_responses=0,zero_duration_rows=0)
    with args.input.open("rb") as source:
        assert next(source).strip()==b"Timestamp,Session ID,Elapsed time,Model,Request tokens,Response tokens,Total tokens,Log Type"
        previous=-1
        seen=set()
        for line in source:
            ts,_,duration,model,_,response,_,logtype=line.rstrip(b"\r\n").split(b",")
            stamp=float(ts)
            assert stamp.is_integer() and stamp>=previous
            stamp=int(stamp)
            if stamp!=previous:
                seen.clear()
                previous=stamp
            duplicate=line in seen
            seen.add(line)
            positive=int(response)>0
            elapsed=int(duration)
            assert elapsed>=0 and int(response)>=0
            pool=(model.decode(),logtype.decode())
            if pool not in handles:
                handles[pool]=(temp/str(len(pools))).open("wb")
                pools.append(pool)
            handles[pool].write(record.pack(stamp,elapsed,positive,duplicate))
            counts["request_rows"]+=1
            counts["exact_duplicate_rows"]+=duplicate
            counts["positive_responses"]+=positive
            counts["zero_duration_rows"]+=elapsed==0
    for handle in handles.values():
        handle.close()
    receipt=dict(**counts,pools=[])
    all_summary=[]
    main_frames=[]
    print("read",counts,flush=True)
    for pi,pool in enumerate(pools):
        records=np.memmap(temp/str(pi),mode="r",dtype=dtype)
        t=np.array(records["timestamp"])
        elapsed=records["duration"]
        end=t+elapsed
        good=records["positive"].astype(bool)
        streams=t,end,good
        sorted_end=np.sort(end)
        peak=0
        for i in range(0,len(t),10000):
            sub=t[i:i+10000]
            peak=max(peak,(np.searchsorted(t,sub,side="right")-np.searchsorted(sorted_end,sub,side="right")).max())
        receipt["pools"].append(dict(model=pool[0],log_type=pool[1],request_rows=len(t),
                                     empty=int((~good).sum()),zero_duration=int((elapsed==0).sum()),
                                     peak_in_flight=int(peak)))
        for variant in ("original","reverse_start_ties","dedup_all_fields"):
            if variant=="original":
                stream=streams
            else:
                order=(np.argsort(-t,kind="stable")[::-1] if variant=="reverse_start_ties" else records["duplicate"]==0)
                stream=tuple(z[order] for z in streams)
            configs=[(128,0,"nonempty")]
            if variant=="original":
                configs += [(128,0,"empty"),(128,64,"nonempty"),(32,0,"nonempty"),(32,16,"nonempty"),
                            (512,0,"nonempty"),(512,256,"nonempty")]
            for size,off,endpoint in configs:
                frame=measure(pool,stream,size,off,endpoint,variant)
                if size==128 and off==0 and variant=="original":
                    main_frames.append(frame)
                all_summary.extend(dict(**r,model=pool[0],log_type=pool[1],block_size=size,
                                        offset=off,endpoint=endpoint,variant=variant) for r in summary(frame))
            del stream
        del t, end, good, elapsed, order, streams, sorted_end, records, frame
        import gc
        gc.collect()
        print("finished",pool,flush=True)
    primary=pd.concat(main_frames,ignore_index=True)
    primary.to_csv(args.output/"burst_panels.csv.gz",index=False,chunksize=2048,compression={"method":"gzip","compresslevel":1,"mtime":0})
    aggregates=pd.DataFrame(all_summary)
    aggregates.to_csv(args.output/"burst_summary.csv",index=False)
    receipt["primary_totals"]={e:summary(x) for e,x in primary.groupby("endpoint")}
    # Illustrative panels are real, anonymous requests. Use median positive
    # advance, a chronological tie, and a negative verdict whenever present.
    sample=primary[(primary.endpoint=="nonempty") & (primary.n==128)].copy()
    sample["gain"]=sample.contiguous_s-sample.dual_s
    examples=[]
    for label,group in [("median_positive_gain",sample[sample.gain>0]),
                        ("tie",sample[sample.gain==0]),("negative",sample[~sample.yes])]:
        if group.empty:
            continue
        if label=="median_positive_gain":
            group=group.assign(dist=(group.gain-group.gain.median()).abs())
            group=group.sort_values(["dist","start_s"])
        else:
            group=group.sort_values("start_s")
        row=group.iloc[0]
        pi=pools.index((row.model,row.log_type))
        records=np.memmap(temp/str(pi),mode="r",dtype=dtype)
        terms=records[int(row.slot_start):int(row.slot_start+row.n)]
        starts=terms["timestamp"]-int(row.start_s)
        ends=starts+terms["duration"]
        examples.append(dict(selection=label,model=row.model,log_type=row.log_type,
                             start_s=int(row.start_s),slot_start=int(row.slot_start),decision=bool(row.yes),
                             dual_s=int(row.dual_s),contiguous_s=int(row.contiguous_s),barrier_s=int(row.barrier_s),
                             launches_s=starts.tolist(),ends_s=ends.tolist(),wins=terms["positive"].astype(int).tolist()))
    (args.output/"burst_examples.json").write_text(json.dumps(examples,indent=1)+"\n")
    (args.output/"burst_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    main()
