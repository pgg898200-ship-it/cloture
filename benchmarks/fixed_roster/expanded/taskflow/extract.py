"""Fetch and SHA-256 verify 36 pinned TaskFlow shards, emitting only scalar data."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen

import pyarrow.parquet as pq

BASE = 'https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories'
REV = 'a5ec6ad8428715a689ee62cf7cef82334773c958'
HERE = Path(__file__).resolve().parent
PROJECTION = ['instance_id', 'started_at', 'finished_at', 'resolved', 'reward', 'status']


def utc(value):
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None:
        raise ValueError("naive timestamp")
    return stamp.astimezone(timezone.utc)


def extract_one(item, cache, out):
    key, expected = item
    cache_path = cache / key
    cache_path.parent.mkdir(exist_ok=True, parents=True)
    if not cache_path.exists():
        for attempt in range(4):
            try:
                with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as f:
                    tmp = Path(f.name)
                    with urlopen(f'{BASE}/resolve/{REV}/{key}?download=true', timeout=160) as r:
                        shutil.copyfileobj(r, f, 1024 * 1024)
                with tmp.open('rb') as f:
                    digest = hashlib.file_digest(f, 'sha256').hexdigest()
                if (digest, tmp.stat().st_size) != (expected['sha256'], expected['bytes']):
                    raise ValueError(f"digest or length mismatch for {key}")
                tmp.replace(cache_path)
                break
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    else:
        with cache_path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected['sha256']:
                raise ValueError(f"invalid cached file {key}")
    rows = sorted(pq.read_table(cache_path, columns=PROJECTION).to_pylist(), key=lambda r:r['instance_id'])
    ids = [r['instance_id'] for r in rows]
    if len(rows) != len(set(ids)) or len(rows) != 700:
        raise ValueError(f"unexpected roster for {key}")
    target = out / Path(key).relative_to('data').with_suffix('.csv')
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.with_suffix('.tmp').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['instance_id', 'finished_at', 'elapsed_seconds', 'resolved'])
        for rank,r in enumerate(rows):
            t0,t1 = utc(r['started_at']),utc(r['finished_at'])
            if t1 < t0 or r['resolved'] not in (0,1) or r['resolved'] != (r['reward']==1):
                raise ValueError(f"inconsistent row in {key}")
            w.writerow([rank,t1.isoformat(timespec='microseconds'),(t1-t0).total_seconds(),int(r['resolved'])])
    target.with_suffix('.tmp').replace(target)
    print(key, 'verified', flush=True)
    return hashlib.sha256(json.dumps(ids,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    entries = json.loads((HERE/'manifest.json').read_text())
    if len(entries)!=36:
        raise ValueError("expected 36 shards")
    with ThreadPoolExecutor(a.workers) as pool:
        rosters = set(pool.map(lambda item: extract_one(item, a.cache, a.output),entries.items()))
    if len(rosters)!=1:
        raise ValueError("task IDs not identical across shards")
    print('all files share sorted-ID SHA-256', rosters.pop())


if __name__=='__main__':
    main()
