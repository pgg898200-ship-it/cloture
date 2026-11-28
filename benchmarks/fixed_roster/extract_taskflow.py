"""Extract timings and binary scores from the twelve pinned single-prompt shards.

Requires pyarrow. Existing parquet files in the cache directory are reused.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import shutil

import pyarrow.parquet as pq

BASE = 'https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories'
REV = 'a5ec6ad8428715a689ee62cf7cef82334773c958'
MODELS = ('gemini_3_7_flash', 'luna', 'mini', 'terra')
COLUMNS = ['instance_id', 'started_at', 'finished_at', 'resolved', 'reward', 'status']
ROOT = Path(__file__).resolve().parent


def extract(cache, output):
    manifest = json.loads((ROOT / 'taskflow_manifest.json').read_text())
    cache.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    for model in MODELS:
        for run in range(1, 4):
            name = f'{model}-run{run}'
            file = cache / (name + '.parquet')
            if not file.exists():
                with urlopen(f'{BASE}/resolve/{REV}/data/single_prompt/{file.name}', timeout=180) as response:
                    tmp = file.with_suffix('.partial')
                    with tmp.open('wb') as target:
                        shutil.copyfileobj(response, target)
                    tmp.replace(file)
            with file.open('rb') as source:
                digest = hashlib.file_digest(source, 'sha256').hexdigest()
            if digest != manifest[file.name]:
                raise ValueError(f'invalid digest on {file}')
            rows = sorted(pq.read_table(file, columns=COLUMNS).to_pylist(), key=lambda r:r['instance_id'])
            with (output / (name + '.csv')).open('w', newline='') as out:
                writer = csv.writer(out)
                writer.writerow(['instance_id', 'finished_at', 'elapsed_seconds', 'resolved'])
                for rank, row in enumerate(rows):
                    start = datetime.fromisoformat(row['started_at'])
                    finish = datetime.fromisoformat(row['finished_at'])
                    assert start.tzinfo is not None and finish.tzinfo is not None and finish >= start
                    assert row['resolved'] == (row['reward'] == 1.0)
                    writer.writerow([rank, finish.astimezone(timezone.utc).isoformat(timespec='microseconds'),
                                     (finish - start).total_seconds(), int(row['resolved'])])
            assert len(rows) == len({r['instance_id'] for r in rows}) == 700


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    a = parser.parse_args()
    extract(a.cache, a.output)
