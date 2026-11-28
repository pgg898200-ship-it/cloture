"""Compare latency and success within matched (task, model) triplets.

python taskflow_timing.py PATH_TO_SINGLE_PROMPT_PARQUETS
Download single_prompt/*.parquet at revision a5ec6ad8428715a689ee62cf7cef82334773c958
of JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories. Requires pyarrow.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

import pyarrow.parquet as pq


def summarize(data):
    result = {}
    for model in ("gemini_3_7_flash", "luna", "mini", "terra"):
        triples = defaultdict(list)
        for run in range(1, 4):
            table = pq.read_table(
                data / f"{model}-run{run}.parquet",
                columns=["instance_id", "started_at", "finished_at", "resolved"],
            )
            seen = set()
            for row in table.to_pylist():
                key = row["instance_id"]
                assert key not in seen
                seen.add(key)
                finished = datetime.fromisoformat(row["finished_at"].replace("Z", "+00:00"))
                started = datetime.fromisoformat(row["started_at"].replace("Z", "+00:00"))
                seconds = (finished - started).total_seconds()
                assert seconds >= 0 and type(row["resolved"]) is bool
                triples[key].append((seconds, int(row["resolved"])))
        assert len(triples) == 700 and all(len(rows) == 3 for rows in triples.values())
        fast = slow = total = discordant = 0
        for rows in triples.values():
            rows.sort()
            assert len({seconds for seconds, _ in rows}) == 3
            fast += rows[0][1]
            slow += rows[-1][1]
            total += sum(score for _, score in rows)
            discordant += len({score for _, score in rows}) > 1
        result[model] = dict(tasks=len(triples), fastest_solved=fast, slowest_solved=slow,
                             all_solved=total, all_runs=3 * len(triples), discordant_tasks=discordant)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(summarize(parser.parse_args().data), indent=2))
