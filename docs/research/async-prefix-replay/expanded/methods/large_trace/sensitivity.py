"""Roster sensitivity on timed, terminal SWF jobs. Does not add observations."""

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from analyze_hpc import SOURCES, N, boundaries, decision_times


def replay(rows):
    h = boundaries(N)
    obs = []
    for i in range(0, len(rows), 512):
        part = rows[i : i + 512]
        end = part[:, :, 2] - part[:, :1, 0]
        win = part[:, :, 3] == 1
        e, y = decision_times(end, win, h, "envelope")
        f, z = decision_times(end, win, h, "fifo")
        assert np.all(y == z)
        obs.extend(zip(y.tolist(), (f - e).tolist()))
    return obs


def describe(obs):
    if not obs:
        return dict(panels=0)
    yes, delay = np.array(obs).T
    return dict(
        panels=len(obs),
        yes=int((yes == 1).sum()),
        no=int((yes == -1).sum()),
        earlier=int((delay > 0).sum()),
        median_saved_s=float(np.median(delay)),
        p90_saved_s=float(np.percentile(delay, 90)),
    )


def main():
    from analyze_hpc import read_jobs

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    hashes = json.loads((Path(__file__).parent / "source-sha256.json").read_text())
    result = {}
    for offset, rev in [(0, False), (64, False), (0, True)]:
        sites = {}
        pooled = []
        for site, filename in SOURCES.items():
            file = args.data / filename
            assert hashlib.sha256(file.read_bytes()).hexdigest() == hashes[filename]
            jobs, _, _ = read_jobs(file, offset=offset, reverse_ties=rev)
            obs = replay(jobs)
            sites[site] = describe(obs)
            pooled += obs
        result[f"offset={offset},reverse_id={rev}"] = dict(
            all=describe(pooled), by_site=sites
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
