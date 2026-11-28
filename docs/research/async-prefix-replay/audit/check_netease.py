"""Compare two held-out endpoint annotations against the same middle annotations."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path


EXPECTED_FIXTURE = "fc30caa18ebffc422233f1e02ad414546f2c137c53b1cf683ff148d751fc9fd7"


def records(directory):
    files = [directory / f'NetEaseCrowd_part_{i}.csv' for i in range(1,16)]
    digests = {}
    for file in files:
        digests[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    # Pin all 15 ordered input digests together without redistributing the raw data.
    fixture = hashlib.sha256(''.join(digests.values()).encode('ascii')).hexdigest()
    if fixture != EXPECTED_FIXTURE:
        raise ValueError('Input partitions do not match the pinned revision')
    for file in files:
        with file.open(newline='') as fp:
            reader = csv.reader(fp)
            assert next(reader)[:5] == ['tasksetId', 'taskId', 'workerId', 'answer', 'completeTime']
            for set_id,task_id,worker,answer,time,*_ in reader:
                yield task_id,int(time),int(answer),set_id


def calculate(directory):
    counts = Counter()
    directions = Counter()
    for task_id, group in itertools.groupby(records(directory),key=lambda r: r[0]):
        group = sorted(group, key=lambda row: row[1])
        counts['all_tasks'] += 1
        counts['all_annotations'] += len(group)
        if len(group) < 3:
            counts['excluded_too_small'] += 1
            continue
        if group[0][1] == group[1][1] or group[-1][1] == group[-2][1]:
            counts['excluded_tied_endpoint_time'] += 1
            continue
        middle = Counter(row[2] for row in group[1:-1])
        winners = [label for label in middle if middle[label] == max(middle.values())]
        if len(winners) != 1:
            counts['excluded_tied_middle_plurality'] += 1
            continue
        first = group[0][2] == winners[0]
        last = group[-1][2] == winners[0]
        counts['eligible'] += 1
        counts['first_agrees'] += first
        counts['last_agrees'] += last
        counts['first_agrees_only'] += first and not last
        counts['last_agrees_only'] += last and not first
        directions[group[0][3]] += int(last) - int(first)
    return dict(counts=dict(counts), first_agreement=counts['first_agrees']/counts['eligible'],
                last_agreement=counts['last_agrees']/counts['eligible'],
                tasksets_with_higher_last=sum(d>0 for d in directions.values()),
                tasksets_with_lower_last=sum(d<0 for d in directions.values()),
                tasksets_tied=sum(d==0 for d in directions.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(json.dumps(calculate(parser.parse_args().directory), indent=2))
