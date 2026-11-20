#!/usr/bin/env python3
"""Check split membership and fingerprint readable source images."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'validation', 'test', 'excluded')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n').encode()


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def validate_manifests(prepared, policy_path=REPO / 'configs/data_policy.json'):
    policy = json.loads(policy_path.read_text())
    summary = json.loads((prepared / 'summary.json').read_text())
    rows = read_csv(prepared / 'inventory.csv')
    paths = {r['path'] for r in rows}
    if not rows or not all(paths) or len(paths) != len(rows):
        raise ValueError('Inventory paths must be nonempty and unique')
    labels = policy['labels']
    for row in rows:
        if (row['split'] not in SPLITS or row['label'] not in labels
                or row['label_id'] != str(labels.index(row['label']))):
            raise ValueError(f'Invalid split or label for {row["path"]}')
    for split in SPLITS:
        expected = {r['path']: r for r in rows if r['split'] == split}
        actual = read_csv(prepared / f'{split}.csv')
        if len(actual) != len(expected) or {r['path']: r for r in actual} != expected:
            raise ValueError(f'{split}.csv does not match the inventory')
    constraints = defaultdict(set)
    for row in rows:
        if row['split'] != 'excluded':
            constraints[('group', row['group_id'])].add(row['split'])
            if row['patient_key']:
                constraints[('patient', row['patient_key'])].add(row['split'])
    if any(len(splits) != 1 for splits in constraints.values()):
        raise ValueError('Known image/patient constraint crosses retained splits')
    return rows, policy, summary


def verify_source(source, rows):
    source = source.resolve()
    fingerprint = []
    for index, row in enumerate(sorted(rows, key=lambda r: r['path']), 1):
        path = (source / row['path']).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f'Source path escapes dataset root: {row["path"]}')
        fingerprint.append([row['path'], sha(path.read_bytes())])
        if index % 1000 == 0:
            print(f'Verified {index}/{len(rows)} source images', flush=True)
    return sha(canonical(fingerprint))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=REPO / 'data/prepared-v3-conservative-patients')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, _, summary = validate_manifests(args.prepared)
    source_hash = verify_source(args.source, rows)
    files = ['inventory.csv', *(f'{split}.csv' for split in SPLITS)]
    hashes = {name: sha((args.prepared / name).read_bytes()) for name in files}
    report = dict(status='passed', images_verified=len(rows),
                  counts=dict(Counter(r['split'] for r in rows)), final_inventory_sha256=hashes['inventory.csv'],
                  source_inventory_sha256=source_hash,
                  output_sha256=hashes, limitation=summary['limitation'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(f'Checked split membership and read {len(rows)} source images')


if __name__ == '__main__':
    main()
