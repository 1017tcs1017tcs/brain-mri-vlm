#!/usr/bin/env python3
"""Recompute the baseline timings, batch-size selection and validation scores."""
import argparse
import json
from pathlib import Path

from mri_vlm.common import PREPARED
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.prediction_check import verify_predictions
from mri_vlm.inference.workload import choose_batch, summarize


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sample_key(row):
    return row['trial'], row['phase'], row['iteration']


def check_coverage(records, seeds, phases):
    expected = {(t, phase, i) for t in range(len(seeds)) for phase, n in phases for i in range(n)}
    if len(records) != len(expected) or {sample_key(r) for r in records} != expected:
        raise ValueError('Missing or duplicate samples')


def verify_timings(folder, cfg, rows, mode, records=None):
    result = read(folder/'run.json')
    if records is None:
        records = lines(folder/'timings.jsonl')
    batch = result['batch_size']
    bc = cfg['benchmark']
    seeds = bc[f'{mode}_seeds']
    check_coverage(records, seeds, [('warmup', bc['warmup_batches']), ('measured', bc[f'{mode}_measured_batches'])])
    paths = {r['path'] for r in rows}
    for r in records:
        if (r['seed'] != seeds[r['trial']] or r['images'] != batch or len(r['paths']) != batch
                or len(set(r['paths'])) != batch or not paths.issuperset(r['paths'])):
            raise ValueError('Invalid timing batch or image paths')
        if not 0 < r['peak_allocated_bytes'] <= r['peak_reserved_bytes'] <= result['total_memory_bytes']:
            raise ValueError('Invalid CUDA memory accounting')
    return summarize(records)


def verify_run(root, prepared):
    inventory, _, _ = validate_manifests(prepared)
    rows = [r for r in inventory if r['split'] == 'validation']
    record = read(root/'run.json')
    if record['status'] != 'passed' or record['test_set_inference']:
        raise ValueError('Baseline benchmark failed')
    cfg = record['config']
    bc = cfg['benchmark']
    candidates = read(root/'sweep.json')
    checked = {}
    workers = ['audit', 'quality', 'baseline']
    for result in candidates:
        batch = result['batch_size']
        if result['status'] == 'oom':
            if result['process_exit_code'] != 42:
                raise ValueError('Invalid OOM exit code')
        elif result['status'] == 'passed' and result['process_exit_code'] == 0:
            folder = root/f'sweep-b{batch:03}'
            result['summary'] = verify_timings(folder, cfg, rows, 'sweep')
            checked[str(batch)] = result['summary']
            workers.append(folder.name)
        else:
            raise ValueError('Unexpected candidate failure')
    selected = choose_batch(candidates, bc['selection_memory_fraction'], bc['selection_throughput_tolerance'])
    for folder in workers:
        worker = read(root/folder/'run.json')
        if worker['status'] != 'passed' or worker['test_set_inference']:
            raise ValueError(f'Invalid validation worker: {folder}')
    metrics = verify_predictions(rows, lines(root/'quality/predictions.jsonl'))
    baseline = verify_timings(root/'baseline', cfg, rows, 'baseline')
    return dict(status='passed', selected_batch_size=selected, measured_batch_size=baseline['batch_size'],
                sweep=checked, baseline=baseline,
                quality_metrics=metrics, validation_images=len(rows), test_set_inference=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args=parser.parse_args()
    report=verify_run(args.run_dir,args.prepared)
    (args.run_dir/'independent-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Computed baseline timings, batch selection and validation scores')


if __name__=='__main__':
    main()
