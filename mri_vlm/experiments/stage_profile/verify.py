#!/usr/bin/env python3
"""Verify stage timings, trace activity and predictions against the control."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics

from mri_vlm import naming
from mri_vlm.common import PREPARED, read_csv, REPO
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.prediction_check import verify_predictions
from mri_vlm.inference.stage_timing import stage_times, summarize_stages, trace_summary
from mri_vlm.experiments.baseline_benchmark.verify import check_coverage, lines, read, sample_key, verify_timings


def output_equal(a, b):
    if any(a[key] != b[key] for key in ('paths', 'input_tokens', 'generated_token_counts')):
        return False
    return (len(a['predictions']) == len(b['predictions'])
            and all(x[key] == y[key] for x, y in zip(a['predictions'], b['predictions'], strict=True)
                    for key in ('raw_response', 'prediction', 'generated_token_ids')))


def check_profile(samples, controls, rows, cfg, mode):
    phases = [('warmup', cfg['warmup_batches'])]
    if mode == 'stages':
        phases.append(('measured', cfg['stage_batches_per_trial']))
    else:
        phases.extend([('profiler_warmup', 1), ('trace', cfg['trace_batches_per_trial'])])
    check_coverage(samples, cfg['seeds'], phases)
    labels = {r['path']: r['label'] for r in rows}
    matches = 0
    for r in samples:
        trial, phase, iteration = sample_key(r)
        control = controls.get((trial, 'warmup' if phase == 'warmup' else 'measured', iteration))
        if not control or r['seed'] != control['seed'] or r['paths'] != control['paths']:
            raise ValueError('Profile samples must use the corresponding control inputs')
        for prediction, path in zip(r['predictions'], r['paths'], strict=True):
            if prediction['path'] != path or prediction['true_label'] != labels[path]:
                raise ValueError('Prediction/image association changed')
        matches += output_equal(r, control)
        r['stages'] = stage_times(r['spans'], r['elapsed_ns'])
        if not 0 < r['peak_allocated_bytes'] <= r['peak_reserved_bytes']:
            raise ValueError('Invalid CUDA memory accounting')
    return matches


def verify_run(root,prepared,recover_trace_annotations=False):
    validate_manifests(prepared)
    record=read(root/'run.json');cfg=record['config']
    if recover_trace_annotations:
        if record['status']!='failed' or not record.get('error','').endswith('ValueError: Invalid trace windows/GPU activity\n'):
            raise ValueError('Recovery is limited to the recorded duplicate-annotation postprocessing failure')
    elif record['status'] not in ('running','passed'):
        raise ValueError('Run failed')
    if record['test_set_inference']:
        raise ValueError('Run used the test set')
    rows = read_csv(prepared/'validation.csv')
    ref = REPO/naming.current_path(cfg['reference_run'])
    worker = read(root/'control/run.json')
    if worker['status'] != 'passed' or worker['test_set_inference']:
        raise ValueError('Control worker failed or used the test set')
    controls = lines(root/'control/timings.jsonl')
    control = verify_timings(root/'control', worker['config'], rows, 'baseline', controls)
    lookup = {sample_key(r): r for r in controls}
    old = {sample_key(r): r for r in lines(ref/'baseline/timings.jsonl')}
    exact = sum(key in old and old[key]['seed'] == r['seed'] and output_equal(r, old[key])
                for key, r in lookup.items())
    reports, profiles, traces = {}, {}, []
    matches = 0
    for mode in ('stages', 'traces'):
        folder = root/mode
        worker = read(folder/'run.json')
        if worker['status'] != 'passed' or worker['test_set_inference']:
            raise ValueError('Profile worker failed or used the test set')
        samples = lines(folder/'samples.jsonl')
        profiles[mode] = samples
        matches += check_profile(samples, lookup, rows, cfg, mode)
        if mode == 'traces':
            for seed in cfg['seeds']:
                with gzip.open(folder/f'trace-{seed}.json.gz', 'rt') as stream:
                    traces.append(dict(seed=seed, **trace_summary(json.load(stream))))
        with (folder/'gpu-samples.csv').open() as stream:
            gpu = list(csv.DictReader(stream, skipinitialspace=True))
        if not gpu:
            raise ValueError('Missing GPU telemetry')
        stats = {}
        for key in ('gpu_utilization_percent', 'memory_controller_utilization_percent', 'memory_used_MiB', 'power_W'):
            values = [float(r[key]) for r in gpu]
            stats[key] = dict(mean=statistics.mean(values), min=min(values), max=max(values))
        reports[mode] = dict(samples=len(gpu), scope='entire worker sampling period, including warmups and output writes',
                             values=stats)
    summary = summarize_stages(profiles['stages'])
    measured = [r for r in profiles['stages'] if r['phase'] == 'measured']
    total = sum(r['elapsed_ns'] for r in measured)
    matched = [lookup[sample_key(r)]['elapsed_ns'] for r in measured]
    sub = {}
    for name in ('image_read', 'processor', 'postprocessing'):
        sub[name] = statistics.mean(sum(s['wall_ns'] for s in r['spans'] if s['name'] == name)/1e6 for r in measured)
    return dict(status='passed', control=control, stage_profile=summary, cpu_substage_mean_ms=sub,
                control_step6_exact_batches=exact, instrumented_exact_batches=matches,
                matched_control_mean_ms=statistics.mean(matched)/1e6,
                synchronized_stage_overhead_fraction=total/sum(matched)-1,
                control_drift_fraction=control['mean_batch_ms']/read(ref/'baseline/summary.json')['mean_batch_ms']-1,
                trace_gpu_activity_fraction=sum(t['gpu_activity_busy_us'] for t in traces)/sum(t['batch_window_us'] for t in traces),
                traces=traces, gpu_telemetry=reports,
                quality_reference=verify_predictions(rows, lines(ref/'quality/predictions.jsonl')),
                quality_scope='FP16 baseline validation scores. Exact output matches are counted separately.',
                test_set_inference=False, optimizations_implemented=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args=parser.parse_args()
    report=verify_run(args.run_dir,args.prepared)
    (args.run_dir/'independent-verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('Verified stage timings, CUDA traces and control predictions')


if __name__=='__main__':
    main()
