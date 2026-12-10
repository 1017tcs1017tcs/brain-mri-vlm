"""Recompute validation scores, matched timings, memory and profile summaries from raw records."""
import argparse
import json
from pathlib import Path

from mri_vlm.common import PREPARED, read_csv
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.baseline_benchmark.verify import verify_timings
from mri_vlm.experiments.comparison.settings import REFERENCE, baseline_config, read, settings, workers
from mri_vlm.experiments.image_size.settings import comparison
from mri_vlm.inference.prediction_check import verify_predictions
from mri_vlm.inference.stage_timing import stage_times, summarize_stages
from mri_vlm.inference.workload import summarize


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_stages(folder, cfg):
    samples = lines(folder/'samples.jsonl')
    keys = [(r['seed'],r['phase'],r['iteration']) for r in samples]
    if len(set(keys)) != len(keys) or {r['seed'] for r in samples if r['phase'] == 'measured'} != set(cfg['seeds']):
        raise ValueError('Duplicate profile samples or a seed without measured batches')
    return summarize_stages([dict(r, stages=stage_times(r['spans'], r['elapsed_ns'])) for r in samples])


def verify_run(root, prepared):
    validate_manifests(prepared)
    rec = read(root/'run.json')
    cfg = settings(rec['config']['stage'])
    if rec['status'] not in ('running','passed') or rec['test_set_inference']:
        raise ValueError('Unexpected run state or test inference')
    rows = sorted(read_csv(prepared/'validation.csv'), key=lambda r:r['path'])
    plan = list(workers(cfg,baseline_config()))
    env = read(root/plan[0][0]/'environment.json')
    timed = {v:[] for v in cfg['variants']}
    quality, predictions, stages = {}, {}, {}
    for worker,mode,expected in plan:
        variant = worker.split('-')[0]
        folder = root/worker
        result = read(folder/'run.json')
        if result['status'] != 'passed' or result['test_set_inference'] or result['mode'] != mode:
            raise ValueError(f'Invalid worker state: {worker}')
        if mode == 'baseline':
            verify_timings(folder, expected, rows, mode)
            trial = cfg['seeds'].index(expected['benchmark']['baseline_seeds'][0])
            timed[variant].extend(dict(r,trial=trial) for r in lines(folder/'timings.jsonl'))
        elif mode == 'quality':
            pred = lines(folder/'predictions.jsonl')
            quality[variant] = verify_predictions(rows,pred)
            predictions[variant] = pred
        else:
            stages[variant] = verify_stages(folder,cfg)
    timing = {k:summarize(v) for k,v in timed.items()}
    reference = verify_predictions(rows, lines(REFERENCE/'quality/predictions.jsonl'))['macro_f1']
    comparisons = {}
    for v in cfg['variants'][1:]:
        for a,b in zip(timed['baseline'],timed[v],strict=True):
            if any(a[k] != b[k] for k in ('seed','phase','iteration','paths','images')):
                raise ValueError('Different timing workloads')
        comparisons[v] = comparison(timing['baseline'],timing[v],reference,quality['baseline'],quality[v],cfg)
        comparisons[v]['speedup_by_seed'] = [
            a['mean_batch_ms']/b['mean_batch_ms'] for a,b in zip(timing['baseline']['trials'],timing[v]['trials'],strict=True)]
    if 'combined' in timing:
        comparisons['decode_only'] = comparison(timing['image1024'],timing['combined'],reference,
                                                 quality['image1024'],quality['combined'],cfg)
        comparisons['decode_only']['matching_labels'] = sum(
            a['prediction']==b['prediction'] for a,b in zip(predictions['image1024'],predictions['combined'],strict=True))
    return dict(status='passed',stage=cfg['stage'],test_set_inference=False,hostname=env['hostname'],
                gpu_uuid=env['gpu_uuid'],slurm_job_id=rec['slurm_job_id'],timing=timing,quality=quality,
                stages=stages,comparisons=comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    args = parser.parse_args()
    result = verify_run(args.run_dir,args.prepared)
    print(json.dumps(result['comparisons'],indent=2))
