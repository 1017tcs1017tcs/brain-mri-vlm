#!/usr/bin/env python3
"""Compare matched inputs, the decode change, quality, label agreement, timings and stage accounting."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from mri_vlm import naming
from mri_vlm.common import PREPARED, read_csv, REPO
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.prediction_check import verify_predictions
from mri_vlm.inference.stage_timing import summarize_stages
from mri_vlm.inference.workload import summarize
from mri_vlm.experiments.baseline_benchmark.verify import lines, read, sample_key, verify_timings
from mri_vlm.experiments.image_size.settings import comparison
from mri_vlm.experiments.label_scoring.settings import inference_config, VARIANTS
from mri_vlm.experiments.stage_profile.verify import check_profile, output_equal


def verify_run(root, prepared):
    validate_manifests(prepared)
    record = read(root/'run.json'); cfg = record['config']
    if record['status'] not in ('running','passed') or record['test_set_inference']:
        raise ValueError('Experiment failed or used test data')
    ref = REPO/naming.current_path(cfg['reference_run'])
    bc = naming.upgrade_config(read(ref/'frozen-baseline.json')['config'])
    rows = read_csv(prepared/'validation.csv')
    image_run = REPO/naming.current_path(cfg['image_size_run'])
    old = {(r['seed'], r['phase'], r['iteration']): r
           for s in cfg['seeds'] for r in lines(image_run/f'image1024-seed{s}'/'timings.jsonl')}
    previous = lines(image_run/'image1024-quality/predictions.jsonl')
    reference = verify_predictions(rows, lines(ref/'quality/predictions.jsonl'))
    timing, quality, stages, context, all_records, all_predictions = {}, {}, {}, {}, {}, {}
    exact_timing = exact_labels = exact_stages = 0

    def check_worker(folder):
        worker = read(folder/'run.json')
        if worker['status'] != 'passed' or worker['test_set_inference']:
            raise ValueError(f'Invalid validation worker: {folder.name}')

    for name in VARIANTS:
        combined = []
        for trial, seed in enumerate(cfg['seeds']):
            folder = root/f'{name}-seed{seed}'
            check_worker(folder)
            expected = inference_config(bc, cfg, name, seed)
            records = lines(folder/'timings.jsonl')
            verify_timings(folder, expected, rows, 'baseline', records)
            if name == 'generate':
                for r in records:
                    key = (seed, r['phase'], r['iteration'])
                    exact_timing += key in old and output_equal(r, old[key])
            combined.extend(dict(r, trial=trial) for r in records)
        combined.sort(key=sample_key)
        all_records[name] = combined
        timing[name] = summarize(combined)
        folder = root/f'{name}-quality'
        check_worker(folder)
        predictions = lines(folder/'predictions.jsonl')
        quality[name] = verify_predictions(rows, predictions)
        if name == 'generate':
            exact_labels = sum(a == b for a, b in zip(predictions, previous, strict=True))
        all_predictions[name] = predictions
        context[name] = dict(validation_input_token_counts=dict(Counter(p['input_tokens'] for p in predictions)),
                            validation_pixel_shapes=[list(x) for x in sorted({tuple(p['batch_pixel_values_shape']) for p in predictions})],
                            generated_token_range=[min(len(p['generated_token_ids']) for p in predictions),max(len(p['generated_token_ids']) for p in predictions)])
        folder = root/f'{name}-stages'
        check_worker(folder)
        samples = lines(folder/'samples.jsonl')
        lookup = {sample_key(r): r for r in combined}
        exact_stages += check_profile(samples, lookup, rows, cfg, 'stages')
        stages[name] = summarize_stages(samples)
        measured = [r for r in samples if r['phase'] == 'measured']
        context[name]['stage_pixel_shapes'] = [list(x) for x in sorted({tuple(r['pixel_values_shape']) for r in measured})]
        context[name]['stage_mean_input_tensor_bytes'] = statistics.mean(r['input_tensor_bytes'] for r in measured)
    for a,b in zip(all_records['generate'],all_records['label_scoring'],strict=True):
        if any(a[k]!=b[k] for k in ('trial','phase','iteration','seed','paths','images')):
            raise ValueError('Baseline and variant workloads are not paired')
    env = read(root/f"generate-seed{cfg['seeds'][0]}"/'environment.json')
    result = comparison(timing['generate'],timing['label_scoring'],reference['macro_f1'],quality['generate'],quality['label_scoring'],cfg)
    differing = []; violations = []; outside = 0
    for g, s in zip(all_predictions['generate'], all_predictions['label_scoring'], strict=True):
        outside += not s['top_token_is_label']
        if g['prediction'] != s['prediction']:
            item = dict(path=g['path'], true_label=g['true_label'], generate=g['prediction'], label_scoring=s['prediction'],
                        generate_raw_response=g['raw_response'], top_token_is_label=s['top_token_is_label'], margin=s['margin'])
            differing.append(item)
            if s['top_token_is_label']:
                violations.append(item)
    agreement = dict(images=len(all_predictions['generate']), matching_labels=len(all_predictions['generate'])-len(differing),
                     differing_labels=len(differing), top_token_not_label=outside,
                     disagreements_with_label_top_token=len(violations), differences=differing,
                     smallest_margin=min(p['margin'] for p in all_predictions['label_scoring']))
    paired = [dict(seed=s,order=cfg['trial_orders'][t],baseline_mean_ms=timing['generate']['trials'][t]['mean_batch_ms'],
                   variant_mean_ms=timing['label_scoring']['trials'][t]['mean_batch_ms'],
                   speedup=timing['generate']['trials'][t]['mean_batch_ms']/timing['label_scoring']['trials'][t]['mean_batch_ms']) for t,s in enumerate(cfg['seeds'])]
    return dict(status='passed',timing=timing,quality=quality,stages=stages,context=context,comparison=result,paired_trials=paired,agreement=agreement,
                baseline_exact_timing_batches=exact_timing,baseline_exact_validation_images=exact_labels,
                instrumented_exact_batches=exact_stages,
                gpu_uuid=env['gpu_uuid'],hostname=env['hostname'],test_set_inference=False,
                generate_drift_fraction=timing['generate']['mean_batch_ms']/read(image_run/'independent-verification.json')['timing']['image1024']['mean_batch_ms']-1)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args=parser.parse_args(); report=verify_run(args.run_dir,args.prepared)
    (args.run_dir/'independent-verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('Label scoring quality check:', 'passed' if report['comparison']['quality_gate_passed'] else 'failed',
          '; labels matching generate:',report['agreement']['matching_labels'],'/',report['agreement']['images'])
