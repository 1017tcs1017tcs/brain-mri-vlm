#!/usr/bin/env python3
"""Matched generate/label-scoring inference experiment at 1,024 px on the saved merged checkpoint."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.evaluate import write_json
from mri_vlm.experiments.baseline_benchmark.run import verify_checkpoint
from mri_vlm.experiments.label_scoring.settings import inference_config, VARIANTS


def main():
    from mri_vlm.experiments.label_scoring.verify import verify_run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=REPO/naming.config_path('step9'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); root = args.output.resolve()
    cfg = json.loads(args.config.read_text()); bc = json.loads((REPO/naming.current_path(cfg['baseline_config'])).read_text())
    validate_manifests(args.prepared)
    write_json(root/'checkpoint-verification.json', verify_checkpoint(args.checkpoint, REPO/naming.current_path(bc['reference_run'])))
    (root/'configs').mkdir(); (root/'worker-logs').mkdir()
    record = dict(status='running', config=cfg, started_utc=datetime.now(timezone.utc).isoformat(),
                  base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  validation_manifest_sha256=sha((args.prepared/'validation.csv').read_bytes()),
                  test_set_inference=False, worker_order=[])

    def worker(name, mode, config, profile=False):
        config_path = root/'configs'/f'{name}.json'; write_json(config_path, config)
        command = [sys.executable,'-u','-m','mri_vlm.inference.'+('stage_profiler' if profile else 'benchmark'),
                   '--mode',mode,'--config',str(config_path),'--source',str(args.source),
                   '--checkpoint',str(args.checkpoint),'--prepared',str(args.prepared),'--output',str(root/name)]
        if not profile:
            command += ['--batch-size',str(cfg['batch_size'])]
        write_json(root/'active-worker.json', dict(name=name, command=command))
        record['worker_order'].append(name); write_json(root/'run.json', record)
        print('Starting', name, flush=True)
        with (root/'worker-logs'/f'{name}.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=REPO)

    try:
        write_json(root/'run.json', record)
        for seed, order in zip(cfg['seeds'], cfg['trial_orders'], strict=True):
            for name in order:
                worker(f'{name}-seed{seed}', 'baseline', inference_config(bc,cfg,name,seed))
        for name in VARIANTS:
            worker(f'{name}-quality','quality',inference_config(bc,cfg,name))
        for name in VARIANTS:
            pc = json.loads((REPO/naming.config_path('step7')).read_text())
            pc.update({key: cfg[key] for key in ('batch_size', 'seeds', 'warmup_batches', 'stage_batches_per_trial')})
            pc['baseline_config'] = str(root/'configs'/f'{name}-quality.json')
            pc['performance_boundary'] = 'Use the unprofiled generation and label-scoring runs for timing.'
            worker(f'{name}-stages','stages',pc,profile=True)
        report = verify_run(root,args.prepared)
        write_json(root/'independent-verification.json',report)
        record.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat(),comparison=report['comparison'])
        write_json(root/'run.json', record)
        print("Label scoring quality check:", "passed" if report['comparison']['quality_gate_passed'] else "failed", flush=True)
    except Exception:
        record.update(status='failed',error=traceback.format_exc());write_json(root/'run.json',record)
        raise


if __name__ == '__main__':
    main()
