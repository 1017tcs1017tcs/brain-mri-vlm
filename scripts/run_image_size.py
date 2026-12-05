#!/usr/bin/env python3
"""Matched 2048/1024 inference experiment on the saved merged checkpoint."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback

from evaluate import write_json
from run_baseline_benchmark import verify_checkpoint
from image_size_utils import inference_config
from verify_data import REPO, sha, validate_manifests


def main():
    from verify_image_size import verify_run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=REPO/'configs/image_size.json')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=REPO/'data/prepared-v3-conservative-patients')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); root = args.output.resolve()
    cfg = json.loads(args.config.read_text()); bc = json.loads((REPO/cfg['baseline_config']).read_text())
    validate_manifests(args.prepared)
    write_json(root/'checkpoint-verification.json', verify_checkpoint(args.checkpoint, REPO/bc['reference_run']))
    (root/'configs').mkdir(); (root/'worker-logs').mkdir()
    record = dict(status='running', config=cfg, started_utc=datetime.now(timezone.utc).isoformat(),
                  base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  validation_manifest_sha256=sha((args.prepared/'validation.csv').read_bytes()),
                  test_set_inference=False, worker_order=[])

    def worker(name, mode, config, profile=False):
        config_path = root/'configs'/f'{name}.json'; write_json(config_path, config)
        command = [sys.executable,'-u',str(REPO/'scripts'/('profile_baseline.py' if profile else 'benchmark.py')),
                   '--mode',mode,'--config',str(config_path),'--source',str(args.source),
                   '--checkpoint',str(args.checkpoint),'--prepared',str(args.prepared),'--output',str(root/name)]
        if not profile:
            command += ['--batch-size',str(cfg['batch_size'])]
        write_json(root/'active-worker.json', dict(name=name, command=command))
        record['worker_order'].append(name); write_json(root/'run.json', record)
        print('Starting', name, flush=True)
        with (root/'worker-logs'/f'{name}.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    try:
        write_json(root/'run.json', record)
        for seed, order in zip(cfg['seeds'], cfg['trial_orders'], strict=True):
            for name in order:
                worker(f'{name}-seed{seed}', 'baseline', inference_config(bc,cfg,name,seed))
        for name in cfg['longest_edges']:
            worker(f'{name}-quality','quality',inference_config(bc,cfg,name))
        for name in cfg['longest_edges']:
            pc = json.loads((REPO/'configs/stage_profile.json').read_text())
            pc.update({key: cfg[key] for key in ('batch_size', 'seeds', 'warmup_batches', 'stage_batches_per_trial')})
            pc['baseline_config'] = str(root/'configs'/f'{name}-quality.json')
            pc['performance_boundary'] = 'Use the unprofiled image-size runs for timing.'
            worker(f'{name}-stages','stages',pc,profile=True)
        report = verify_run(root,args.prepared)
        write_json(root/'independent-verification.json',report)
        record.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat(),comparison=report['comparison'])
        write_json(root/'run.json', record)
        print("Image-size comparison quality check:", "passed" if report['comparison']['quality_gate_passed'] else "failed", flush=True)
    except Exception:
        record.update(status='failed',error=traceback.format_exc());write_json(root/'run.json',record)
        raise


if __name__ == '__main__':
    main()
