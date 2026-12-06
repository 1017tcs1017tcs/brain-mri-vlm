#!/usr/bin/env python3
"""Run an unchanged control, stage diagnostics, and representative CUDA traces."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO
from mri_vlm.inference.evaluate import write_json
from mri_vlm.experiments.baseline_benchmark.run import verify_checkpoint
from mri_vlm.experiments.stage_profile.verify import verify_run


def remote_metrics(report):
    values=dict(control_mean_batch_ms=report['control']['mean_batch_ms'],
                control_throughput_images_s=report['control']['throughput_images_s'],
                control_drift_fraction=report['control_drift_fraction'],
                stage_overhead_fraction=report['synchronized_stage_overhead_fraction'],
                trace_gpu_activity_fraction=report['trace_gpu_activity_fraction'],
                reference_macro_f1=report['quality_reference']['macro_f1'],
                dominant_stage=report['stage_profile']['dominant_stage'],
                exact_control_batches=report['control_step6_exact_batches'],
                exact_instrumented_batches=report['instrumented_exact_batches'])
    for name,s in report['stage_profile']['stages'].items():
        values['stage_ms/'+name]=s['mean_ms']
        values['stage_fraction/'+name]=s['fraction']
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=REPO/naming.config_path('step7'))
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args=parser.parse_args();root=args.output
    cfg=json.loads(args.config.read_text());bc=json.loads((REPO/naming.current_path(cfg['baseline_config'])).read_text())
    write_json(root/'checkpoint-verification.json',verify_checkpoint(args.checkpoint,REPO/naming.current_path(bc['reference_run'])))
    record=dict(status='running',config=cfg,started_utc=datetime.now(timezone.utc).isoformat(),
                base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                test_set_inference=False,optimizations_implemented=False)
    try:
        write_json(root/'run.json',record)
        for mode in ('control','stages','traces'):
            if mode=='control':
                command=[sys.executable,'-u','-m','mri_vlm.inference.benchmark','--mode','baseline',
                         '--batch-size',str(cfg['batch_size']),'--config',str(REPO/naming.current_path(cfg['baseline_config']))]
            else:
                command=[sys.executable,'-u','-m','mri_vlm.inference.stage_profiler','--mode',mode,'--config',str(args.config)]
            command+=['--source',str(args.source),'--checkpoint',str(args.checkpoint),'--prepared',str(args.prepared),'--output',str(root/mode)]
            write_json(root/'active-worker.json',dict(mode=mode,command=command))
            print('Starting',mode,flush=True)
            (root/'worker-logs').mkdir(exist_ok=True)
            with (root/'worker-logs'/f'{mode}.log').open('x') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=REPO)
        report=verify_run(root,args.prepared)
        write_json(root/'independent-verification.json',report)
        record.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat(),metrics=remote_metrics(report))
        write_json(root/'run.json',record)
        print('Stage profiling and CUDA traces saved',flush=True)
    except Exception:
        record.update(status='failed',error=traceback.format_exc())
        write_json(root/'run.json',record)
        raise


if __name__=='__main__':
    main()
