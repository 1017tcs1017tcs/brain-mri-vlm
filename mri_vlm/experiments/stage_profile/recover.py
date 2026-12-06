#!/usr/bin/env python3
"""Recover the stage profile after the trace annotation count failed."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path

from mri_vlm.common import PREPARED
from mri_vlm.inference.evaluate import write_json
from mri_vlm.experiments.stage_profile.run import remote_metrics
from mri_vlm.experiments.stage_profile.verify import verify_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--prepared',type=Path,default=PREPARED)
    args=p.parse_args();root=args.run_dir.resolve();recovery=root/'recovery'
    recovery.mkdir(exist_ok=True)
    report=verify_run(root,args.prepared,recover_trace_annotations=True)
    write_json(root/'recovered-verification.json',report)
    for t in report['traces']:
        write_json(recovery/f'trace-{t["seed"]}-summary.json',t)
    recovery_record = dict(status='passed', measurement_job=root.name, recovery_job=os.environ.get('SLURM_JOB_ID'),
                           recovered_utc=datetime.now(timezone.utc).isoformat(),
                           correction='Count CPU batch annotations without mirrored GPU annotations.',
                           new_inference=False, test_set_inference=False, metrics=remote_metrics(report))
    write_json(recovery/'run.json', recovery_record)
    print('Recovered stage profile and per-seed trace summaries')


if __name__ == '__main__':
    main()
