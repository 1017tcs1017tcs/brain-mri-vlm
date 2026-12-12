"""Select from verified validation runs before any test inference."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO, canonical, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.comparison.settings import read, baseline_config, inference_config
from mri_vlm.experiments.comparison.verify import verify_run
from mri_vlm.experiments.resnet18.verify import verify_run as verify_resnet

REFERENCES = {'zero_shot', 'resnet18', 'baseline'}
MODELS = REFERENCES | {'int8', 'nf4', 'image1024', 'combined'}


def select(quant, combined):
    cfg = read(REPO/naming.config_path('step13'))
    decisions = {}
    for stage,report,names in [('step10',quant,['int8','nf4']),('step12',combined,['image1024','combined'])]:
        if report['stage'] != stage or report['status'] != 'passed' or report['test_set_inference']:
            raise ValueError('Expected both completed validation experiments')
        decisions.update({v:report['comparisons'][v]['quality_gate_passed'] for v in names})
    return cfg, decisions


def make_plan(quant, combined, resnet_run, resnet, prepared):
    validate_manifests(prepared)
    reports = []
    for root in (quant,combined):
        if read(root/'run.json')['status'] != 'passed':
            raise ValueError('Validation is not complete')
        reports.append(verify_run(root,prepared))
    cfg, decisions = select(*reports)
    saved = verify_resnet(resnet_run,prepared,resnet)
    bc = baseline_config()
    models = {'zero_shot':read(REPO/naming.config_path('step4')), 'resnet18':saved['config'],
              'baseline':inference_config(bc,'baseline')}
    for name,passed in decisions.items():
        if passed:
            models[name] = inference_config(bc,name)
    evidence = {}
    for name,path in [('quantization',quant/'summary.json'),('combined',combined/'summary.json'),
                      ('resnet18',resnet_run/'run.json')]:
        evidence[name] = dict(path=str(path.resolve().relative_to(REPO)),sha256=sha(path.read_bytes()))
    return dict(protocol=cfg, models=models, validation_passed=decisions, evidence=evidence,
                resnet_sha256=saved['weights_sha256'],batch_size=4,
                validation_sha256=sha((prepared/'validation.csv').read_bytes()),
                test_sha256=sha((prepared/'test.csv').read_bytes()))


def check_plan(path, prepared, resnet):
    """Read a frozen plan and check its shape before any test inference.

    The validation runs are not replayed and the digest is not rechecked, so an edited plan,
    manifest or ResNet checkpoint is no longer detected here.
    """
    plan = read(path)['plan']
    models = plan.get('models', {})
    if (not REFERENCES <= set(models) or not set(models) <= MODELS
            or not {'model_id', 'revision'} <= set(models['zero_shot'])
            or type(plan.get('batch_size')) is not int or plan['batch_size'] < 1
            or not {'quality_max_macro_f1_drop', 'candidates'} <= set(plan.get('protocol', {}))):
        raise ValueError('The frozen plan needs known models, the three references, a protocol and a positive batch size')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('quant','combined','resnet-run','resnet','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args = parser.parse_args()
    plan = make_plan(args.quant,args.combined,args.resnet_run,args.resnet,args.prepared)
    record = dict(plan=plan, digest=sha(canonical(plan)),frozen_utc=datetime.now(timezone.utc).isoformat())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        f.write(canonical(record))
    print('Frozen:',list(plan['models']),record['digest'])


if __name__ == '__main__':
    main()
