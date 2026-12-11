"""Build worker configs from the frozen FP16 baseline."""
from copy import deepcopy
import json

from mri_vlm import naming
from mri_vlm.common import REPO
from mri_vlm.experiments.label_scoring.settings import LABEL_TOKEN_IDS

REFERENCE = REPO/'experiments/06-baseline-benchmark/runs/13932242'
VARIANTS = {'step10':['baseline','int8','nf4'], 'step12':['baseline','image1024','combined']}


def read(path):
    return json.loads(path.read_text())


def baseline_config():
    return read(REPO/naming.config_path('step6'))


def settings(stage):
    cfg = read(REPO/naming.config_path(stage))
    names = cfg['variants']
    counts = [cfg[k] for k in ('batch_size','warmup_batches','measured_batches','stage_batches_per_trial')]
    if (cfg['stage'] != stage or not names or not set(names) <= set(VARIANTS[stage])
            or any(type(n) is not int or n < 1 for n in counts) or not cfg['seeds']
            or len(cfg['trial_orders']) != len(cfg['seeds'])
            or any(sorted(order) != sorted(names) for order in cfg['trial_orders'])):
        raise ValueError('Unsupported variants or an incomplete trial schedule')
    return cfg


def inference_config(baseline, variant, seed=None):
    if variant not in set(VARIANTS['step10'] + VARIANTS['step12']):
        raise ValueError('Unrecognized setting')
    cfg = deepcopy(baseline)
    cfg['processor_longest_edge'] = 1024 if variant in ('image1024','combined') else 2048
    if variant in ('int8','nf4'):
        cfg['weight_precision'] = variant
    if variant == 'combined':
        cfg.update(decode='label-scoring', label_token_ids=dict(LABEL_TOKEN_IDS))
    if seed is not None:
        cfg['benchmark']['baseline_seeds'] = [seed]
    return cfg


def workers(cfg, bc):
    bc = deepcopy(bc)
    bc['benchmark'].update(warmup_batches=cfg['warmup_batches'], baseline_measured_batches=cfg['measured_batches'])
    for seed,order in zip(cfg['seeds'], cfg['trial_orders'], strict=True):
        for name in order:
            yield f'{name}-seed{seed}', 'baseline', inference_config(bc, name, seed)
    for mode in ('quality','stages'):
        for name in cfg['variants']:
            yield f'{name}-{mode}', mode, inference_config(bc, name)
