"""One-factor decode settings: the same 1,024 px inputs, generate vs label scoring."""
from copy import deepcopy

VARIANTS = ('generate', 'label_scoring')
LABEL_TOKEN_IDS = {'glioma': 45804, 'meningioma': 21290, 'notumor': 441, 'pituitary': 29961}


def inference_config(baseline, cfg, variant, seed=None):
    if variant not in VARIANTS:
        raise ValueError('Unknown decode variant')
    result = deepcopy(baseline)
    result['processor_longest_edge'] = cfg['processor_longest_edge']
    if variant == 'label_scoring':
        result['decode'] = 'label-scoring'
        result['label_token_ids'] = dict(cfg['label_token_ids'])
    result['benchmark']['warmup_batches'] = cfg['warmup_batches']
    result['benchmark']['baseline_measured_batches'] = cfg['measured_batches']
    if seed is not None:
        result['benchmark']['baseline_seeds'] = [seed]
    return result
