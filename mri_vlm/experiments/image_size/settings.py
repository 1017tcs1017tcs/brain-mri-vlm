"""One-factor image-budget worker settings and interpretation of negative results."""
from copy import deepcopy


def inference_config(baseline, cfg, variant, seed=None):
    result = deepcopy(baseline)
    result['processor_longest_edge'] = cfg['longest_edges'][variant]
    result['benchmark']['warmup_batches'] = cfg['warmup_batches']
    result['benchmark']['baseline_measured_batches'] = cfg['measured_batches']
    if seed is not None:
        result['benchmark']['baseline_seeds'] = [seed]
    return result


def comparison(baseline, variant, reference_f1, baseline_quality, variant_quality, cfg):
    floor = reference_f1 - cfg['quality_max_macro_f1_drop']
    quality_pass = (variant_quality['macro_f1'] >= floor and
                    baseline_quality['macro_f1'] - variant_quality['macro_f1'] <= cfg['quality_max_macro_f1_drop'] and
                    variant_quality['invalid_count'] <= cfg['quality_max_invalid_count'])
    faster = variant['mean_batch_ms'] < baseline['mean_batch_ms']
    return dict(reference_macro_f1=reference_f1, validation_floor=floor,
                quality_gate_passed=quality_pass, faster=faster,
                preliminary_success=quality_pass and faster,
                speedup=baseline['mean_batch_ms']/variant['mean_batch_ms'],
                latency_reduction_fraction=1-variant['mean_batch_ms']/baseline['mean_batch_ms'],
                peak_allocated_reduction_fraction=1-variant['peak_allocated_bytes']/baseline['peak_allocated_bytes'],
                macro_f1_change=variant_quality['macro_f1']-baseline_quality['macro_f1'],
                interpretation='preliminary improvement within validation gate' if quality_pass and faster else
                    'quality gate failed; measured performance is not an accepted optimization' if not quality_pass else
                    'quality gate passed but no mean latency improvement')
