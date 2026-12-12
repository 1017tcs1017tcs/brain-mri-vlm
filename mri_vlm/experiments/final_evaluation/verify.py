"""Check test coverage and predictions, then recompute the final test-relative quality gate."""
import argparse
from pathlib import Path

from mri_vlm.common import PREPARED, read_csv
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.comparison.settings import read
from mri_vlm.experiments.comparison.verify import lines
from mri_vlm.inference.evaluate import LABELS, parse_prediction, score_predictions


def check_rows(rows):
    if (not rows or len({r['path'] for r in rows}) != len(rows)
            or any(r['split'] != 'test' or r['label'] not in LABELS for r in rows)):
        raise ValueError('Expected unique, labeled test images')


def verify_predictions(rows, predictions):
    check_rows(rows)
    for row,p in zip(rows,predictions,strict=True):
        if (p['path']!=row['path'] or p['true_label']!=row['label']
                or parse_prediction(p['raw_response'])!=p['prediction']):
            raise ValueError('Test coverage or parsed label mismatch')
    return score_predictions(predictions)


def report(root, prepared):
    validate_manifests(prepared)
    frozen = read(root/'frozen.json')
    plan = frozen['plan']
    rows = sorted(read_csv(prepared/'test.csv'),key=lambda r:r['path'])
    quality = {name: verify_predictions(rows, lines(root/name/'predictions.jsonl')) for name in plan['models']}
    baseline = quality['baseline']['macro_f1']
    floor = baseline - plan['protocol']['quality_max_macro_f1_drop']
    comparisons = {name:dict(macro_f1_change=q['macro_f1']-baseline,
                              quality_gate_passed=q['macro_f1']>=floor and q['invalid_count']==0)
                   for name,q in quality.items() if name in plan['protocol']['candidates']}
    return dict(status='passed',test_set_inference=True,plan_sha256=frozen['digest'],
                test_macro_f1_floor=floor,quality=quality,comparisons=comparisons)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args = parser.parse_args()
    result = report(args.run_dir,args.prepared)
    print('Recomputed the held-out scores:',result['comparisons'])
