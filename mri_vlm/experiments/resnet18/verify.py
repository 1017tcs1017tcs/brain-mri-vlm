"""Check the saved selection and rescore the validation predictions independently."""
import argparse
import json
import math
from pathlib import Path

from mri_vlm.common import PREPARED, read_csv, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.evaluate import LABELS
from mri_vlm.inference.prediction_check import verify_predictions


def verify_run(root, prepared, weights):
    validate_manifests(prepared)
    run = json.loads((root/'run.json').read_text())
    if run['status'] != 'passed' or run['test_set_inference'] or run['labels'] != LABELS:
        raise ValueError('Invalid ResNet validation run')
    if not any(e['epoch'] == run['selected_epoch'] and math.isfinite(e['macro_f1']) for e in run['epochs']):
        raise ValueError('The selected epoch has no finite validation score')
    predictions = [json.loads(line) for line in (root/'predictions.jsonl').read_text().splitlines()]
    metrics = verify_predictions(read_csv(prepared/'validation.csv'), predictions)
    return dict(run, metrics=metrics, weights_sha256=sha(weights.read_bytes()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    parser.add_argument('--weights',type=Path,required=True)
    args = parser.parse_args()
    run = verify_run(args.run_dir,args.prepared,args.weights)
    print('Checked epoch',run['selected_epoch'],run['metrics'])
