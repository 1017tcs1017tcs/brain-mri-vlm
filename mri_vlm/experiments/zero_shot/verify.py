#!/usr/bin/env python3
"""Independently verify full validation coverage, raw-answer parsing, and metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path

from mri_vlm.common import PREPARED, read_csv, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.prediction_check import verify_predictions


def verify_run(root, prepared):
    validate_manifests(prepared)
    folder = root / 'fp16'
    record = json.loads((folder / 'run.json').read_text())
    if (record['status'] != 'passed' or record['stage'] != 'step4'
            or record['scope'] != 'zero-shot-validation' or record.get('test_set_inference')):
        raise ValueError('Incomplete zero-shot validation')
    predictions = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines()]
    rows = read_csv(prepared / 'validation.csv')
    verified = verify_predictions(rows, predictions)
    return dict(status='passed', unique_validation_images=len(rows),
                expected_supports=dict(Counter(r['label'] for r in rows)),
                metrics=verified, predictions_sha256=sha((folder / 'predictions.jsonl').read_bytes()),
                raw_response_counts=dict(Counter(r['raw_response'] for r in predictions)),
                predicted_label_counts=dict(Counter(r['prediction'] for r in predictions)),
                scoring_method='Independent Counter-based calculation; invalid outputs retained as errors',
                test_set_inference=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    args = parser.parse_args()
    report = verify_run(args.run_dir, args.prepared)
    (args.run_dir / 'independent-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Verified zero-shot predictions and scores for {report['unique_validation_images']} validation images")


if __name__ == '__main__':
    main()
