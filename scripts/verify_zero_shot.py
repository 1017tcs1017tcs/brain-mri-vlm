#!/usr/bin/env python3
"""Independently verify full validation coverage, raw-answer parsing, and metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from verify_data import REPO, read_csv, sha, validate_manifests

LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary']


def recompute_metrics(predictions):
    """Count label pairs independently of evaluate.score_predictions."""
    pairs = Counter((row['true_label'], row['prediction']) for row in predictions)
    actual = Counter(row['true_label'] for row in predictions)
    predicted = Counter(row['prediction'] for row in predictions)
    classes = {}
    for label in LABELS:
        tp = pairs[label, label]
        precision = tp / predicted[label] if predicted[label] else 0.0
        recall = tp / actual[label] if actual[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        classes[label] = dict(precision=precision, recall=recall, f1=f1, support=actual[label])
    n = len(predictions)
    return dict(n=n, accuracy=sum(pairs[label, label] for label in LABELS) / n,
                macro_f1=sum(item['f1'] for item in classes.values()) / len(LABELS),
                per_class=classes, invalid_count=predicted['INVALID'],
                invalid_rate=predicted['INVALID'] / n,
                confusion_matrix=dict(rows=LABELS, columns=LABELS + ['INVALID'],
                    counts=[[pairs[truth, guess] for guess in LABELS + ['INVALID']] for truth in LABELS]))


def verify_predictions(rows, predictions, selected=None, metrics=None):
    expected = sorted(rows, key=lambda row: row['path'])
    if (not expected or len({r['path'] for r in expected}) != len(expected)
            or any(not r['path'] or r['split'] != 'validation' or r['label'] not in LABELS for r in expected)):
        raise ValueError('Expected unique, labeled validation images')
    if [r['path'] for r in predictions] != [r['path'] for r in expected]:
        raise ValueError('Predictions must cover each validation image exactly once in saved order')
    for row, truth in zip(predictions, expected, strict=True):
        match = re.fullmatch(r'(glioma|meningioma|notumor|pituitary)\.?', row['raw_response'].strip().lower())
        parsed = match.group(1) if match else 'INVALID'
        if row['prediction'] != parsed or row['true_label'] != truth['label']:
            raise ValueError(f'Label or raw-answer parse mismatch: {truth["path"]}')
    return recompute_metrics(predictions)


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
    parser.add_argument('--prepared', type=Path, default=REPO / 'data/prepared-v3-conservative-patients')
    args = parser.parse_args()
    report = verify_run(args.run_dir, args.prepared)
    (args.run_dir / 'independent-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Verified zero-shot predictions and scores for {report['unique_validation_images']} validation images")


if __name__ == '__main__':
    main()
