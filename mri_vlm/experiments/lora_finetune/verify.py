#!/usr/bin/env python3
"""Score validation runs and report checkpoint selection and merge status."""
import argparse
import json
from pathlib import Path

from mri_vlm.common import PREPARED
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.prediction_check import verify_predictions
from mri_vlm.training.lora import choose_checkpoint


def verify_run(root, prepared, checkpoint_root=None):
    rows, _, _ = validate_manifests(prepared)
    config = json.loads((root / 'run.json').read_text())
    if config['status'] != 'passed' or config['test_set_inference']:
        raise ValueError('Training/merge job did not pass')
    validation = [r for r in rows if r['split'] == 'validation']
    epochs = json.loads((root / 'epochs.json').read_text())
    numbers = {e['epoch'] for e in epochs}
    if not epochs or len(numbers) != len(epochs) or min(numbers) < 1:
        raise ValueError('Expected distinct training epochs')

    def score(name):
        folder = root / 'validation' / name
        predictions = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines()]
        metrics = verify_predictions(validation, predictions)
        loss = json.loads((folder / 'loss.json').read_text())
        return dict(metrics=metrics, loss=loss['token_weighted_loss'])

    verified = {}
    candidates = []
    for epoch in sorted(numbers):
        name = f'epoch-{epoch:03}'
        verified[name] = score(name)
        candidates.append(dict(epoch=epoch, metrics=verified[name]['metrics'], validation_loss=verified[name]['loss']))
    best = choose_checkpoint(candidates, len(validation))
    verified['merged-fp16'] = score('merged-fp16')
    merged = json.loads((root / 'merge-verification.json').read_text())
    return dict(status=merged['status'], training_images=sum(r['split'] == 'train' for r in rows),
                epochs=len(epochs), optimizer_updates=config['optimizer_updates'],
                validation_images=len(validation), validation_runs=verified, selected_epoch=best['epoch'],
                merge_verified=merged['status'] == 'passed', test_set_inference=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--checkpoints', type=Path)
    args = parser.parse_args()
    report = verify_run(args.run_dir, args.prepared, args.checkpoints)
    (args.run_dir / 'independent-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Scored {report['epochs']} epochs. Merge status {report['status']}")


if __name__ == '__main__':
    main()
