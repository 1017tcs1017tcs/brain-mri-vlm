#!/usr/bin/env python3
"""Summarize all changed validation labels after the paired experiment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();root=args.run_dir
    names=['baseline-quality/predictions.jsonl','image1024-quality/predictions.jsonl']
    arrays=[[json.loads(line) for line in (root/name).read_text().splitlines()] for name in names]
    labels = {'glioma', 'meningioma', 'notumor', 'pituitary'}
    for name, predictions in zip(names, arrays, strict=True):
        worker = json.loads((root/Path(name).parent/'run.json').read_text())
        paths = {r['path'] for r in predictions}
        if (worker['test_set_inference'] or not predictions or not all(paths) or len(paths) != len(predictions)
                or any(r.get('split', 'validation') != 'validation' or r['true_label'] not in labels
                       or r['prediction'] not in labels | {'INVALID'} for r in predictions)):
            raise ValueError('Expected unique labeled validation predictions')
    changes=[];transitions=Counter()
    for a,b in zip(*arrays, strict=True):
        if a['path']!=b['path'] or a['true_label']!=b['true_label']:raise ValueError('Unpaired images')
        if a['prediction']!=b['prediction']:
            change=dict(path=a['path'],true_label=a['true_label'],baseline=a['prediction'],variant=b['prediction'],
                        baseline_correct=a['prediction']==a['true_label'],variant_correct=b['prediction']==b['true_label'])
            changes.append(change);transitions[f"{a['prediction']} -> {b['prediction']}"]+=1
    result=dict(status='paired',images=len(arrays[0]),changed_labels=len(changes),
                supports=dict(Counter(r['true_label'] for r in arrays[0])),
                correct_to_wrong=sum(c['baseline_correct'] and not c['variant_correct'] for c in changes),
                wrong_to_correct=sum(not c['baseline_correct'] and c['variant_correct'] for c in changes),
                wrong_to_different_wrong=sum(not c['baseline_correct'] and not c['variant_correct'] for c in changes),
                class_transitions=dict(transitions),changes=changes,
                input_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names})
    (root/'prediction-changes.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('changes','input_sha256')},indent=2))


if __name__=='__main__':main()
