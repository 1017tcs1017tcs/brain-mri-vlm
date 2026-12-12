"""Names for every experiment: folders, configs, Slurm logs and checkpoints.

Keep stage IDs stable for archived runs. Use the experiment slug for display names and paths.

Runs executed before the December 6, 2026 reorganization recorded older paths
(``configs/step6.json``, ``experiments/step5/…``) and tracking identifiers that current
configs no longer carry. ``current_path`` and ``upgrade_config`` translate those records to
today's names, so archived evidence stays byte-for-byte unchanged and can still be compared
with current configs.
"""
from pathlib import Path

SLUGS = {
    'step2': 'data-split',
    'step3': 'precision-check',
    'step4': 'zero-shot',
    'step5': 'lora-finetune',
    'step6': 'baseline-benchmark',
    'step7': 'stage-profile',
    'step8': 'image-size',
    'step9': 'label-scoring',
    'step10': 'quantization',
    'step11': 'resnet18',
    'step12': 'combined',
    'step13': 'final-evaluation',
}


def slug(stage):
    return SLUGS[stage]


def folder(stage):
    """Repository-relative experiment folder, e.g. ``experiments/08-image-size``."""
    return f'experiments/{int(stage.removeprefix("step")):02d}-{SLUGS[stage]}'


def config_path(stage):
    return f'{folder(stage)}/config.json'


def checkpoint_dir(stage, job):
    """Where a restored model checkpoint lives beneath the repository on the cluster."""
    return f'checkpoints/{SLUGS[stage]}/{job}'


# Old path prefix → current path prefix. Exact files are listed before folders.
LEGACY_PATHS = [
    ('configs/data.json', 'experiments/02-data-split/config.json'),
    ('configs/data_policy.json', 'experiments/02-data-split/policy.json'),
    *[(f'configs/step{n}.json', config_path(f'step{n}')) for n in range(3, 9)],
    ('cluster/prepare_data.sbatch', 'experiments/02-data-split/prepare.sbatch'),
    ('cluster/finalize_data.sbatch', 'experiments/02-data-split/finalize.sbatch'),
    ('cluster/preflight_step6.sbatch', f'{folder("step6")}/preflight.sbatch'),
    ('cluster/recover_step7.sbatch', f'{folder("step7")}/recover.sbatch'),
    *[(f'cluster/step{n}.sbatch', f'{folder(f"step{n}")}/run.sbatch') for n in range(3, 9)],
    ('experiments/data_finalization.md', 'experiments/02-data-split/README.md'),
    ('experiments/similarity_calibration.md', 'experiments/02-data-split/similarity-calibration.md'),
    ('experiments/HISTORY.md', 'docs/history.md'),
    ('requirements-cluster.txt', 'requirements/cluster.txt'),
    ('requirements-data.txt', 'requirements/data.txt'),
    ('requirements.in', 'requirements/cluster.in'),
    ('checkpoints/step5/', f'{checkpoint_dir("step5", "")}'),
    *[(f'experiments/step{n}/', f'{folder(f"step{n}")}/') for n in range(3, 9)],
]

# Experiment-tracking identifiers that older runs saved in their configs.
TRACKING_KEYS = {'wandb_entity', 'wandb_project', 'data_artifact', 'checkpoint_artifact',
                 'checkpoint_artifact_digest'}


def current_path(path):
    """Translate a path recorded by an older run into its current repository location."""
    text = str(path)
    for old, new in LEGACY_PATHS:
        if text == old or (old.endswith('/') and text.startswith(old)):
            return new + text[len(old):]
    return text


def legacy_path(path):
    """Inverse of ``current_path``: the name an older run used for a current file."""
    text = str(path)
    for old, new in LEGACY_PATHS:
        if text == new or (new.endswith('/') and text.startswith(new)):
            return old + text[len(new):]
    return text


def upgrade_config(value):
    """Rewrite path-valued strings and drop the tracking identifiers older runs recorded.

    Protocol values and prose are untouched.
    """
    if isinstance(value, dict):
        return {key: upgrade_config(item) for key, item in value.items() if key not in TRACKING_KEYS}
    if isinstance(value, list):
        return [upgrade_config(item) for item in value]
    if isinstance(value, str):
        return current_path(value) if '/' in value else value
    return value


def snapshot(root, path):
    """A run's frozen copy of a repository file, under its current or its pre-reorganization name."""
    current = Path(root) / 'source' / current_path(path)
    return current if current.exists() else Path(root) / 'source' / legacy_path(current_path(path))
