"""Reviewable, fixed-seed target auxiliary weight experiment contracts."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json

from .action_protocol import TARGET_AUX_WEIGHT_VALUES

BASE_MODEL = 'pi05_history_target_aux'
SOURCE_REPO = 'model/01_vla/pi05_history_target_aux_lambda_ablation'
MANIFEST = SOURCE_REPO+'/ablation/experiment.json'
OUTPUT = 'runs/panouav_e/target_aux_weight_ablation_20261110'
REUSED_ARMS = [
    dict(model='pi05_only_history', loss_weight=0.0,
         output='runs/panouav_e/pi05_only_history_mae10_erp_full_1epoch'),
    dict(model=BASE_MODEL, loss_weight=0.1,
         output='runs/panouav_e/pi05_history_target_aux_mae10_erp_full_1epoch'),
]


def comparison_arms(root):
    rows = [dict(arm, reused=True, output=str(Path(root)/arm['output'])) for arm in REUSED_ARMS]
    rows += [dict(model=name, loss_weight=weight, reused=False,
                  output=str(arm_directory(root, name)/'train'))
             for name, weight in TARGET_AUX_WEIGHT_VALUES.items()]
    return sorted(rows, key=lambda row: row['loss_weight'])


def arm_directory(root, name):
    if name not in TARGET_AUX_WEIGHT_VALUES:
        raise ValueError('Unknown target auxiliary weight arm')
    return Path(root)/OUTPUT/(name.removeprefix(BASE_MODEL+'_')+'_seed42')


def expected_config(root, name):
    """Derive all arms from one baseline; only weight and bookkeeping vary."""
    import yaml
    if name not in TARGET_AUX_WEIGHT_VALUES:
        raise ValueError('Unknown target auxiliary weight arm')
    cfg = deepcopy(yaml.safe_load((Path(root)/f'configs/panouav_e/{BASE_MODEL}.yaml').read_text()))
    cfg['model'].update(name=name, repo=SOURCE_REPO,
                        status='target_aux_weight_pending_verification', ablation_of=BASE_MODEL)
    cfg['target_trajectory']['loss_weight'] = TARGET_AUX_WEIGHT_VALUES[name]
    cfg['training'].pop('formal_launch_authorized', None)
    cfg['training'].update(full_finetune_verified=False,
        full_ft_blocker='Pending user review and per-arm preflight',
        full_ft_verification=str(arm_directory('.', name)/'audit/full_ft_verification.json'))
    cfg['evaluation']['finetuned_selection'] = str(arm_directory('.', name)/'train/best.json')
    return cfg


def validate_suite(root):
    import yaml
    root = Path(root)
    manifest = json.loads((root/MANIFEST).read_text())
    expected = [dict(model=name, loss_weight=weight) for name, weight in TARGET_AUX_WEIGHT_VALUES.items()]
    if (manifest.get('arms') != expected or manifest.get('seed') != 42
            or manifest.get('base_model') != BASE_MODEL or manifest.get('output') != OUTPUT
            or manifest.get('source_repo') != SOURCE_REPO
            or manifest.get('reuse_existing_runs') is not True
            or manifest.get('reused_arms') != REUSED_ARMS):
        raise ValueError('Weight sweep, seed, output or baseline reuse contract changed')
    for name in TARGET_AUX_WEIGHT_VALUES:
        actual = yaml.safe_load((root/f'configs/panouav_e/{name}.yaml').read_text())
        if actual != expected_config(root, name):
            raise ValueError(f'{name}: configuration differs beyond the permitted weight/bookkeeping fields')
    return manifest


def require_authorized(root, name):
    # Legacy experiments retain their existing behavior.
    if name not in TARGET_AUX_WEIGHT_VALUES:
        return
    manifest = validate_suite(root)
    if manifest.get('approved_to_run') is not True:
        raise PermissionError('Target auxiliary weight ablation is awaiting user review; no execution authorized')


def source_files(root):
    root = Path(root)
    files = list((root/'panouav_e').rglob('*.py'))
    for repository in (SOURCE_REPO, f'model/01_vla/{BASE_MODEL}'):
        for directory in ('src', 'packages/openpi-client/src'):
            files += list((root/repository/directory).rglob('*.py'))
    files += [root/SOURCE_REPO/'SOURCE.json', root/SOURCE_REPO/'ablation/EXPERIMENT.md',
              root/SOURCE_REPO/'ablation/run_queue.py']
    files += list((root/'tests/panouav_e').glob('test*target*weight*.py'))
    files += [root/p for p in (
        MANIFEST, f'configs/panouav_e/{BASE_MODEL}.yaml',
        f'configs/panouav_e/{BASE_MODEL}_initialization.json',
        'tools/train_openpi_panouav.py', 'tools/train_panouav.py',
        'tools/verify_target_aux_initialization.py', 'tools/verify_target_aux_checkpoint.py',
        'tools/launch_target_aux_weight_ablation.py', 'tools/report_target_aux_weight_ablation.py',
        'tools/benchmark_history_length.py', 'tools/evaluate_offline.py',
        'tests/panouav_e/test_target_trajectory.py',
        'runs/panouav_e/history_target_aux_20261106/aux_initialization.json',
        'runs/panouav_e/history_target_aux_20261106/initialization_equivalence.json',
        'data/panouav_e/train.jsonl', 'data/panouav_e/val.jsonl',
        'data/panouav_e/normalization.json', 'data/panouav_e/target_trajectory_v1/index.json',
        'data/panouav_e/target_trajectory_v1/normalization.json')]
    files += [root/f'configs/panouav_e/{name}.yaml' for name in TARGET_AUX_WEIGHT_VALUES]
    for arm in REUSED_ARMS:
        files += [root/arm['output']/filename for filename in
                  ('best.json', 'summary.json', 'planned_launch.json', 'source_sha256.json')]
    return sorted(set(files))


def source_hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files(root)}


def matched_plans(root):
    from .training_protocol import training_plan
    validate_suite(root)
    base = training_plan(BASE_MODEL, stage='full', devices=8)
    # Compare against the protocol actually used by both completed experiments.
    excluded = {'model', 'output', 'command', 'status', 'full_ft_verified'}
    for arm in REUSED_ARMS:
        directory = Path(root)/arm['output']
        summary = json.loads((directory/'summary.json').read_text())
        best = json.loads((directory/'best.json').read_text())
        historical = json.loads((directory/'planned_launch.json').read_text())
        if (not summary['completed'] or summary['steps'] != 21091
                or summary['seen_real_samples'] != 1349761
                or best['model'] != arm['model'] or best.get('split') != 'val'
                or best.get('mini_run') is not False or best.get('samples') != 2048):
            raise ValueError('Invalid completed baseline: '+arm['model'])
        if arm['loss_weight'] == 0:
            if summary.get('target_trajectory_auxiliary', False):
                raise ValueError('The reused zero-weight baseline must have no target auxiliary head')
        elif best['target_trajectory_supervision']['loss_weight'] != arm['loss_weight']:
            raise ValueError('Reused auxiliary weight changed')
        for key in historical.keys()-excluded:
            if base.get(key) != historical[key]:
                raise ValueError(f'Current training protocol differs from {arm["model"]}: {key}')
    plans = {}
    for name, weight in TARGET_AUX_WEIGHT_VALUES.items():
        plan = training_plan(name, stage='full', devices=8,
                             output=arm_directory(root, name)/'train')
        comparable = deepcopy(plan)
        comparable['target_trajectory_supervision']['loss_weight'] = 0.1
        if {k: v for k, v in comparable.items() if k not in excluded} != {
                k: v for k, v in base.items() if k not in excluded}:
            raise ValueError(f'{name}: training protocol differs from baseline')
        plans[name] = plan
    return plans
