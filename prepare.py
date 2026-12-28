"""Prepare a fresh, sealed BFCL-only campaign without model calls or training."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'decico_rsi'))


def main(argv=None):
    from project_paths import initialize, output_path
    initialize()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default=str(ROOT/'plan/bfcl-only/full.json'))
    parser.add_argument('--datasets', default=str(ROOT/'plan/bfcl-only/datasets.json'))
    parser.add_argument('--partition', help='Existing unused, group-disjoint BFCL partition to copy')
    parser.add_argument('--initialization', choices=['baseline','latest_accepted'],
                        help='Override training.initialization before sealing the campaign')
    from modeling.student import PROFILES,configure as configure_student
    parser.add_argument('--student-model',choices=list(PROFILES))
    parser.add_argument('--models-root',help='Model directory root; default: /models')
    parser.add_argument('--student-model-path',help='Explicit absolute Student weight directory')
    parser.add_argument('--teacher-model-path',help='Explicit absolute Qwen3.8-27B Teacher directory')
    parser.add_argument('--student-gdn-backend', choices=['original', 'fla'])
    parser.add_argument('--teacher-gdn-backend', choices=['original', 'fla'])
    parser.add_argument('--student-backend-receipt-dir', help='Stable absolute Student worker receipt directory for a single campaign')
    parser.add_argument('--teacher-backend-receipt-dir', help='Stable absolute Teacher worker receipt directory for a single campaign')
    args = parser.parse_args(argv)
    from common import file_sha256, read_json, write_json
    from token_policy import without_token_limits
    from benchmarks.bfcl_profile import validate
    from controller.nested_search import validate_config
    from controller.iteration_audit import enabled
    from learning.scope import load_partition
    from librsi.config import load
    from librsi.registry import validate as validate_components
    resolved = load(args.config)
    validate_components(resolved)
    config = configure_student(without_token_limits(resolved),
        name=args.student_model,models_root=args.models_root,model_path=args.student_model_path)
    from modeling.teacher import configure as configure_teacher
    config = configure_teacher(config, models_root=args.models_root, model_path=args.teacher_model_path)
    from modeling.serving_backend import configure as configure_backend
    config = configure_backend(config, student=args.student_gdn_backend, teacher=args.teacher_gdn_backend)
    for role in ('student', 'teacher'):
        directory = getattr(args, role + '_backend_receipt_dir')
        if directory: config['serving_backend']['receipt_dirs'][role] = directory
    if args.initialization:
        config['training']['initialization'] = args.initialization
    if not config.get('bfcl_only'):
        raise ValueError('This release supports the BFCL-only profile')
    validate(config);validate_config(config);enabled(config)
    from controller.decision_router import tree_enabled, inner_reward_settings
    tree_enabled(config);inner_reward_settings(config)
    from librsi.operators.student_data_routing import fixed
    fixed(config)  # Validate the complete Student-only Data contract before serving.
    from modeling.elastic_gpu_pool import settings as elastic_settings
    elastic_settings(config)
    root = output_path(args.output, label='campaign output')
    if root.exists():
        raise ValueError('Preparation requires a new output directory')
    root.mkdir(parents=True)
    partition = root/'partition'
    if args.partition:
        source = Path(args.partition).resolve()
        if list(source.glob('meta-eval-use*.json')):
            raise ValueError('Cannot reuse a consumed meta partition')
        load_partition({**config,'data':str(source)})
        shutil.copytree(source,partition)
    else:
        from benchmarks.bfcl_partition import build
        build(partition,read_json(args.datasets),config,base_dir=ROOT)
    manifest = read_json(partition/'manifest.json')
    if manifest.get('version') != 'bfcl-category-group-v1':
        raise ValueError('BFCL-only requires the stratified group-disjoint partition contract')
    config['data'] = str(partition)
    parts = load_partition(config)
    config.update(improve_tasks=0,improve_bfcl_tasks=len(parts['improve']),
                  selection_tasks=len(parts['selection']),audit_tasks=len(parts['audit']))
    from benchmarks.robust_gate import validate_coverage,assess,selection_settings,repeat_count
    robust = config['robust_gate']
    validate_coverage(parts['selection'],robust['minimum_selection_groups'])
    for role,minimums in robust['minimum_final_groups'].items():
        validate_coverage(parts[role],minimums)
    if robust['maximum_comparisons'] < config['iterations']:
        raise ValueError('Comparison budget cannot be smaller than outer iterations')
    if config.get('gate_confirm_reruns',0) < 2 or config.get('gate_confirmation_scope') != 'full':
        raise ValueError('BFCL selection requires full paired confirmation')
    assess(parts['selection'],[0.]*len(parts['selection']),selection_settings(config),
           config['seed'],robust['minimum_selection_groups'])
    repeat_count(config,'final_evaluation_repeats')
    write_json(root/'data-readiness.json',{
        'counts':{r:len(rows) for r,rows in parts.items()},
        'domain_counts':{r:dict(Counter(x['domain'] for x in rows)) for r,rows in parts.items()},
        'group_counts':{r:len({x['split_group'] for x in rows}) for r,rows in parts.items()},
        'model_calls':0,'training_runs':0,'all_roles_disjoint':True,
        'partition_manifest_sha256':file_sha256(partition/'manifest.json'),
        'note':'Coverage validation only; not model performance evidence.'})
    runtime = root/'runtime'
    shutil.copytree(ROOT/'decico_rsi',runtime,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache'))
    shutil.copytree(ROOT/'librsi', runtime/'librsi',
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    hashes = {str(p.relative_to(runtime)):file_sha256(p)
              for p in sorted(runtime.rglob('*')) if p.is_file()}
    write_json(root/'source-manifest.json',{'sha256':hashes})
    write_json(root/'config.json',config)
    from controller.frozen_campaign import seal
    seal(root)
    print('Prepared:',root)
    print('No model calls or training performed. Configure services and run the prepared runtime.')


if __name__ == '__main__':
    main()
