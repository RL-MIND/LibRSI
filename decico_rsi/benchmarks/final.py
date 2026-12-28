"""Final paired reporting after a frozen or recursive campaign completes."""
from pathlib import Path
from contextlib import ExitStack
import fcntl
from common import read_json,write_json,file_sha256,paired_episode_seed,digest
from controller.recursive_campaign import verify_root,completed_checkpoint,campaign_lock,initial_state
from learning.scope import load_partition


def evaluate_final(root,evaluate=None,signature=None):
    from project_paths import output_path
    root=output_path(root, label='final evaluation campaign')
    with campaign_lock(root), ExitStack() as stack:
        recursive = (root/'recursive-plan.json').exists()
        if recursive:
            _,config=verify_root(root)
            result=read_json(root/'recursive-result.json')
            if result['status']!='completed':raise ValueError('Recursive campaign is not completed')
            directory=Path(result['final_generation'])
            active=read_json(root/'active-generation.json')
            if active['directory']!=str(directory):raise ValueError('Final generation is not active')
        else:
            from controller.frozen_campaign import verify
            config = verify(root)
            directory = root
        from modeling.student import assert_runtime
        assert_runtime(config)
        lock = stack.enter_context((directory/'run/run.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint=completed_checkpoint(directory)
        frozen=directory/'run/frozen.json'
        frozen_doc = read_json(frozen)
        baseline_state = initial_state(root) if recursive and config.get('final_compare_baseline') else None
        initial_binding = ({'state_sha256': digest(baseline_state),
                            'receipt_sha256': file_sha256(root/'initial-state-receipt.json')}
                           if baseline_state is not None else None)
        if not recursive:
            from controller.state_assets import fingerprint
            if frozen_doc.get('baseline_assets') != fingerprint(frozen_doc['baseline']):
                raise ValueError('Frozen baseline assets changed')
        identity=file_sha256(frozen)
        target=root/'final-evaluation.json'
        if target.exists():
            saved=read_json(target)
            if saved['frozen_sha256']!=identity:raise ValueError('Final system changed')
            if initial_binding is not None and saved.get('initial_state_binding') != initial_binding:
                raise ValueError('Final report initial baseline identity changed or is missing')
            return saved
        from controller.assistance_protocol import use_session_engine
        if use_session_engine(config):
            from controller.service_lease import service_lease
            from controller.call_meter import CallMeter, activate
            from controller.experiment_costs import execution_cost, safe_report
            final_root = root / 'final-evaluation'
            stack.enter_context(service_lease(config, final_root))
            meter = CallMeter(final_root / 'calls.json', None)
            stack.enter_context(activate(meter))
            stack.enter_context(meter.phase('execution'))
            stack.callback(lambda: safe_report(final_root / 'cost-summary.json', lambda: execution_cost(final_root)))
        if signature is None:
            from rsi_loop import code_signature
            signature=code_signature
        if read_json(frozen)['code_sha256']!=signature():raise ValueError('External runtime signature changed')
        if evaluate is None:
            from evaluation.runner import evaluate
        from benchmarks.robust_gate import repeat_count
        final_repeats = repeat_count(config, 'final_evaluation_repeats')
        parts = load_partition(config)
        roles = ['sealed_test'] + (['audit'] if config.get('final_evaluate_audit') else [])
        states = {'final': checkpoint['state']}
        if config.get('final_compare_baseline'):
            states['baseline'] = baseline_state if recursive else frozen_doc['baseline']
        (root/'final-evaluation-once.lock').open('x').close()
        from benchmarks.final_report import run_panels
        from controller.parallel_seeds import seed_pool
        return run_panels(root, parts, roles, states, config, final_repeats, identity,
                          evaluate, seed_pool, initial_binding)
