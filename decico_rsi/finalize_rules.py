"""Export final rule settlement for a completed older frozen run.

Read-only with respect to the source run; output is a separate review artifact.
"""

# Establish output containment before importing third-party runtimes.
if __name__ == '__main__':
    import sys as _sys
    _sys.dont_write_bytecode = True
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from project_paths import initialize as _initialize_output_boundary
    _initialize_output_boundary()
    from project_paths import validate_cli_outputs as _validate_cli_outputs
    _validate_cli_outputs('--output')

import argparse
from pathlib import Path
from common import read_json, write_json, file_sha256
from controller.final_settlement import settle_final_policy
from policy import PolicyState


def finalize(run, output):
    from project_paths import output_path
    run, output = Path(run).resolve(), output_path(output, label='rule finalization')
    if output == run or run in output.parents:
        raise ValueError('settlement output must be outside the source run')
    paths = [run / name for name in ('status.json', 'frozen.json', 'controller-state.json')]
    hashes = {p.name: file_sha256(p) for p in paths}
    status, frozen, saved = map(read_json, paths)
    history = saved['history']
    n = frozen['config']['iterations']
    if status.get('status') not in ('iterations_complete', 'pilot_iterations_complete'):
        raise ValueError('run is not complete')
    if len(history) != n or status.get('iterations') != n or frozen['history'] != history:
        raise ValueError('completed histories do not match')
    if saved['state'] != frozen['final_state'] or status['final_state'] != saved['state']:
        raise ValueError('final system states do not match')
    current = PolicyState(saved['policy_state'])
    receipt = saved.get('final_rule_settlement')
    if receipt is None:
        current, receipt = settle_final_policy(current, saved.get('snapshot_state'),
            saved.get('prev_term_gain'), history, int(frozen['config'].get('term_iterations', 8)))
    elif receipt['settled_policy_digest'] != current.digest:
        raise ValueError('settled policy does not match receipt')
    result = {'source_run': str(run), 'source_sha256': hashes,
              'settlement': receipt, 'settled_policy_state': current.doc,
              'note': 'Separate final rule export; source system states and scores unchanged.'}
    if any(file_sha256(p) != hashes[p.name] for p in paths):
        raise ValueError('source changed during settlement')
    if output.exists():
        if read_json(output) != result:
            raise ValueError('existing export differs; refusing overwrite')
    else:
        write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    finalize(args.run, args.output)
