"""Step-aligned supervision from verified stateful improve trajectories.

One solver action can produce several next-assistant targets. All targets retain
one task/group and one solver decision; they are NOT independent bandit updates.
"""
import copy
import json
from pathlib import Path
from common import digest, file_sha256, public_task, read_json
from benchmarks.bfcl_multiturn import is_multiturn, replay_trace, verify_trace, assess

VERSION='bfcl-multiturn-trajectory-v1'
SYSTEM=('Create an executable curriculum prefix of this failed multi-turn improve task. '
    'Return ONLY JSON {"category": the given category, "end_turn": integer}. '
    'end_turn is the number of leading user turns to retain, at least 1 and strictly less than '
    'the original turn count. Prefer a prefix that isolates the observed failure. '
    'Do not alter messages, tool parameters, initial state, or reference labels.')


def compile_task(parent,proposal,nonce):
    if parent.get('split_role')!='improve' or not is_multiturn(parent):raise ValueError('Improve multi-turn parent required')
    if not isinstance(proposal,dict) or set(proposal)!={'category','end_turn'} or proposal['category']!=parent['category']:
        raise ValueError('Invalid multi-turn prefix proposal')
    n=proposal['end_turn']
    if type(n) is not int or not 1<=n<len(parent['turns']):raise ValueError('Prefix must be nonempty and shorter than parent')
    if not any(parent['expected_calls'][:n]):raise ValueError('Prefix must contain an executable goal')
    row=copy.deepcopy(parent)
    row.update(task_id='bfcl-multi-prefix-'+digest([parent['task_id'],proposal,nonce])[:24],
        turns=row['turns'][:n],expected_calls=row['expected_calls'][:n])
    # Retain future release entries: their tools remain withheld throughout the prefix.
    row['semantic_identity']=digest([parent['content_identity'],n])
    row['content_identity']=row['semantic_identity']
    return row


def _assert_improve(row):
    if not is_multiturn(row) or row.get('split_role')!='improve':raise ValueError('Only improve multi-turn trajectories can be trained')


def _samples(row,trace,proof,origin,labels=(),pair_kind=None):
    _assert_improve(row)
    samples=[]
    for i,step in enumerate(trace['steps']):
        s={'task':public_task(row),'category':row['category'],'split_group':row['split_group'],
           'split_role':'improve','origin':origin,'messages':step['messages'],'target':step['response'],
           'tools':None,'semantic_identity':digest([row.get('semantic_identity',row['content_identity']),step['messages'],step['response']]),
           'trajectory_identity':digest([row['task_id'],trace['decoded']]),'trajectory_step':i,
           'failure_labels':list(labels),'observed_failure_labels':list(labels),'parent_failure_labels':list(labels),
           'difficulty':'failure_exposing' if labels else 'stability_replay', 'pair_kind':pair_kind,
           'verification':{**copy.deepcopy(proof),'alignment_version':VERSION,'step_index':i}}
        if proof.get('solver'):
            solver=proof['solver']
            s['correction']={k:solver.get(k) for k in ('source','attempt_index','backend','model','decision_id','harness_sha256')}
            s['assistance']={'arm':'student_probe' if solver['source']=='student_retry' else solver['source'],
                'backend':solver['backend'],'model':solver['model'],'episode_dir':proof.get('episode'),
                'harness_sha256':solver['harness_sha256'],'production_accepted':False}
        s['sample_id']=digest([VERSION,s]);samples.append(s)
    return samples


def replay_samples(row):
    _assert_improve(row)
    trace=replay_trace(row)
    return _samples(row,trace,{'row':copy.deepcopy(row),'task_sha256':digest(row),'kind':'gold_supervised_multiturn_replay',
        'executed_success_claim':False,'resolved':True},'bfcl_replay')


def _receipt(row,episode,solver):
    from benchmarks.runtime import harness_extra
    from benchmarks.bfcl_solver import VERSION as SOLVER_VERSION
    episode=Path(episode);trace=read_json(episode/'multi-turn-generation.json');outcome=read_json(episode/'outcome.json')
    if (outcome.get('resolved') is not True or outcome.get('error') or outcome.get('task_id')!=row['task_id']
        or not verify_trace(row,trace)['valid']):raise ValueError('Multi-turn trajectory was not independently successful')
    from harness.manager import for_domain
    expected_verification=for_domain(read_json(Path(solver['harness'])/'artifact.json'),'bfcl')['verification']
    if trace.get('verification')!=expected_verification:raise ValueError('Harness verification differs from bound artifact')
    source=solver.get('source');index=solver.get('attempt_index');backend='teacher' if source=='teacher' else 'student'
    if (solver.get('version')!=SOLVER_VERSION or source not in ('student_initial','student_retry','temporary_harness','teacher')
        or type(index) is not int or not 0<=index<=2 or (index==0)!=(source=='student_initial')
        or (index>0)!=bool(solver.get('decision_id')) or solver.get('backend')!=backend
        or solver.get('task_sha256')!=digest(row) or solver.get('production_accepted') is not False
        or trace.get('execution_backend')!=backend or solver.get('model')!=outcome.get('execution_model')
        or backend=='teacher' and solver.get('adapter_path') is not None
        or file_sha256(Path(solver['harness'])/'artifact.json')!=solver.get('harness_sha256')
        or trace.get('harness_extra')!=harness_extra(row,{'harness':solver['harness']})):
        raise ValueError('Multi-turn solver provenance mismatch')
    return trace,outcome


def failure_file(row, episode):
    """Select the actual durable trajectory, never substitute an empty trace."""
    episode = Path(episode)
    name = 'multi-turn-generation.json' if is_multiturn(row) else 'static-generation.json'
    if (episode/name).is_file():
        return episode/name
    if is_multiturn(row):
        _failure(row, episode)  # Partial traces require a bound terminal failure.
        return episode/'partial-trajectory.json'
    raise ValueError('Missing bound static generation: ' + str(episode))


def _failure(row,episode):
    episode=Path(episode);outcome=read_json(episode/'outcome.json')
    complete = (episode/'multi-turn-generation.json').is_file()
    trace=read_json(episode/('multi-turn-generation.json' if complete else 'partial-trajectory.json'))
    if (row.get('split_role') != 'improve' or not is_multiturn(row)
        or outcome.get('resolved') is not False or outcome.get('error')
        or outcome.get('task_id')!=row['task_id'] or outcome.get('domain')!='bfcl'
        or trace.get('task_sha256')!=digest(row)):
        raise ValueError('Missing bound failed improve trajectory')
    if not complete:
        termination=outcome.get('termination',{});details=termination.get('details',{})
        if trace.get('complete') is not False or termination.get('scoring_policy')!='task_failure':
            raise ValueError('Partial trajectory lacks a recorded model termination')
        recovery=trace.get('pending_loop_recovery')
        if recovery is not None:
            from benchmarks import tool_loop_recovery as loop
            drafts=recovery.get('drafts',[])
            if (termination.get('type') not in ('tool_loop_exhausted','unconfirmed_tool_repeat','malformed_tool_recovery')
                or recovery.get('version')!=loop.VERSION or not drafts or len(drafts)>loop.MAX_REPAIRS
                or not recovery.get('messages') or not recovery.get('final_request_sha256')
                or any(d.get('environment_action_executed') is not False for d in drafts)):
                raise ValueError('Unbound partial tool-loop termination')
        else:
            if (details.get('reason') not in ('repetition_repair_exhausted','generation_length','server_context_rejection')
                or not trace.get('failed_request') or not isinstance(trace.get('decoded'),list)):
                raise ValueError('Partial trajectory lacks a recorded model termination')
            if details['reason']=='repetition_repair_exhausted':
                attempts=details.get('recovery_attempts',[])
                if not attempts or any(a.get('cancel_confirmation',{}).get('consecutive_idle_observations',0)<3
                    or a.get('environment_action_executed') is not False for a in attempts):
                    raise ValueError('Unconfirmed partial generation cancellation')
            if trace.get('termination_details') != details:
                raise ValueError('Partial trajectory termination differs from outcome')
    elif assess(row,trace['decoded'])['valid']:
        if outcome.get('detail',{}).get('multi_turn',{}).get('error_type') not in ('multi_turn:step_limit','multi_turn:malformed_response'):
            raise ValueError('Claimed failure independently passes')
    return outcome,trace


def _guidance(trace):
    messages=trace.get('failed_request') or trace.get('pending_loop_recovery',{}).get('messages')
    if messages is None:
        steps=trace.get('steps') or []
        messages=steps[0]['messages'] if steps else []
    system=[m for m in messages if m.get('role')=='system']
    if not system:
        raise ValueError('Missing bound trajectory system guidance')
    return system


def correction_samples(row,failed_episode,failed_outcome,episode,outcome,solver):
    _assert_improve(row)
    failed,old=_failure(row,failed_episode);trace,current=_receipt(row,episode,solver)
    if failed!=failed_outcome or current!=outcome:raise ValueError('Outcome differs from durable receipt')
    if solver['source']=='student_initial':raise ValueError('Correction must be a retry')
    changed=(old['harness_extra']!=trace['harness_extra'] if 'harness_extra' in old
             else _guidance(old)!=_guidance(trace))
    if changed and solver['source']!='temporary_harness':raise ValueError('Unexpected correction guidance change')
    proof={'row':copy.deepcopy(row),'task_sha256':digest(row),'resolved':True,'kind':'executed_correction',
        'episode':str(Path(episode).absolute()),'failed_episode':str(Path(failed_episode).absolute()),'solver':copy.deepcopy(solver)}
    for key,path in [('episode',episode),('failed_episode',failed_episode)]:
        proof[key+'_files']={n:file_sha256(Path(path)/n) for n in (failure_file(row,path).name,'outcome.json')}
    return _samples(row,trace,proof,'bfcl_correction',failed['failure_labels'],'guided_positive' if changed else 'different_history')


def generated_samples(parent,tools,proposal,nonce,failure,episode,author_path,*,solver_path=None,first_failure=None):
    _assert_improve(parent);row=compile_task(parent,proposal,nonce)
    failed,_=_failure(parent,Path(failure).parent)
    solver=read_json(solver_path);trace,_=_receipt(row,episode,solver)
    author=read_json(author_path)
    from librsi.operators.dynmeanbo_data import author_backend
    role=author_backend(author,failed)
    if author.get('proposal')!=proposal or json.loads(author['response']['content'])!=proposal:
        raise ValueError('Prefix proposal differs from Teacher receipt')
    proof={'row':row,'parent':copy.deepcopy(parent),'proposal':proposal,'nonce':nonce,'tools':tools,
        'task_sha256':digest(row),'resolved':True,'kind':'executed_prefix','episode':str(Path(episode).absolute()),
        'failure':str(Path(failure).absolute()),'author_path':str(Path(author_path).absolute()),
        'solver_path':str(Path(solver_path).absolute()),'solver':solver}
    proof['files']={str(Path(p).absolute()):file_sha256(p) for p in
        [Path(episode)/'multi-turn-generation.json',Path(episode)/'outcome.json',Path(failure),
         failure_file(parent,Path(failure).parent),Path(author_path),Path(solver_path)]}
    # Parent failure labels motivate the curriculum, not proof that a new task itself failed.
    return _samples(row,trace,proof,'bfcl_student_generated' if role=='student' else 'bfcl_teacher_generated')


def validate_sample(sample,allowed=None):
    proof=sample['verification'];row=proof['row'];_assert_improve(row)
    parent=proof.get('parent',row)
    if allowed is not None and allowed.get(('bfcl',str(parent['task_id'])))!=parent:
        raise ValueError('Multi-turn parent is outside immutable improve partition')
    if proof.get('alignment_version')!=VERSION or proof.get('task_sha256')!=digest(row):raise ValueError('Multi-turn proof changed')
    kind=proof['kind']
    if kind=='gold_supervised_multiturn_replay':rebuilt=replay_samples(row)
    elif kind=='executed_correction':
        for key in ('episode','failed_episode'):
            for name,sha in proof[key+'_files'].items():
                if file_sha256(Path(proof[key])/name)!=sha:raise ValueError('Multi-turn evidence bytes changed')
        rebuilt=correction_samples(row,proof['failed_episode'],read_json(Path(proof['failed_episode'])/'outcome.json'),
            proof['episode'],read_json(Path(proof['episode'])/'outcome.json'),proof['solver'])
    elif kind=='executed_prefix':
        for path,sha in proof['files'].items():
            if file_sha256(path)!=sha:raise ValueError('Prefix evidence bytes changed')
        rebuilt=generated_samples(parent,proof['tools'],proof['proposal'],proof['nonce'],proof['failure'],proof['episode'],
            proof['author_path'],solver_path=proof['solver_path'])
    else:raise ValueError('Unknown multi-turn proof kind')
    index=proof['step_index']
    if type(index) is not int or not 0<=index<len(rebuilt) or sample!=rebuilt[index]:raise ValueError('Multi-turn sample differs from re-executed proof')
    return True
