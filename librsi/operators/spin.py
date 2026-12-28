"""One SPIN self-play training iteration per outer Model call, Student only."""
import copy
from pathlib import Path
import math

from librsi.api import Operator, OperatorResult, Availability
from librsi.operators.gepa import split_improve
from librsi.operators.metarsi import SearchLedger
from librsi.operators.spin_data import demonstrations, balanced_limit, make_pair, validate_pair

ARCHIVE_SHA256 = 'cc99015509cccc18c02f4ef241342d7b1b7b82f435800d90f2ae11ae164b14fe'


def verify_opponent(state):
    from common import digest, read_json
    from modeling.initialization import adapter_identity
    result = {k:copy.deepcopy(v) for k,v in state.items() if k in ('model','adapter_path')}
    if state.get('adapter_path'):
        result['adapter_sha256'] = adapter_identity(state['adapter_path'])
    result['identity'] = digest(result)
    return result


class SPINModel(Operator):
    kind = 'model'
    domain = 'bfcl'

    def split_rows(self, context):
        return split_improve(context.improve_rows, context.config.get('seed', 0),
                             self.params['train_size'], self.params['val_size'], domain=self.domain)

    def demonstrations(self, rows, context, services):
        return demonstrations(rows)

    def demonstration_binding(self, context, services):
        return {}

    def __init__(self, train_size=128, val_size=64, max_pairs=256, max_validation_pairs=64,
                 beta=0.1, learning_rate=5e-7, epochs=3, effective_batch_size=8,
                 max_length=16384, temperature=1.0, replay_history=True,
                 lora_rank=16, lora_alpha=32, warmup_ratio=0.1):
        super().__init__()
        self.params = {k:v for k,v in locals().items() if k not in ('self','__class__')}
        for key in ('train_size','val_size','max_pairs','max_validation_pairs','epochs',
                    'effective_batch_size','max_length','lora_rank','lora_alpha'):
            if type(self.params[key]) is not int or self.params[key] < 1:
                raise ValueError(key+' must be a positive integer')
        for key in ('beta','learning_rate','temperature'):
            if (type(self.params[key]) not in (float,int) or not math.isfinite(self.params[key])
                    or self.params[key] <= 0):
                raise ValueError(key+' must be finite and positive')
        if type(replay_history) is not bool or not 0 <= warmup_ratio < 1:
            raise ValueError('Invalid replay/warmup settings')

    def available(self, context):
        if context.config.get('inference_mode') != 'student_only':
            return Availability(False, 'spin_requires_student_only')
        if any(r.get('domain') != self.domain or r.get('split_role') != 'improve' for r in context.improve_rows):
            return Availability(False, 'spin_requires_' + self.domain + '_improve')
        train,val = self.split_rows(context)
        return Availability(bool(train and val),'ready' if train and val else 'spin_needs_two_groups')

    def improve(self, context, services):
        from common import digest, read_json, write_json, file_sha256
        if context.config.get('inference_mode') != 'student_only':
            raise ValueError('SPIN is Student-only')
        p = self.params
        train_rows,val_rows = self.split_rows(context)
        if not train_rows or not val_rows:
            return OperatorResult(reason='spin_needs_two_groups')
        train = balanced_limit(self.demonstrations(train_rows, context, services),p['max_pairs'])
        validation = balanced_limit(self.demonstrations(val_rows, context, services),p['max_validation_pairs'])
        if not train or not validation:
            return OperatorResult(reason='spin_needs_demonstrations')
        binding = digest(dict(base=context.config['student'],harness=services.read_harness(context.state),
                              improve=context.improve_rows,seed=context.config.get('seed',0),params=p,
                              **self.demonstration_binding(context, services)))
        same = self._state.get('binding') == binding
        working = copy.deepcopy(self._state['working_state']) if same else copy.deepcopy(context.state)
        opponent = verify_opponent(working)
        if same and opponent != self._state.get('working_opponent'):
            raise ValueError('SPIN committed working adapter changed')
        index = self._state.get('round',0) if same else 0
        archives = copy.deepcopy(self._state.get('pair_archives',[])) if same and p['replay_history'] else []
        directory = Path(context.workdir)/'spin'
        contract=dict(binding=binding,opponent=opponent,round=index,archives=archives,archive_sha256=ARCHIVE_SHA256)
        from librsi.operators.spin_recovery import import_generations
        import_generations(context.config,directory,contract)
        ledger = SearchLedger(directory,contract)
        def generate(role, examples):
            pairs = []
            for i,example in enumerate(examples):
                request = dict(messages=example['messages'],opponent=opponent,
                               temperature=p['temperature'],seed=context.seed+i,example_id=example['example_id'])
                response = ledger.step(f'{role}/generate-{i:05d}',request,
                    lambda e=example,i=i: services.spin_generate(e['messages'],working,
                        directory/'generation'/role/f'{i:05d}',temperature=p['temperature'],seed=context.seed+i))
                pairs.append(make_pair(example,response,opponent,index))
            return pairs
        allowed = {e['example_id']:e for e in train}
        combined = []
        for archive in archives:
            if file_sha256(archive['path']) != archive['sha256']:
                raise ValueError('SPIN historical pair archive changed')
            pairs = read_json(archive['path'])
            for pair in pairs:
                validate_pair(pair,allowed)
            combined.extend(pairs)
        fresh = generate('train',train)
        val_pairs = generate('validation',validation)
        for pair in fresh:
            validate_pair(pair,allowed)
        combined.extend(fresh)
        fresh_path = directory/'fresh-training-pairs.json'
        write_json(fresh_path,fresh)
        request = dict(opponent=opponent,pairs=combined,validation=val_pairs,params=p,seed=context.seed)
        result = ledger.step('training',request,lambda:services.spin_train(
            working,combined,val_pairs,p,directory/'training',seed=context.seed))
        path = Path(result['adapter']['path'])
        from modeling.initialization import adapter_identity
        actual = adapter_identity(path)
        if any(result['adapter']['sha256'].get(k) != v for k,v in actual.items()):
            raise ValueError('SPIN trained adapter digest changed')
        if (result.get('health',{}).get('adapter_moved') is not True
                or result.get('optimizer_steps',0) < 1 or result.get('opponent') != opponent):
            raise ValueError('SPIN training did not prove a valid Student update')
        candidate = {**context.state,'model':context.config['student']['name']+'-spin-'+digest(actual)[:12],
                     'adapter_path':str(path),'recipe':{'method':'spin','round':index,'beta':p['beta'],
                        'learning_rate':p['learning_rate'],'epochs':p['epochs'],'initialization':'previous_spin_iterate'}}
        archives.append(dict(path=str(fresh_path),sha256=file_sha256(fresh_path)))
        self._state = dict(binding=binding,working_state=copy.deepcopy(candidate),working_opponent=verify_opponent(candidate),round=index+1,pair_archives=archives)
        metadata = dict(method='SPIN',archive_sha256=ARCHIVE_SHA256,spin_round=index,
            opponent=opponent,train_tasks=len(train_rows),validation_tasks=len(val_rows),
            fresh_pairs=len(fresh),history_pairs=len(combined)-len(fresh),validation_pairs=len(val_pairs),
            training=result,selection_learning=False,audit_learning=False,
            working_iterate_policy='advance_after_healthy_training_even_if_formal_selection_rejects')
        write_json(directory/'summary.json',metadata)
        return OperatorResult(candidate,metadata)
