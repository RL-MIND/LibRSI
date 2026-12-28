"""Shared, lazy DeciCo services exposed to trusted repository plugins."""
from pathlib import Path


class Services:
    def __init__(self, context):
        self.context = context

    def llambo_complete(self, payload, directory, *, seed):
        from .operators.llambo_services import complete
        return complete(self, payload, directory, seed=seed)

    def train_recipe(self, recipe, directory, *, history, context_identity):
        from librsi.operator_v1.runtime import invoke_training
        return invoke_training(self.context,recipe,directory,lambda:self._train_recipe_unmetered(recipe,directory,history=history,context_identity=context_identity))

    def _train_recipe_unmetered(self, recipe, directory, *, history, context_identity):
        from .operators.llambo_services import train_recipe
        return train_recipe(self, recipe, directory, history=history,
                            context_identity=context_identity)

    def toolgrad_generate(self, directory, **kwargs):
        from .operators.toolgrad_services import generate
        return generate(self, directory, **kwargs)

    def toolgrad_bfcl_generate(self, directory, **kwargs):
        from .operators.toolgrad_bfcl import generate
        return generate(self, directory, **kwargs)

    def toolgrad_train(self, state, data_path, directory, **kwargs):
        from .operators.toolgrad_services import train
        return train(self, state, data_path, directory, **kwargs)

    def rerest_execute(self, row, state, directory, **kwargs):
        from .operators.rerest_services import execute
        return execute(self, row, state, directory, **kwargs)

    def rerest_train(self, state, data_path, directory, **kwargs):
        from .operators.rerest_services import train
        return train(self, state, data_path, directory, **kwargs)

    def read_harness(self, state):
        from common import read_json
        return read_json(Path(state['harness']) / 'artifact.json')

    def save_harness(self, artifact, directory):
        from harness.manager import save_version
        return save_version(directory, artifact)

    def evaluate_improve(self, candidate, directory, *, rows=None):
        from librsi.operator_v1.runtime import metered_improve
        selected = list(self.context.improve_rows if rows is None else rows)
        return metered_improve(self, candidate, directory, selected,
            lambda: self._evaluate_improve_unmetered(candidate, directory, rows=selected))

    def _evaluate_improve_unmetered(self, candidate, directory, *, rows=None):
        """Evaluate only unchanged members of this run's Improve partition."""
        from common import digest, require_role
        from evaluation.runner import evaluate
        c = self.context
        selected = list(c.improve_rows if rows is None else rows)
        allowed = {digest(row) for row in c.improve_rows}
        seen = set()
        for row in selected:
            require_role(row, 'improve')
            identity = (row['domain'], str(row['task_id']))
            if digest(row) not in allowed or identity in seen:
                raise ValueError('Improve evaluation requires unique, unchanged partition rows')
            seen.add(identity)
        if not selected:
            raise ValueError('Improve evaluation requires a nonempty batch')
        from controller.call_meter import phase
        with phase('execution'):
            return evaluate(selected, candidate, c.config, directory)

    def reflect(self, prompt, directory, *, temperature=0.7, seed=None):
        """Teacher text completion through the shared router and call meter."""
        from common import write_json
        from controller.call_meter import phase
        from modeling import client
        messages = [{'role': 'user', 'content': prompt}] if isinstance(prompt, str) else prompt
        from .student_proposals import bind
        model, send, proposer_backend = bind(self.context)
        with phase('gepa-reflection'):
            message, usage, request_sha = send(
                messages, temperature=temperature, seed=seed)
        write_json(Path(directory) / 'reflection.json', {
            'messages': messages, 'response': message, 'usage': usage,
            'request_sha256': request_sha, 'model': model, 'proposer_backend': proposer_backend})
        text = message.get('content')
        if usage.get('finish_reason') != 'stop' or not isinstance(text, str) or not text.strip():
            raise client.StructuredGenerationError('Incomplete GEPA reflection', [message])
        return text

    def train(self, state, data_path, directory, *, role='model'):
        """Reuse DeciCo's verified training path; plugins may provide their own trainer."""
        from operators.model_rsi import run
        c = self.context
        return run(state, data_path, c.config, directory, c.iteration,
                   c._legacy['recipe_history'], diagnosis=c.diagnosis,
                   model_policy=c._legacy['model_policy'],
                   qualification=c._legacy['q'], training_role=role)

    def propose_harness_patch(self, prompt, directory, *, proposer='student', temperature=0.7, seed=None):
        """Metered Harness-RSI proposal, optionally by the current target model."""
        from common import write_json
        from controller.call_meter import phase
        from modeling import client
        if proposer not in ('student', 'teacher'):
            raise ValueError('Unknown Harness-RSI proposer')
        messages = [{'role': 'user', 'content': prompt}]
        state = self.context.state
        model = state['model'] if proposer == 'student' else client.DATA_MODEL
        request = {'messages': messages, 'model': model, 'proposer': proposer,
                   'temperature': temperature, 'seed': seed}
        write_json(Path(directory) / 'request.json', request)
        with phase('metarsi-proposal'):
            if proposer == 'student':
                client.ensure_served(model, state.get('adapter_path'))
                message, usage, request_sha = client.chat(messages, model=model,
                    temperature=temperature, seed=seed, response_format={'type': 'json_object'})
            else:
                client.assert_teacher_served(model)
                message, usage, request_sha = client.data_chat(messages, model=model,
                    temperature=temperature, seed=seed, response_format={'type': 'json_object'})
        write_json(Path(directory) / 'response.json', {
            **request, 'response': message, 'usage': usage, 'request_sha256': request_sha})
        text = message.get('content')
        if usage.get('finish_reason') != 'stop' or not isinstance(text, str) or not text.strip():
            raise client.StructuredGenerationError('Incomplete Harness-RSI proposal', [message])
        return text

    def ace_complete(self, prompt, directory, *, role, backend='teacher', seed=None):
        """ACE role call through the existing router, with separate cost attribution."""
        from common import write_json
        from controller.call_meter import phase
        from modeling import client
        if role not in ('usage', 'reflector', 'curator', 'refinement') or backend not in ('student', 'teacher'):
            raise ValueError('Invalid ACE role/backend')
        state = self.context.state
        model = state['model'] if backend == 'student' else client.DATA_MODEL
        messages = [{'role': 'user', 'content': prompt}]
        write_json(Path(directory) / 'request.json', dict(messages=messages, role=role,
                   backend=backend, model=model, seed=seed))
        with phase('ace-' + role):
            if backend == 'student':
                client.ensure_served(model, state.get('adapter_path'))
                send = client.chat
            else:
                client.assert_teacher_served(model)
                send = client.data_chat
            message, usage, request_sha = send(messages, model=model, temperature=0,
                seed=seed, response_format={'type': 'json_object'})
        write_json(Path(directory) / 'response.json', dict(response=message, usage=usage,
                   request_sha256=request_sha, role=role, backend=backend, model=model))
        text = message.get('content')
        if usage.get('finish_reason') != 'stop' or not isinstance(text, str) or not text.strip():
            raise client.StructuredGenerationError('Incomplete ACE ' + role, [message])
        return text

    def ace_token_count(self, text):
        import os
        from project_paths import RUNTIME_ROOT
        os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(Path(RUNTIME_ROOT) / 'cache' / 'tiktoken'))
        import tiktoken
        return len(tiktoken.get_encoding('cl100k_base').encode(text))

    def ace_embeddings(self, texts, model):
        from sentence_transformers import SentenceTransformer
        if not hasattr(self, '_ace_encoder'):
            self._ace_encoder = SentenceTransformer(model, device='cpu')
        return self._ace_encoder.encode(texts, normalize_embeddings=True).tolist()

    def _spin_admit(self, state):
        from librsi.deployment import assert_execution_allowed
        assert_execution_allowed()
        c = self.context
        if c.config.get('inference_mode') != 'student_only':
            raise ValueError('SPIN requires Student-only deployment')
        base = c.config['student']['name']
        if state['model'] != base and not (state.get('adapter_path') and state['model'].startswith(base+'-spin-')):
            raise ValueError('SPIN opponent must be the Student or its own adapter iterate')
        from controller.service_admission import validate_receipt
        from modeling import client
        path = c.config.get('student_service_ownership')
        if not path:
            raise ValueError('SPIN requires an explicit new project-owned Student service receipt')
        receipt = validate_receipt(path)
        if receipt['model'] != base or receipt['endpoint'].rstrip('/') != client.AGENT_API_BASE.rstrip('/'):
            raise ValueError('SPIN Student service differs from the owned sealed endpoint')

    def spin_generate(self, messages, opponent, directory, *, temperature=1.0, seed=None):
        self._spin_admit(opponent)
        from common import write_json
        from modeling import client
        from controller.call_meter import phase
        client.ensure_served(opponent['model'], opponent.get('adapter_path'))
        write_json(Path(directory)/'request.json', dict(messages=messages,model=opponent['model'],
                   backend='student',temperature=temperature,top_p=1.0,top_k=-1,seed=seed))
        with phase('spin-opponent-generation'):
            message,usage,sha = client.spin_raw_chat(messages,model=opponent['model'],temperature=temperature,seed=seed)
        write_json(Path(directory)/'response.json',dict(response=message,usage=usage,request_sha256=sha))
        if usage.get('finish_reason') not in ('stop','length','tool_calls','confirmed_repetition_prefix') :
            raise client.StructuredGenerationError('SPIN requires a completed raw Student response',[message])
        message = dict(message)
        if message.get('content') is None:message['content']=''
        return message

    def spin_train(self, opponent, pairs, validation, params, directory, *, seed):
        self._spin_admit(opponent)
        import os
        import sys
        import subprocess
        from common import digest, write_json, read_json
        from librsi.operators.spin import verify_opponent
        from librsi.operators.spin_data import demonstrations, validate_pair
        from project_paths import child_environment, PROJECT_ROOT, output_path, RESOURCE_ROOT
        from modeling.device import memory_requirement
        from infra import wait_for_gpu, InfraError
        from controller.call_meter import phase
        from modeling.storage import verify_adapter_storage
        import fcntl
        directory = output_path(directory)
        allowed = {e['example_id']:e for e in demonstrations(self.context.improve_rows)}
        for pair in [*pairs,*validation]:validate_pair(pair,allowed)
        if {p['split_group'] for p in pairs} & {p['split_group'] for p in validation}:
            raise ValueError('SPIN train/validation dependency groups overlap')
        training = self.context.config['training']
        base = self.context.config['student']['path']
        gpu = int(training['gpu'])
        from librsi.deployment import assert_gpu_allowed
        assert_gpu_allowed(gpu,'training')
        required = memory_requirement(base,training.get('gpu_min_free_mb',60000),
                                      training.get('gpu_training_reserve_mb',8192))
        locks = output_path(RESOURCE_ROOT/'parallel-gpu-leases');locks.mkdir(parents=True,exist_ok=True)
        with (locks/f'gpu-{gpu}.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise InfraError('SPIN training GPU already leased; no service was stopped') from exc
            wait_for_gpu(required,training.get('gpu_wait_minutes',30),gpu_index=gpu)
            write_json(directory/'storage-preflight.json',verify_adapter_storage(directory/'adapter'))
            request = dict(base=base,base_name=self.context.config['student']['name'],
                opponent=verify_opponent(opponent),pairs=pairs,validation=validation,params=params,seed=seed,
                required_free_mib=required,gpu_wait_minutes=training.get('gpu_wait_minutes',30))
            request_path=directory/'request.json';write_json(request_path,request)
            env=child_environment();env['CUDA_VISIBLE_DEVICES']=str(gpu)
            env['PYTHONPATH']=str(Path(__file__).resolve().parents[1]/'decico_rsi')+os.pathsep+str(Path(__file__).resolve().parents[1])
            env['DECICO_RSI_STUDENT_ONLY']='1';env['DECICO_RSI_BASE_MODEL']=base
            env['DECICO_RSI_MODEL_NAME']=request['base_name']
            python=os.environ.get('DECICO_RSI_TRAIN_PY',sys.executable)
            from controller.seed_service import identity
            from librsi.deployment import shared_lease_fds
            spec_path=directory/'trainer-service.json'
            write_json(spec_path,dict(owner=identity(os.getpid()),gpu=gpu,
                command=[python,'-B','-m','modeling.spin_train','--request',str(request_path)],
                log=str(directory/'trainer.log')))
            with (directory/'trainer-supervisor.log').open('x') as log:
                with phase('spin-training'):
                    child=subprocess.Popen([python,'-B','-m','controller.seed_service',str(spec_path)],
                        cwd=PROJECT_ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                        start_new_session=True,pass_fds=(lock.fileno(),*shared_lease_fds()))
                    write_json(directory/'trainer-process.json',{'pid':child.pid,'gpu':gpu,'request_sha256':digest(request)})
                    try:code=child.wait(timeout=training.get('max_training_hours',12)*3600)
                    except BaseException:
                        import signal
                        try:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                        except ProcessLookupError:pass
                        raise
            if code:raise InfraError('SPIN trainer failed; inspect '+str(directory/'trainer.log'))
            result=read_json(directory/'result.json')
            if result.get('request_sha256') != digest(request):raise InfraError('SPIN trainer request binding changed')
            return result
