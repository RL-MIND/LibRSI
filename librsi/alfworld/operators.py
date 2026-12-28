"""Domain adapters reuse the existing official GEPA and restricted Meta Harness searches."""
from pathlib import Path

from librsi.operators.gepa import GEPAHarness, HarnessAdapter, split_improve
from librsi.operators.metarsi import MetaRSIHarness, excerpt
from librsi.operators.metarsi_patch import PatchCodec
from .evaluation import POLICY
from .harness import PromptComponents
from .io import read


def visible_trace(episode):
    """Only agent-visible evidence; never private game state or hidden legal actions."""
    trace = read(Path(episode) / 'trajectory.json')
    return {'initial_observation': trace['initial']['observation'],
            'steps': [{'response': s['response'], 'action': s['action'],
                       'observation': s.get('environment', {}).get('observation'),
                       'format_error': s.get('format_error')}
                      for s in trace['steps']],
            'outcome': {key: trace['outcome'].get(key) for key in
                        ('resolved', 'termination', 'failure_labels')}}


class ALFWorldAdapter(HarnessAdapter):
    codec_class = PromptComponents
    execution_model = ('Prompt segments of one ALFWorld text agent. Each action costs one model call; '
                       'the immutable one-command protocol and execution budget cannot change.')

    def execution_trace(self, episode):
        return visible_trace(episode)

    @staticmethod
    def inputs(row):
        return {'category': row['category'], 'immutable_execution_policy': POLICY}


class ALFWorldSplit:
    def split_rows(self, context):
        from librsi.operator_v1.protocol import enabled, harness_split
        if enabled(context.config):
            return harness_split(context.improve_rows, self.domain, context.config['method'], context.iteration)
        return split_improve(context.improve_rows, context.seed, self.params['train_size'],
                             self.params['val_size'], domain='alfworld')


class ALFWorldGEPA(ALFWorldSplit, GEPAHarness):
    domain = 'alfworld'
    adapter_class = ALFWorldAdapter


class ALFWorldPatchCodec(PatchCodec):
    codec_class = PromptComponents


class ALFWorldMetaHarness(ALFWorldSplit, MetaRSIHarness):
    domain = 'alfworld'
    codec_class = ALFWorldPatchCodec

    def evidence(self, shard, directory):
        return [{'ref': f'e{i}', 'task_id': str(row['task_id']),
                 'immutable_execution_policy': POLICY,
                 'inputs_excerpt': excerpt({'category': row['category']}, 2500),
                 'feedback_excerpt': excerpt({key: result.get(key) for key in
                     ('resolved', 'termination', 'failure_labels')}, 1500),
                 'trajectory_excerpt': excerpt(visible_trace(result['episode_dir']), 4000)}
                for i, (row, result) in enumerate(shard['cases'][:3])]
