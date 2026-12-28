"""Native WebShop bindings for the shared GEPA and Meta Harness searches."""
from pathlib import Path

from .harness import PromptComponents, bootstrap
bootstrap()
from librsi.operators.gepa import GEPAHarness, HarnessAdapter, split_improve
from librsi.operators.metarsi import MetaRSIHarness, excerpt
from librsi.operators.metarsi_patch import PatchCodec
from .evaluation import POLICY
from .io import read


def visible_trace(episode):
    trace = read(Path(episode) / 'trajectory.json')
    return {'initial_observation': trace['initial']['observation'],
            'steps': [{'response': step['response'], 'action': step['action'],
                       'observation': step.get('environment', {}).get('observation'),
                       'format_error': step.get('format_error')} for step in trace['steps']],
            'outcome': {key: trace['outcome'].get(key) for key in
                        ('resolved', 'termination', 'failure_labels')}}


class WebShopAdapter(HarnessAdapter):
    codec_class = PromptComponents
    execution_model = ('Prompt segments of one WebShop text agent. Each search/click action costs '
                       'one model call; the immutable one-command protocol and execution budget cannot change.')

    def execution_trace(self, episode):
        return visible_trace(episode)

    @staticmethod
    def inputs(row):
        return {'category': row['category'], 'immutable_execution_policy': POLICY}


class WebShopSplit:
    def split_rows(self, context):
        from librsi.operator_v1.protocol import enabled, harness_split
        if enabled(context.config):
            return harness_split(context.improve_rows, self.domain, context.config['method'], context.iteration)
        return split_improve(context.improve_rows, context.seed, self.params['train_size'],
                             self.params['val_size'], domain='webshop')


class WebShopGEPA(WebShopSplit, GEPAHarness):
    domain = 'webshop'
    adapter_class = WebShopAdapter


class WebShopPatchCodec(PatchCodec):
    codec_class = PromptComponents


class WebShopMetaHarness(WebShopSplit, MetaRSIHarness):
    domain = 'webshop'
    codec_class = WebShopPatchCodec

    def evidence(self, shard, directory):
        return [{'ref': f'e{i}', 'task_id': str(row['task_id']),
                 'immutable_execution_policy': POLICY,
                 'inputs_excerpt': excerpt({'category': row['category']}, 2500),
                 'feedback_excerpt': excerpt({key: result.get(key) for key in
                                               ('resolved', 'termination', 'failure_labels')}, 1500),
                 'trajectory_excerpt': excerpt(visible_trace(result['episode_dir']), 4000)}
                for i, (row, result) in enumerate(shard['cases'][:3])]
