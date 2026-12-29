"""Exercise the real LLAMBO loop with synthetic inference and training callbacks."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from unittest import TestCase
import sys
import json
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'decico_rsi'))
from librsi.api import Availability
from librsi.operator_v1.protocol import INITIAL_RECIPE, SPACE
from librsi.operators.llambo import LLAMBOModel

class SearchTests(TestCase):
    def test_plateau_sees_all_six_full_panels(self):
        panel = [dict(domain='bfcl', category='test', task_id=str(i)) for i in range(32)]
        cfg = dict(protocol='operator-v1', recipe_space=SPACE, _operator_v1_hp_panel=panel)
        parent = dict(model='fixture', harness='h', data_version=0, recipe=INITIAL_RECIPE)
        evaluations, recipes = [], []

        def evaluate(state, directory, *, rows):
            self.assertEqual(rows, panel)
            evaluations.append(state['model'])
            return dict(complete=True, results=[dict(r, resolved=False) for r in rows])

        def complete(payload, directory, *, seed):
            if payload['stage']=='surrogate':
                return json.dumps(dict(scores=[.2, .8]))
            lr = (10+len(recipes))*1e-6
            return json.dumps(dict(recipes=[dict(INITIAL_RECIPE, learning_rate=lr, epochs=e)
                                            for e in (1,3)]))

        def train(recipe, directory, **kwargs):
            recipes.append(recipe)
            return dict(parent, model=str(len(recipes)),recipe=recipe), {}

        services = SimpleNamespace(evaluate_improve=evaluate, llambo_complete=complete,
                                   train_recipe=train)
        op = LLAMBOModel(max_trainings=6, n_candidates=2, eval_size=32)
        (ROOT/'.runtime').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp, \
             patch.object(op,'available',return_value=Availability(True)), \
             patch('controller.state_assets.fingerprint',return_value={'accepted_pool':'same'}), \
             patch('librsi.operators.llambo_services.reference_recipe',return_value=INITIAL_RECIPE):
            ctx = SimpleNamespace(state=parent, config=cfg, seed=42, workdir=Path(tmp), diagnosis={})
            result = op.improve(ctx,services)
        self.assertEqual(len(recipes),6)
        self.assertEqual([x['epochs'] for x in recipes],[1,3,3,3,3,3])
        self.assertEqual(evaluations,['fixture','1','2','3','4','5','6'])
        self.assertIsNone(result.candidate)

    def test_webshop_executes_the_literal_action(self):
        from librsi.webshop.evaluation import run_episode
        row=dict(task_id='fixture', category='fixture', split_group='group', split_role='improve')
        actions=[]
        def reset(**kw):
            return dict(observation='page', available_actions=['next'], success=False)
        def step(action):
            actions.append(action)
            return dict(reset(),done=False,reward=0.0)
        def complete(messages,**kw):
            return (dict(content='click[next]'),
                    dict(finish_reason='stop',prompt_tokens=3,completion_tokens=2),'hash')
        (ROOT/'.runtime').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp, \
             patch('librsi.webshop.evaluation.verify_game'):
            outcome=run_episode(row,data_root=tmp,output=Path(tmp)/'episode',
                       completion=complete,model='fixture',max_steps=4,
                       environment=SimpleNamespace(reset=reset,step=step))
        self.assertEqual(actions,['click[next]']*4)
        self.assertEqual(outcome['environment_steps'],4)
        self.assertTrue(outcome['complete'])
