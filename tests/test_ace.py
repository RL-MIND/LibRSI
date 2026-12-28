"""Offline integration tests: no model/network/GPU calls."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / 'decico_rsi')]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from common import read_json, write_json, digest
from project_paths import RUNTIME_ROOT
from harness.manager import initial_artifact, save_version, validate_artifact
from harness.ace_context import empty_book, apply_additions, tag_bullets, render_book
from benchmarks.runtime import harness_extra
from librsi.api import Context
from librsi.operators.ace import ACEHarness
from librsi.services import Services


def addition(content='Check required argument names against the tool schema.'):
    return dict(type='ADD', section='strategies_and_insights', content=content)


class FakeServices:
    def __init__(self, context, invalid=False, success=True):
        self.context, self.invalid, self.success = context, invalid, success
        self.calls, self.evaluated, self.role_prompts = [], [], []
    read_harness = Services.read_harness
    save_harness = Services.save_harness
    def ace_token_count(self, text):
        return len(text.split())
    def ace_embeddings(self, texts, model):
        return [[1., 0.] for _ in texts]
    def ace_complete(self, prompt, directory, *, role, backend, seed):
        self.role_prompts.append((role, prompt))
        self.calls.append(role)
        if self.invalid and role == 'curator':
            return '{invalid'
        if role == 'usage':
            return '{"bullet_ids":[]}'
        if role == 'reflector':
            return json.dumps(dict(reasoning='Analysis', error_identification='Mismatch',
                root_cause_analysis='Schema mismatch', correct_approach='Check schema',
                key_insight='Validate required arguments', bullet_tags=[]))
        if role == 'refinement':
            return '{"content":"Check required names and types against the schema."}'
        return json.dumps(dict(reasoning='New reusable lesson', operations=[addition()]))
    def evaluate_improve(self, candidate, directory, *, rows):
        artifact = self.read_harness(candidate)
        self.evaluated.append((copy.deepcopy(rows), copy.deepcopy(artifact)))
        results = []
        for i, row in enumerate(rows):
            episode = Path(directory) / str(i)
            resolved = self.success and bool(artifact.get('ace', {}).get('playbook', {}).get('bullets'))
            write_json(episode / 'static-generation.json', {'response': [], 'usage': {}})
            results.append(dict(domain=row['domain'], task_id=row['task_id'], resolved=bool(resolved),
                                episode_dir=str(episode)))
        return dict(complete=True, results=results)


class ACETests(unittest.TestCase):
    def setUp(self):
        RUNTIME_ROOT.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=RUNTIME_ROOT)
        self.directory = Path(self.tmp.name)
        self.parent = save_version(self.directory / 'parent', initial_artifact())
        self.rows = [dict(domain='bfcl', task_id=str(i), split_role='improve', split_group=str(i),
                          messages=[dict(role='user', content='Call the tool')], tools=[],
                          expected_calls=[{'name': 'REFERENCE_SENTINEL', 'arguments': {}}]) for i in range(8)]
        self.c = Context(state=dict(model='fake', harness=str(self.parent)), diagnosis={},
            improve_rows=self.rows, config={'seed': 7}, iteration=0, seed=8, workdir=self.directory / 'round0')
    def tearDown(self):
        self.tmp.cleanup()
    def operator(self, **kwargs):
        return ACEHarness(train_size=3, val_size=2, max_reflection_rounds=2, eval_every=2,
                          max_metric_calls=40, **kwargs)
    def test_ids_counts_and_atomic_deltas(self):
        book = apply_additions(empty_book(), [addition(), addition(), addition('Check types')])
        self.assertEqual([b['id'] for b in book['bullets']], ['strat-00001', 'strat-00002'])
        tagged = tag_bullets(book, [{'id':'strat-00001', 'tag':'helpful'}], ['strat-00001'])
        self.assertEqual(tagged['bullets'][0]['helpful'], 1)
        self.assertEqual(book['bullets'][0]['helpful'], 0)
        with self.assertRaises(ValueError):
            tag_bullets(book, [{'id':'strat-00001', 'tag':'harmful'}], [])
        with self.assertRaises(ValueError):
            apply_additions(book, [addition('new'), {'type':'DELETE'}])
        self.assertEqual(book['next_id'], 3)
    def test_full_context_hash_and_legacy(self):
        artifact = initial_artifact()
        self.assertEqual(harness_extra(self.rows[0], self.c.state), '')
        long = 'Guidance ' * 2000
        artifact['ace'] = dict(playbook=apply_additions(empty_book(), [addition(long)]), reflection='')
        path = save_version(self.directory / 'long', artifact)
        text = harness_extra(self.rows[0], dict(harness=str(path)))
        self.assertIn(long.strip(), text)
        changed = copy.deepcopy(artifact)
        changed['ace']['playbook']['bullets'][0]['content'] += 'new'
        other = save_version(self.directory / 'long', changed)
        self.assertNotEqual(path, other)
        bad = copy.deepcopy(artifact); bad['ace']['playbook']['bullets'] *= 2
        with self.assertRaises(ValueError):validate_artifact(bad)
    def test_reusable_candidate_and_partition(self):
        operator, service = self.operator(), FakeServices(self.c)
        parent_hash = digest(read_json(self.parent / 'artifact.json'))
        result = operator.improve(self.c, service)
        self.assertIsNotNone(result.candidate)
        candidate = service.read_harness(result.candidate)
        self.assertEqual(candidate['ace']['reflection'], '')
        self.assertEqual(parent_hash, digest(read_json(self.parent / 'artifact.json')))
        self.assertLessEqual(result.metadata['metric_calls'], 40)
        partition = result.metadata['partition']
        self.assertFalse(set(partition['train']) & set(partition['validation']))
        for rows, artifact in service.evaluated:
            self.assertTrue(all(r['split_role'] == 'improve' for r in rows))
        for role, prompt in service.role_prompts:
            if role == 'usage':self.assertNotIn('REFERENCE_SENTINEL', prompt)
        self.assertIn('REFERENCE_SENTINEL', next(t for r,t in service.role_prompts if r == 'reflector'))
    def test_working_book_survives_rejection_and_round(self):
        operator = self.operator()
        result = operator.improve(self.c, FakeServices(self.c, success=False))
        self.assertIsNone(result.candidate)
        snapshot = operator.state_dict()
        self.assertTrue(snapshot['working_playbook']['bullets'])
        resumed = self.operator();resumed.load_state_dict(snapshot)
        self.c.workdir = self.directory / 'round1';self.c.iteration=1;self.c.seed=9
        second = resumed.improve(self.c, FakeServices(self.c, success=False))
        self.assertEqual(resumed.state_dict()['epochs'], 2)
        self.assertEqual(second.metadata['working_bullets'], 1)
    def test_invalid_curator_is_local_failure(self):
        result = self.operator().improve(self.c, FakeServices(self.c, invalid=True))
        self.assertIsNone(result.candidate)
        self.assertGreater(result.metadata['invalid_outputs'], 0)
    def test_unknown_infrastructure_error_propagates(self):
        s = FakeServices(self.c)
        def fail(*a, **kw):raise RuntimeError('server unavailable')
        s.evaluate_improve = fail
        with self.assertRaisesRegex(RuntimeError, 'server unavailable'):
            self.operator().improve(self.c, s)
    def test_uncertain_journal_not_blindly_replayed(self):
        from librsi.operators.metarsi import SearchLedger
        from infra import InspectionRequired
        ledger = SearchLedger(self.directory / 'ledger', {'x':1})
        def fail():raise RuntimeError('interrupted')
        with self.assertRaises(RuntimeError):ledger.step('call', {}, fail)
        with self.assertRaises(InspectionRequired):ledger.step('call', {}, lambda: 1)
    def test_completed_journal_replay(self):
        from librsi.operators.metarsi import SearchLedger
        ledger = SearchLedger(self.directory / 'ledger', {'x':1})
        self.assertEqual(ledger.step('call', {}, lambda: 3), 3)
        self.assertEqual(ledger.step('call', {}, lambda: self.fail('must not repeat')), 3)
    def test_service_rejects_heldout_and_modified_rows(self):
        service = Services(self.c)
        bad = dict(self.rows[0], split_role='audit')
        with self.assertRaises(ValueError):service.evaluate_improve(self.c.state, self.directory, rows=[bad])
        with self.assertRaises(ValueError):service.evaluate_improve(self.c.state, self.directory, rows=[dict(self.rows[0], tools=[1])])
    def test_budget_stops_and_resumes_cursor(self):
        op = ACEHarness(train_size=3, val_size=2, max_reflection_rounds=2,
                        max_metric_calls=9, eval_every=99)
        first = op.improve(self.c, FakeServices(self.c, success=False))
        self.assertTrue(first.metadata['budget_stopped'])
        self.assertEqual(op.state_dict()['cursor'], 1)
        self.assertEqual(op.state_dict()['epochs'], 0)
        self.c.workdir = self.directory / 'next';self.c.iteration += 1
        second = op.improve(self.c, FakeServices(self.c, success=False))
        self.assertEqual(op.state_dict()['cursor'], 2)
        self.assertLessEqual(second.metadata['metric_calls'], 9)
    def test_no_reference_to_reflector_in_feedback_only_mode(self):
        op = self.operator(use_ground_truth=False)
        service = FakeServices(self.c)
        op.improve(self.c, service)
        self.assertTrue(service.role_prompts)
        self.assertFalse(any('REFERENCE_SENTINEL' in text for _,text in service.role_prompts))
    def test_oversized_delta_preserves_existing_playbook(self):
        op = self.operator(playbook_token_budget=40)
        service = FakeServices(self.c)
        original = service.ace_complete
        def complete(prompt, directory, **kwargs):
            if kwargs['role'] == 'curator':
                return json.dumps({'operations':[addition('generic ' * 200)]})
            return original(prompt, directory, **kwargs)
        service.ace_complete = complete
        result = op.improve(self.c, service)
        self.assertGreater(result.metadata['budget_rejected_deltas'], 0)
        self.assertFalse(op.state_dict()['working_playbook']['bullets'])
        self.assertIsNone(result.candidate)
    def test_student_only_contract(self):
        from librsi.config import load
        from modeling.teacher import configure
        from modeling.single_model import validate
        config = load(ROOT / 'configs/ace-harness-only.yaml')
        config = configure(config, models_root='/models')
        validate(config)
        self.assertNotIn('teacher', config)
        self.assertNotIn('teacher', config['serving_requirements'])
        self.assertNotIn('data_service', config)
        bad = copy.deepcopy(config)
        bad['librsi']['operators']['harness']['params']['reflector']='teacher'
        with self.assertRaises(ValueError):validate(bad)
        from modeling import client
        from unittest.mock import patch
        with patch.dict(os.environ, {'DECICO_RSI_STUDENT_ONLY':'1'}):
            with self.assertRaises(client.ServiceIdentityError):client.data_chat([])
    def test_configuration_single_operator(self):
        from librsi.config import load
        from librsi.registry import validate, build
        for name in ('ace-harness-only', 'ace-harness-refine'):
            config = load(ROOT / 'configs' / (name+'.yaml'))
            composition = validate(config)
            from controller.nested_search import validate_config
            validate_config(config)
            self.assertEqual(config['operators'], ['harness'])
            self.assertEqual(config['iterations'], 6)
            self.assertEqual(build(composition['selector'], 'selector').select(self.c, ['harness']), 'harness')
    def test_semantic_refinement(self):
        base = initial_artifact()
        book = apply_additions(empty_book(), [addition('Check names'), addition('Check argument names')])
        book['bullets'][0]['helpful']=2;book['bullets'][1]['harmful']=1
        base['ace']=dict(playbook=book,reflection='')
        self.c.state['harness']=str(save_version(self.directory/'refine-parent',base))
        op = self.operator(semantic_dedup=True, refine_every=1)
        op.improve(self.c, FakeServices(self.c, success=False))
        state = op.state_dict()['working_playbook']
        self.assertEqual(len(state['bullets']), 1)
        self.assertEqual(state['bullets'][0]['id'], 'strat-00001')
        self.assertEqual(state['bullets'][0]['helpful'],2)
        self.assertEqual(state['bullets'][0]['harmful'],1)
        self.assertGreaterEqual(state['next_id'],4)


if __name__ == '__main__':unittest.main()
