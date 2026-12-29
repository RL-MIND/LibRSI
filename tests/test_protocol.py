"""Regression tests for the v1 protocol."""
import json
import tempfile
import unittest
from pathlib import Path
from librsi.operator_v1.schedule import execute
from librsi.operator_v1.data import Collector
from librsi.operator_v1.protocol import strict_pairs, common_holdout
from librsi.operator_v1.runtime import training_entry, ImproveBudget
from librsi.operator_v1.ledger import LimitReached, UncertainReceipt
from librsi.operator_v1.plan import plans
from librsi.operator_v1.release import splits

class Protocol(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.rows={s:[dict(task_id=s,category='abc')] for s in ('improve','selection','audit')}

    def test_matrix(self):
        jobs=list(plans())
        self.assertEqual(96,len({j['run_id'] for j in jobs}))
        self.assertEqual(576,sum(j['rounds'] for j in jobs))

    def test_pairs(self):
        rows=[dict(task_id=i) for i in [1,2]]
        a=[dict(task_id=1,resolved=False),dict(task_id=2,resolved=True)]
        b=[dict(task_id=2,resolved=False),dict(task_id=1,resolved=True)]
        tie=strict_pairs(a,b,rows)
        self.assertEqual((tie['wins'],tie['losses'],tie['accepted']),(1,1,False))
        for bad in [b[:1],b[:1]*2,[b[0],dict(b[1],error='timeout')],[b[0],dict(b[1],resolved=1)]]:
            with self.assertRaises(ValueError):strict_pairs(a,bad,rows)

    def test_leakage(self):
        self.rows['audit']=self.rows['improve']
        with self.assertRaises(ValueError):splits(self.rows)

    def test_holdout(self):
        rows=[dict(category='c',task_id=str(i),split_group=str(i//2)) for i in range(100)]
        self.assertEqual(common_holdout(rows),common_holdout(list(reversed(rows))))
        self.assertEqual(len({r['split_group'] for r in common_holdout(rows)}),32)

    def test_controller(self):
        d=self.path/'controller'
        def propose(agent, tasks, memory, spec):
            if spec['round'] == 3:
                return None, memory, {'units': 1}
            agent.update(checkpoint=str(spec['round']), pool='pool-'+str(spec['round']))
            return agent, memory, {'units': spec['limit']}
        def score(agent, tasks, stage):
            return [dict(task_id=r['task_id'], resolved=agent['pool']!='initial') for r in tasks]
        final=execute(initial=dict(checkpoint='base',pool='initial',harness='fixed'),
                      schedule=['rerest']*6, operators={'rerest':propose}, rows=self.rows,
                      evaluate=score, benchmark='fixture', seed=42, output=d)
        self.assertEqual(final,dict(checkpoint='1',pool='pool-1',harness='fixed'))
        self.assertEqual(len(list(d.glob('*/test.json'))),7)
        self.assertFalse(list((d/'round-3').glob('validation*')))
        self.assertFalse(json.loads((d/'round-3/decision.json').read_text())['nominated'])
        self.assertFalse(json.loads((d/'round-2/decision.json').read_text())['accepted'])

    def test_audit_isolation_and_rollback(self):
        for flip in (0,1):
            private=[]
            def propose(agent, tasks, memory, spec):
                self.assertEqual(tasks,self.rows['improve'])
                self.assertEqual(agent,dict(checkpoint='old',pool='old',harness='h'))
                private.append(memory)
                agent.update(pool='new',checkpoint='new')
                return agent,42,{'units':128}
            def score(agent,tasks,stage):
                good=agent['pool']=='old' if stage!='test' else bool(flip)
                agent.clear()
                return [dict(resolved=good,task_id=tasks[0]['task_id'])]
            d=self.path/str(flip)
            execute(initial=dict(checkpoint='old',pool='old',harness='h'),schedule=['rerest']*2,
                 operators={'rerest':propose},rows=self.rows,evaluate=score,benchmark='fixture',output=d,seed=42)
            self.assertEqual(private,[None,42])
        for t in [1,2]:
            self.assertEqual(*[(self.path/str(i)/f'round-{t}/decision.json').read_bytes() for i in [0,1]])

    def test_harness_limits(self):
        meter=ImproveBudget(self.path/'r.db','one')
        for i in range(256):
            meter.execute(str(i),dict(i=i),lambda:{'resolved':False})
        meter.execute('0',dict(i=0),lambda:self.fail('duplicate execution'))
        with self.assertRaises(LimitReached):
            meter.execute('extra',{},lambda:self.fail('over limit'))

    def test_training_receipts(self):
        c=dict(kind='hp',scope='one',directory=self.path,ledger=self.path/'r.db',
               parent_sha256='checkpoint',pool_sha256='pool')
        for i in range(6):training_entry(context=c,job_id=str(i),recipe={'i':i})
        with self.assertRaises(UncertainReceipt):training_entry(context=c,job_id='1',recipe={'i':1})
        with self.assertRaises(LimitReached):training_entry(context=c,job_id='7',recipe={})

    def test_data_seal(self):
        batch=Collector(self.path,method='toolgrad',iteration=0,parent=[],validation_groups=[],
                        verify=None,encode=None)
        batch.doc['eligible']={str(i):i for i in range(127)}
        with self.assertRaises(ValueError):batch.seal()
        batch.doc['eligible']['127']=127
        self.assertEqual(128,len(batch.seal()))
        batch.check_consumed(batch.doc['seal'])
        with self.assertRaises(ValueError):batch.check_consumed(['0']*128)

    def test_artifact_drift(self):
        from librsi.operator_v1.trace import identities,reconcile
        from librsi.operator_v1.protocol import digest
        f=self.path/'a'
        f.write_text('initial')
        parent=dict(harness=str(f))
        cfg=dict(weight_manifest_sha256='base')
        proposal=dict(candidate=None)
        decision=dict(parent=parent,candidate=None,accepted=False,formal_state=parent,
                      formal_state_sha256=digest(parent),retained_assets=identities(parent,cfg))
        reconcile(decision,proposal,parent,cfg)
        f.write_text('changed')
        with self.assertRaises(ValueError):reconcile(decision,proposal,parent,cfg)

    def test_all_compositions(self):
        from librsi.config import load
        from librsi.registry import validate
        for path in (Path(__file__).resolve().parents[1]/'configs').glob('*.yaml'):
            with self.subTest(config=path.name):validate(load(path))
