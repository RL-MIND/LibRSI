"""Fixed Student Data source receipts; no auxiliary Bayesian policy or Teacher."""
from pathlib import Path
from common import digest, read_json, write_json
from infra import InspectionRequired
from controller import decision_router
from librsi.operators.dynmeanbo_data import enabled

CONTRACT='dynmeanbo-current-student-fixed-v1'


def fixed(config):
    return enabled(config) and not decision_router.enabled(config)


class Store:
    def __init__(self,config,root):
        if not fixed(config):raise ValueError('Fixed Data receipts require the Student-only DynMeanBO arm')
        from project_paths import output_path
        self.root=output_path(Path(root)/'student-data-sources')
        self._save(self.root/'manifest.json',{'contract':CONTRACT,'seed':config['seed'],'selection':'fixed_student_only','posterior_learning':False})

    def _save(self,path,value):
        if path.exists() and read_json(path)!=value:raise InspectionRequired('Student Data receipt changed: '+str(path))
        write_json(path,value)
        return value

    def path(self,kind,ident):return self.root/kind/(digest(ident)+'.json')

    def decision(self,ident):
        path=self.path('decisions',ident)
        if not path.exists():return None
        doc=read_json(path)
        if doc['sha256']!=digest({k:v for k,v in doc.items() if k!='sha256'}) or doc['decision']['decision_id']!=ident:
            raise InspectionRequired('Student Data decision evidence changed')
        return doc

    def require(self,decision):
        doc=self.decision(decision['decision_id'])
        if not doc or doc['decision']!=decision:raise InspectionRequired('Uncommitted Student Data source')

    def status(self,ident):
        doc=self.decision(ident)
        if doc is None:return None
        path=self.path('outcomes',ident)
        if not path.exists():return {'status':'selected','outcome':None}
        record=read_json(path);out=record['outcome']
        if record['sha256']!=digest(out) or out['decision_sha256']!=digest(doc['decision']):
            raise InspectionRequired('Student Data outcome evidence changed')
        return {'status':'completed' if type(out['success']) is bool else 'censored','outcome':out}


def choose(config,root,**request):
    if not fixed(config):return decision_router.choose(config,root,**request)
    legal=request['legal_actions'];allowed=[a for a in legal if a in ('student_initial','student_retry')]
    if not allowed or len(set(legal))!=len(legal):raise ValueError('Student-only Data has no legal Student source')
    action=allowed[0]
    decision={'decision_id':request['decision_id'],'node':request['node'],'action':action,
        'source':CONTRACT,'source_policy':CONTRACT,'legal_actions':allowed,'seed':request['seed'],
        'input_sha256':digest(request),'auxiliary_models':[],'posterior_learning':False}
    store=Store(config,root);doc={'request':request,'decision':decision};doc['sha256']=digest(doc)
    store._save(store.path('decisions',decision['decision_id']),doc)
    return decision


def observe(config,root,decision,success,*,reason,evidence=None):
    if not fixed(config):return decision_router.observe(config,root,decision,success,reason=reason,evidence=evidence)
    if success is not None and type(success) is not bool:raise ValueError('Expected observed bool or censored None')
    store=Store(config,root);store.require(decision)
    out={'decision_id':decision['decision_id'],'decision_sha256':digest(decision),'success':success,'reason':reason,'evidence':evidence}
    return store._save(store.path('outcomes',decision['decision_id']),{'outcome':out,'sha256':digest(out)})


def record_measurement(config,root,decision,kind,payload):
    if not fixed(config):return decision_router.record_measurement(config,root,decision,kind,payload)
    store=Store(config,root);store.require(decision)
    doc={'decision_sha256':digest(decision),'kind':kind,'payload':payload};doc['sha256']=digest(doc)
    return store._save(store.path('measurements',[decision['decision_id'],kind]),doc)


def record_reward(config,root,decision,observation_id,reward,*,evidence=None):
    if not fixed(config):return decision_router.record_reward(config,root,decision,observation_id,reward,evidence=evidence)
    # Audit an existing terminal observation; never fit a Data-selection posterior.
    store=Store(config,root);store.require(decision)
    doc={'decision_sha256':digest(decision),'observation_id':observation_id,'value':reward,'evidence':evidence,'used_for_policy_learning':False}
    doc['sha256']=digest(doc)
    return store._save(store.path('audit-rewards',[decision['decision_id'],observation_id]),doc)

# Existing solver measurement guards retain their original protocol semantics.
tree_enabled=decision_router.tree_enabled
contextual_enabled=decision_router.contextual_enabled
