"""Explicit, sealed DynMeanBO validation-coverage admission amendment."""
from common import is_validation_group

def apply(deficits, coverage, samples, config):
    from modeling.generation_failure import policy
    spec=(policy() or {}).get('data_readiness')
    if not spec:return deficits, None
    if spec.get('version')!='validation-coverage-6of8-v1':raise ValueError('Unknown Data readiness amendment')
    training_contract = (set(config)=={'qualification','bfcl_only','data_training','initial_ids','training_role'}
        and config.get('training_role') in ('data','model'))
    if (config.get('operators')!=['data','model'] and not training_contract) or len(coverage)!=8:
        raise ValueError('Readiness amendment only supports the declared eight-category Data/Model campaign')
    if spec.get('minimum_validation_categories')!=6 or spec.get('minimum_validation_groups')!=16:
        raise ValueError('Unexpected amended validation thresholds')
    effective=dict(deficits)
    waived={k:v for k,v in deficits.items() if k.endswith('/validation') and v}
    for c in coverage:effective[c+'/validation']=0
    validation_groups={s['split_group'] for s in samples if is_validation_group(s['split_group'])}
    present=sum(v['validation_groups']>0 for v in coverage.values())
    effective['validation_categories']=max(0,6-present)
    effective['validation_groups']=max(0,16-len(validation_groups))
    return effective, {'version':spec['version'],'minimum_validation_categories':6,
        'minimum_validation_groups':16,'observed_validation_categories':present,
        'observed_validation_groups':len(validation_groups),'waived_category_deficits':waived,
        'training_coverage_and_all_other_floors_unchanged':True,
        'split_groups_unchanged':True,'selection_and_audit_unchanged':True}
