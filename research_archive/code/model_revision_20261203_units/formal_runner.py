"""New-unit ORIGINAL primary20 formal comparison (metadata/code until root runs).

Ours is frozen once from independently audited new150 development. Baselines
are fresh under the same canonical units and exact original masks. Old results
and fitted banks are never input rows. Neural methods are required, never skipped.
"""
from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
import argparse,copy,gc,hashlib,importlib.util,json,os,sys,threading,time
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
DEV_SOURCE=HERE/'development_runner.py';DEV_SHA='14c4b8463ad8fc89f944ea0e5c453755b29e7b2a4941e62af166f5b3475fb30c'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def resolve(p):
    q=(ROOT/str(p).replace('\\','/')).resolve()
    if not q.is_relative_to(ROOT):raise PermissionError('Input outside E workspace')
    return q
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
if sha(DEV_SOURCE)!=DEV_SHA:raise RuntimeError('Frozen canonical protocol provider changed')
dev=load(DEV_SOURCE,'_formal_readonly_unit_provider');unit=dev.unit;codec=unit.codec
np,pd,common,guard,models,suite_core=dev.np,dev.pd,dev.common,dev.guard,dev.models,dev.suite_core
from threadpoolctl import threadpool_limits
COHORT='primary';OUT=ROOT/'outputs/model_revision_20261203_units/formal/primary';SOURCE=Path(__file__);ENTRYPOINT=SOURCE
INVENTORY=ROOT/'outputs/model_revision_20261203_units/formal_planning/formal_inventory_and_interface_plan.json'
INVENTORY_SHA='f4ada47c30639d2992b014a8d17a34ff873485a3a64152954690fac29579b3d6'
REGISTRATION=OUT/'research_plan.json';EXECUTION=OUT/'execution_plan.json';PREFLIGHT=OUT/'implementation_preflight.json';PEER=OUT/'independent_review/runner_peer_review.json'
RECOVERY=ROOT/'outputs/model_revision_20261203_units/serialization_recovery'
RECOVERY_FROZEN=RECOVERY/'execution_plan.json';SELECTION=RECOVERY/'selection.json';DEV_AUDIT=RECOVERY/'independent_numeric_audit_v2/audit.json'
AUDIT_SOURCE=HERE/'recovery_numeric_audit_v2.py';AUDIT_SHA='974198623bfdbbc5ecc46b1e76a5fcf2b2391bd9e020bce46c3eafcf44a86b0b'
SERIALIZATION_SOURCE=HERE/'serialization_adapter.py'
AUTHORITY_PREFLIGHT=ROOT/'outputs/model_revision_20261203_units/formal/authority_preflight.json'
BASELINES=['Median','KNN','MICE','MissForest','SoftImpute','SoftImpute-rank30','Low-rank SVD','GAIN-style','DeepForest-style','SAITS-style','Tuned DAE','TabImpute (2025)','DiffPuter','ExtraTrees']
PCAT={f'Pcat({n})':n for n in ['Median','MissForest','DeepForest-style','ExtraTrees']};OURS='Ours';TASK_COUNT=20;ROW_COUNT=380
SHARED={'Median':'median','KNN':'knn','MissForest':'missforest','ExtraTrees':'extratrees'};NEURAL={'TabImpute (2025)':'tabimpute_adapter.py','DiffPuter':'diffputer_adapter.py'}
METRICS=dev.METRICS.copy();_FOLD_LOCK=threading.RLock();_FOLD_ACTIVE=False
def configure():
    tmp=OUT/'tmp';tmp.mkdir(parents=True,exist_ok=True)
    for k in ['TEMP','TMP','TMPDIR','JOBLIB_TEMP_FOLDER','XDG_CACHE_HOME','XDG_CONFIG_HOME','MPLCONFIGDIR','HF_HOME','HF_HUB_CACHE','TORCH_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','NUMBA_CACHE_DIR']:os.environ[k]=str(tmp)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
configure()
def dump(path,value):
    p=Path(path).resolve()
    if not p.is_relative_to(OUT.resolve()):raise PermissionError('Formal output outside its cohort')
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),'utf-8');tmp.replace(p)
def pin_check(pins):
    for p,h in pins.items():
        if sha(resolve(p))!=h:raise RuntimeError('Frozen formal input changed: '+p)
def artifacts(folder):return {rel(p):sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file() and p.name not in ['record.json','task.lock'] and not p.name.endswith('.tmp')}
def environment():return dev.environment()
def methods():return BASELINES+list(PCAT)+[OURS]
def slug(name):return ''.join(c if c.isalnum() else '_' for c in name).strip('_')
def space_gate(allowance=512*2**20):
    import shutil
    free=shutil.disk_usage(ROOT).free
    if free<5*2**30+allowance:raise OSError('E space gate: retain5GiB plus task allowance; no spill or deletion')
def inventory():
    if sha(INVENTORY)!=INVENTORY_SHA:raise RuntimeError('Audited original30 inventory changed')
    inv=read(INVENTORY);reg=read(REGISTRATION);tasks=[t for t in inv['tasks'] if t['cohort']==COHORT]
    if (reg['cohort']!=COHORT or reg['tasks']!=tasks or reg['independent_methods']!=BASELINES or reg['Pcat_processing_controls']!=PCAT or reg['required_rows']!=ROW_COUNT or len(tasks)!=TASK_COUNT or reg['historic_Ours_in_new_comparison']):raise RuntimeError('Original formal task/method registration changed')
    return inv,reg,tasks
def authority():
    """Exact original new-unit48 banks, completed72+78 and independent150 audit."""
    paths=[SELECTION,RECOVERY/'verification.json',RECOVERY_FROZEN,dev.FROZEN,RECOVERY/'by_fold.csv',RECOVERY/'aggregate.csv',DEV_AUDIT]
    if not all(p.is_file() for p in paths):raise PermissionError('Complete new150 selection AND independent audit required before formal freeze')
    chosen,verified,frozen,parent,_,_,audit=[read(p) if p.suffix=='.json' else None for p in paths]
    parent_sha,recovery_sha=sha(dev.FROZEN),sha(RECOVERY_FROZEN)
    if (chosen['status'] not in ['candidate_selected','selected_for_retrospective_evaluation'] or chosen['candidate_ids']!=dev.IDS or chosen['independent_controls']!=dev.CONTROLS or chosen['metrics']!=METRICS
        or chosen['selected']=='reference_consensus' or chosen['selected'] not in dev.IDS or not chosen['unique_selected_operator'] or chosen['parent_frozen_sha256']!=parent_sha or chosen['recovery_authority_sha256']!=recovery_sha
        or not chosen['canonical_runtime_required'] or not chosen['projection_must_be_None'] or chosen['required_callback_source']!='code/model_revision_20261203_units/protocol.py'
        or chosen['retained_parent_rows']!=72 or chosen['new_recovery_rows']!=78 or chosen['new_expert_fits']!=0 or chosen['formal_scored']):raise RuntimeError('Unique completed canonical recovery development operator required')
    if (frozen['status']!='frozen_explicit_type_decode_continuation' or frozen['parent_frozen_sha256']!=parent_sha or frozen['tasks']!=parent['tasks'] or frozen['unit_identity']!=parent['unit_identity'] or frozen['unit_identity']!=chosen['unit_identity']
        or frozen['candidate_ids']!=dev.IDS or frozen['independent_controls']!=dev.CONTROLS or frozen['methods']!=dev.METHODS or frozen['metrics']!=METRICS or frozen['retained_rows']!=72 or frozen['new_rows_required']!=78 or frozen['required_rows']!=150
        or frozen['new_expert_fits']!=0 or frozen['old_markers_or_files_modified'] or not frozen['canonical_runtime_required'] or not frozen['projection_must_be_None'] or frozen['parent_callback_source']!='code/model_revision_20261203_units/protocol.py'):raise RuntimeError('Original source/unit/fresh-bank continuation authority required')
    source,kw=dev.selection_operator(chosen['selected'])
    if chosen['operator_entrypoint']!=rel(source)+'::predict' or chosen['operator_fixed_kwargs']!=kw:raise RuntimeError('Selected implementation/configuration mismatch')
    if (verified['status']!='passed' or verified['selection_sha256']!=sha(SELECTION) or verified['method_rows_verified']!=150 or verified['development_folds_verified']!=6 or verified['candidate_count']!=18 or verified['independent_control_count']!=7 or verified['source_sha256']!=chosen['source_sha256']
        or verified['parent_frozen_sha256']!=parent_sha or verified['recovery_authority_sha256']!=recovery_sha or verified['unit_identity']!=chosen['unit_identity'] or verified['retained_parent_rows']!=72 or verified['new_recovery_rows']!=78 or verified['new_expert_fits']!=0 or verified['formal_scored']):raise RuntimeError('Full new150 verification required')
    if (audit['status']!='passed' or audit['tasks_verified']!=6 or audit['method_rows_verified']!=150 or audit['rows_independently_recomputed']!=150 or audit['candidate_count']!=18 or audit['independent_control_count']!=7
        or audit['parent_new_unit_rows_independently_recomputed']!=72 or audit['type_continuation_rows_independently_recomputed']!=78 or audit['protocol_method_aggregates_verified']!=50 or audit['old_unit_result_rows_reused']!=0
        or audit['same_parent_fresh_bank_batches_verified']!=48 or audit['same_parent_fresh_extra_control_calls_verified']!=18 or audit['new_expert_fits_in_recovery_or_audit']!=0 or not audit['source_to_canonical_metric_oracle_independent'] or not audit['all150_native_raw_source_deliveries_replayed']
        or audit['parent_frozen_authority_sha256']!=parent_sha or audit['recovery_authority_sha256']!=recovery_sha or audit['existing_selection_verified']!=chosen['selected'] or audit['unit_identity']!=chosen['unit_identity']
        or sha(AUDIT_SOURCE)!=AUDIT_SHA or audit['audit_script_sha256']!=AUDIT_SHA or audit['source_sha256'].get(rel(AUDIT_SOURCE))!=AUDIT_SHA):raise RuntimeError('Independent full72+78 numeric audit required')
    for p in paths[:-1]:
        if audit['authority_and_output_sha256'].get(rel(p))!=sha(p):raise RuntimeError('Independent audit does not bind authority file: '+rel(p))
    registry=chosen['outcome_registry'];keys={(t['stem'],name) for t in frozen['tasks'] for name in dev.METHODS}
    if len(registry)!=150 or {(r['stem'],r['candidate']) for r in registry}!=keys or sum(r['origin']=='parent_completed_new_unit' for r in registry)!=72 or sum(r['origin']=='type_restoring_continuation' for r in registry)!=78:raise RuntimeError('Exact150 two-origin outcome registry required')
    for r in registry:
        if chosen['source_sha256'].get(r['record_path'])!=r['record_sha256'] or audit['authority_and_output_sha256'].get(r['record_path'])!=r['record_sha256']:raise RuntimeError('An outcome record is not bound by selection and independent audit')
    pin_check(chosen['source_sha256']);pin_check(audit['authority_and_output_sha256']);pin_check(audit['source_sha256'])
    frame=pd.read_csv(RECOVERY/'by_fold.csv',float_precision='round_trip');calculated,_=dev.calculate_selection(frame)
    if len(frame)!=150 or any(chosen.get(k)!=v for k,v in calculated.items()) or chosen['by_fold_sha256']!=sha(RECOVERY/'by_fold.csv') or chosen['aggregate_sha256']!=sha(RECOVERY/'aggregate.csv'):raise RuntimeError('Unique canonical selector does not replay')
    witness={rel(p):sha(p) for p in paths};witness.update({p:h for p,h in audit['source_sha256'].items() if p.startswith('code/')})
    return chosen,witness,source,kw
def adapter(method):
    path=HERE/NEURAL[method]
    if not path.is_file():raise PermissionError('Required official adapter not ready; method cannot be skipped: '+method)
    m=load(path,'_formal_official_'+slug(method));return m
def budget(inv,method):return next(r['frozen_budget'] for r in inv['method_runtime_inventory'] if r['method']==method)
def adapter_contracts(inv):
    pins={}
    for method in [m for m in BASELINES if m in NEURAL]:
        m=adapter(method)
        if m.frozen_budget()!=budget(inv,method):raise RuntimeError('Official neural budget changed: '+method)
        pins.update(m.source_hashes());pins[rel(Path(m.__file__))]=sha(m.__file__)
        proofpath=ROOT/'outputs/model_revision_20261203_units/formal'/('tabimpute_adapter_preflight.json' if method.startswith('Tab') else 'diffputer_adapter_preflight.json');proof=read(proofpath)
        if proof['status']!='passed' or not all(c['passed'] for c in proof['checks']) or proof['source_sha256'].get(rel(Path(m.__file__)))!=sha(m.__file__):raise PermissionError('Current official adapter runtime proof required')
        pin_check(proof['source_sha256']);pins.update(proof['source_sha256']);pins[rel(proofpath)]=sha(proofpath)
    return pins
def serialization_contract():
    # Root's real-cache recovery must certify this layer first. Direct predict
    # in-memory success does not certify that a saved Coverage cache is usable.
    if not SERIALIZATION_SOURCE.is_file():raise PermissionError('Certified original3 roundtrip -> Coverage5 -> stable full-cache adapter required; no direct-predict workaround')
    m=load(SERIALIZATION_SOURCE,'_formal_certified_cache_adapter');contract=m.contract()
    if (contract.get('status')!='certified' or contract.get('arrays_unchanged') is not True or contract.get('saved_cache_revalidated') is not True or not contract.get('source_sha256')):raise PermissionError('Cache serialization recovery certification incomplete')
    pin_check(contract['source_sha256']);return contract['source_sha256']|{rel(SERIALIZATION_SOURCE):sha(SERIALIZATION_SOURCE)}
def prepare():
    inv,reg,tasks=inventory()
    result={'status':'metadata_only_no_canonical_conversion','cohort':COHORT,'tasks':tasks,'baseline_methods':BASELINES,'processing_controls':PCAT,'required_rows':ROW_COUNT,
        'original_inventory_sha256':sha(INVENTORY),'registration_sha256':sha(REGISTRATION),'authority_complete_files_exist':all(p.is_file() for p in [SELECTION,DEV_AUDIT]),'formal_frozen':False,'fits':0,'scores':0}
    dump(OUT/'preparation.json',result);return result
def source_setup():return dev.canonical_source(dev.metadata_authority())
def _passed(path,source):
    p=read(path)
    if p['status']!='passed' or not all(c['passed'] for c in p['checks']) or p['source_sha256'].get(rel(source))!=sha(source):raise PermissionError('Current complete runtime/peer required: '+rel(path))
    pin_check(p['source_sha256']);return {rel(path):sha(path)}
def freeze():
    inv,reg,tasks=inventory();chosen,witness,source,kw=authority();neural=adapter_contracts(inv);serial=serialization_contract()
    pins={p:h for p,h in inv['source_sha256'].items() if p.startswith(('code/','data/')) or p.endswith(('_masks.npz','/masks.npz'))};pins.update(neural);pins.update(serial)
    pins.update(chosen['source_sha256'])
    for p in [SOURCE,ENTRYPOINT,REGISTRATION,INVENTORY,HERE/'protocol.py',HERE/'codec.py',DEV_SOURCE,source]:pins[rel(p)]=sha(p)
    for name in ['serialization_amendment.json','recovery_authority_and_retention_amendment.json']:
        amendment=ROOT/'outputs/model_revision_20261203_units/formal_planning'/name;pins[rel(amendment)]=sha(amendment)
    pins.update(_passed(AUTHORITY_PREFLIGHT,SOURCE))
    pins.update(_passed(PREFLIGHT,ENTRYPOINT));pins.update(_passed(PEER,ENTRYPOINT));pin_check(pins)
    schema,view=source_setup();identity=codec.protocol_identity(view,unit_protocol_id=reg['unit_protocol_id'],study_registration_sha256=sha(REGISTRATION))
    if codec.observation_quality(view)['canonical_fraction_out_of_bounds']:raise RuntimeError('Keep source observations; canonical conflicts need separate preregistration')
    plan={'status':'frozen_new_unit_formal_before_any_fit','cohort':COHORT,'tasks':tasks,'methods':methods(),'baseline_methods':BASELINES,'Pcat':PCAT,'required_rows':ROW_COUNT,
        'selected':chosen['selected'],'operator':{'source':rel(source),'callable':'predict','fixed_kwargs':kw},'selection_sha256':sha(SELECTION),'development_witness_sha256':witness,
        'registration_sha256':sha(REGISTRATION),'unit_identity':identity,'environment':environment(),'source_sha256':pins,'old_cache_or_result_reuse_allowed':False,'projection':None}
    if EXECUTION.exists() and read(EXECUTION)!=plan:raise RuntimeError('Do not overwrite a different frozen formal plan')
    dump(EXECUTION,plan);return {'status':plan['status'],'execution_sha256':sha(EXECUTION)}
def check_frozen():
    if not EXECUTION.is_file():raise PermissionError('Root must explicitly freeze completed authority before actual work')
    plan=read(EXECUTION);inv,reg,tasks=inventory();pin_check(plan['source_sha256']);pin_check(plan['development_witness_sha256'])
    if (plan['status']!='frozen_new_unit_formal_before_any_fit' or plan['cohort']!=COHORT or plan['tasks']!=tasks or plan['methods']!=methods() or plan['baseline_methods']!=BASELINES or plan['Pcat']!=PCAT
        or plan['required_rows']!=ROW_COUNT or plan['registration_sha256']!=sha(REGISTRATION) or plan['environment']!=environment() or plan['old_cache_or_result_reuse_allowed'] or plan['projection'] is not None):raise RuntimeError('Original formal frozen task/unit/method contract changed')
    chosen=read(SELECTION)
    if (plan['selection_sha256']!=sha(SELECTION) or plan['selected']!=chosen['selected'] or plan['operator']['source']+'::predict'!=chosen['operator_entrypoint'] or plan['operator']['fixed_kwargs']!=chosen['operator_fixed_kwargs']):raise RuntimeError('Formal plan cannot substitute a selected operator or kwargs')
    return plan
def setup(plan):
    schema,view=source_setup();identity=codec.protocol_identity(view,unit_protocol_id=read(REGISTRATION)['unit_protocol_id'],study_registration_sha256=sha(REGISTRATION))
    if identity!=plan['unit_identity']:raise RuntimeError('Formal source/canonical/factor/study identity differs')
    return schema,view
def evaluation_for(schema,task):
    with np.load(resolve(task['mask_path']),allow_pickle=False) as z:test=z['test' if COHORT=='primary' else 'evaluation'].copy();fixed=z['train'].copy()
    if codec.array_sha(test)!=task['test_array_sha256_typed'] or codec.array_sha(fixed)!=task['fixed_array_sha256_typed'] or sha(resolve(task['mask_path']))!=task['mask_file_sha256']:raise RuntimeError('Original formal Boolean mask changed')
    e=unit.canonical_split(schema,test,fit_mask=fixed);safe=unit.canonical_sanitize(e);return e,safe
def callbacks():return {'projection':None,'fold_factory':unit.canonical_split,'sanitizer':unit.canonical_sanitize,'signature_fn':guard.view_signature}
@contextmanager
def legacy_folds():
    global _FOLD_ACTIVE
    with _FOLD_LOCK:
        if _FOLD_ACTIVE:raise RuntimeError('Nested legacy fold context rejected')
        old=models.fold_bundle;_FOLD_ACTIVE=True;models.fold_bundle=lambda b,m:unit.canonical_split(b.schema,b.test_mask,fit_mask=m)
        try:yield
        finally:models.fold_bundle=old;_FOLD_ACTIVE=False
def source_identity(plan,task,safe):return {'cohort':COHORT,'stem':task['stem'],'protocol':task['protocol'],'seed':task['seed'],'model_seed':task['model_seed'],'test_sha256':task['test_array_sha256_typed'],'fixed_sha256':task['fixed_array_sha256_typed'],'model_input_signature':guard.view_signature(safe),'formal_execution_sha256':sha(EXECUTION),'unit_identity':plan['unit_identity']}
def folder_for(task,method):return OUT/'splits'/task['stem']/'states'/slug(method)
def envelope(view,plan,task,safe,payload_sha,method):
    identity=source_identity(plan,task,safe);receipt={'status':'complete','new_canonical_execution':True,'old_fitted_cache_reused':False,'unit_identity':plan['unit_identity'],'execution_id':COHORT+'::'+task['stem']+'::'+method,'source_sha256':plan['source_sha256'],'formal_identity':identity}
    return codec.make_cache_envelope(view,unit_protocol_id=read(REGISTRATION)['unit_protocol_id'],study_registration_sha256=sha(REGISTRATION),payload_sha256=payload_sha,fresh_execution_receipt=receipt)
def save_state(plan,task,safe,view,method,raw,unc,logs,trace,ledger):
    dev.validate_prediction(raw,unc,safe.fixed_mask.shape);folder=folder_for(task,method);folder.mkdir(parents=True,exist_ok=True);suite_core.save_trace(folder/'payload',{'raw':raw,'uncertainty':unc,'logs':logs,'trace':trace})
    loaded=dev.load_trace(folder/'payload');payload=dev.trace_signature(loaded)
    if not np.array_equal(loaded['raw'],raw) or not np.array_equal(loaded['uncertainty'],unc):raise RuntimeError('Raw/U serialization changed')
    if method==OURS:
        validate_selected_cache(plan,safe,loaded['trace'],original=trace)
        second=dev.load_trace(folder/'payload')
        if dev.trace_signature(second)!=payload:raise RuntimeError('Second final-state readback changed arrays or semantic state')
        validate_selected_cache(plan,safe,second['trace'],original=loaded['trace'])
        ledger=dict(ledger,final_state_independent_readbacks=2,canonical_fitted_cache_typed_commitment_verified=True)
    dump(folder/'record.json',{'status':'complete','method':method,'identity':source_identity(plan,task,safe),'payload_signature':payload,'envelope':envelope(view,plan,task,safe,payload,method),'ledger':ledger,'artifact_sha256':artifacts(folder)})
def load_state(plan,task,safe,view,method):
    folder=folder_for(task,method);record=read(folder/'record.json')
    if record['status']!='complete' or record['method']!=method or record['identity']!=source_identity(plan,task,safe):raise RuntimeError('Wrong cohort/study/mask/seed fitted state refused')
    pin_check(record['artifact_sha256']);state=dev.load_trace(folder/'payload');sig=dev.trace_signature(state)
    codec.validate_cache_envelope(record['envelope'],view,unit_protocol_id=read(REGISTRATION)['unit_protocol_id'],study_registration_sha256=sha(REGISTRATION),payload_sha256=sig)
    if sig!=record['payload_signature'] or record['envelope']['fresh_execution_receipt']['formal_identity']!=record['identity']:raise RuntimeError('Formal state envelope changed')
    if method==OURS:validate_selected_cache(plan,safe,state['trace'])
    dev.validate_prediction(state['raw'],state['uncertainty'],safe.fixed_mask.shape);return state,record
def begin(task,method):
    folder=folder_for(task,method);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'started.json').exists():raise RuntimeError('Incomplete started formal state needs review; no quiet refit/retry')
    space_gate();dump(folder/'started.json',{'formal_execution_sha256':sha(EXECUTION),'method':method,'stem':task['stem']})
def selected_predict(plan,safe,seed,*,workdir):
    serialization_contract();m=load(SERIALIZATION_SOURCE,'_formal_stable_cache_fit');configure()
    return m.predict_selected(safe,seed,operator_source=resolve(plan['operator']['source']),operator_fixed_kwargs=plan['operator']['fixed_kwargs'],callbacks=callbacks(),workdir=workdir)

def validate_selected_cache(plan,safe,trace,original=None):
    m=load(SERIALIZATION_SOURCE,'_formal_saved_cache_validation');cache=trace['fitted_cache'];needs5=plan['selected'] in m.NEEDS5
    if original is not None and m.pooled._cache_signature(original['fitted_cache'])!=m.pooled._cache_signature(cache):raise RuntimeError('Outer state serialization changed the canonical fitted-cache typed commitment')
    return m.validate_saved_cache(safe,cache,callbacks(),needs5)
def certify_shared(plan,task,safe,trace,method):
    """Only exact original raw heads of this newly fitted task are shareable."""
    cache=trace['fitted_cache'];head=SHARED[method]
    if cache['seed']!=task['model_seed'] or cache['model_input_signature']!=guard.view_signature(safe) or cache['outer_transforms']!=safe.transforms.to_dict('records') or len(cache['metas'])!=2:raise RuntimeError('Original full-bank input/config mismatch')
    full=cache['full'];core=full['core_trace']
    if core['seed']!=task['model_seed'] or core['variant']!='full':raise RuntimeError('Full core was not original frozen method')
    # Original frozen source graph fixes Median k/MF budgets; ExtraTrees records
    # its exact preset/target set. A failed certificate must not silently share.
    corepins={str(k).replace('\\','/'):v for k,v in core['source_hashes'].items()}
    for path in ['code/supplemental_20261030/models.py','code/supplemental_20261030/common.py','code/run_experiment.py']:
        if corepins.get(path)!=sha(resolve(path)):raise RuntimeError('Shared raw head algorithm/source certificate incomplete')
    pin_check(corepins)
    if method=='MissForest' and not np.array_equal(full['raw'][head],core['components']['raw_mf']):raise RuntimeError('MF raw state differs from original core')
    if method=='ExtraTrees':
        meta=full['metadata']['tree_bank']['experts']['extratrees'];tree=load(ROOT/'code/model_improvement_20261202/tree_experts.py','_formal_original_tree_config')
        if (meta['mode']!='extratrees' or meta['module_sha256']!=sha(ROOT/'code/model_improvement_20261202/tree_experts.py') or meta['cache_hit']
            or meta['seed']!=task['model_seed'] or meta['config']!=tree.frozen_config('extratrees') or meta['target_columns']!=np.flatnonzero(np.array(['::' not in f and f not in safe.data.binary_features for f in safe.data.features])).tolist()):raise RuntimeError('ET algorithm/seed/preset/targets/cache mismatch')
    return full['raw'][head].copy(),full['uncertainty'][head].copy(),{'same_fresh_full_raw_head':head,'same_algorithm_source_and_seed_verified':True,'new_baseline_fit_calls':0,'formal_chain':'raw_then_final_native'}
def fitbank(stems=None,shards=1,shard_index=0):
    plan=check_frozen();wanted=dev.requested(plan['tasks'],stems,shards,shard_index);schema,view=setup(plan)
    for task in plan['tasks']:
        if task['stem'] not in wanted:continue
        _,safe=evaluation_for(schema,task);sig=guard.view_signature(safe)
        if not (folder_for(task,OURS)/'record.json').is_file():
            begin(task,OURS)
            with threadpool_limits(limits=1):raw,unc,logs,trace=selected_predict(plan,safe,task['model_seed'],workdir=folder_for(task,OURS)/'serialization')
            cache=trace['fitted_cache'];n=1+len(cache['metas'])+len(cache.get('coverage_metas',[]))
            expected=8 if plan['selected'] in ['coverage_typed_consensus','coverage_stable_bagged_consensus','role_shared_consensus','role_granularity_stable_consensus','transported_coverage_consensus','redescending_consensus'] else 3
            if n!=expected or guard.view_signature(safe)!=sig:raise RuntimeError('Selected fresh fit count/input differs')
            save_state(plan,task,safe,view,OURS,raw,unc,logs,trace,{'fresh_bank_batches':n,'old_bank_reused':False,'source':'unique selected predict','bank_batches_are_not_single_estimator_fits':True})
        selected,_=load_state(plan,task,safe,view,OURS)
        for method in [m for m in BASELINES if m not in NEURAL]:
            if (folder_for(task,method)/'record.json').is_file():load_state(plan,task,safe,view,method);continue
            begin(task,method)
            if method in SHARED:raw,unc,proof=certify_shared(plan,task,safe,selected['trace'],method);logs=[proof];trace=proof;ledger=proof
            else:
                with threadpool_limits(limits=1),legacy_folds():raw,unc,logs=models.predict(safe,method,task['model_seed'])
                trace={'method':method,'fresh_original_CPU_method':True};ledger={'fresh_baseline_calls':1,'old_result_reused':False}
            if guard.view_signature(safe)!=sig:raise RuntimeError('CPU method changed model input')
            save_state(plan,task,safe,view,method,raw,unc,logs,trace,ledger)
        gc.collect()
    return {'status':'requested_fresh_CPU_states_complete','cohort':COHORT,'tasks':sorted(wanted),'neural_methods_still_required':[m for m in BASELINES if m in NEURAL]}
def neural(stems=None,shards=1,shard_index=0,device='auto'):
    plan=check_frozen();wanted=dev.requested(plan['tasks'],stems,shards,shard_index);schema,view=setup(plan);inv,_,_=inventory()
    for task in plan['tasks']:
        if task['stem'] not in wanted:continue
        _,safe=evaluation_for(schema,task)
        for method in [m for m in BASELINES if m in NEURAL]:
            if (folder_for(task,method)/'record.json').is_file():load_state(plan,task,safe,view,method);continue
            begin(task,method);m=adapter(method);authority_data={'status':'frozen_units_formal_execution','unit_identity':plan['unit_identity'],'formal_execution_sha256':sha(EXECUTION),'study_registration_sha256':sha(REGISTRATION),
                'task':{'cohort':COHORT,'stem':task['stem'],'protocol':task['protocol'],'seed':task['seed'],'model_seed':task['model_seed'],'test_sha256':task['test_array_sha256_typed'],'fixed_sha256':task['fixed_array_sha256_typed']},'model_input_signature':guard.view_signature(safe),'method':method,'implementation_budget':budget(inv,method)}
            raw,unc,logs=m.predict(safe,task['model_seed'],workdir=OUT/'splits'/task['stem']/'neural'/slug(method),device=device,authority=authority_data);configure()
            if guard.view_signature(safe)!=authority_data['model_input_signature']:raise RuntimeError('Official adapter changed safe input')
            save_state(plan,task,safe,view,method,raw,unc,logs,{'method':method,'fresh_official_adapter':True}, {'fresh_adapter_calls':1,'public_fixed_weights_only':method.startswith('Tab'),'old_city_fit_reused':False})
    return {'status':'requested_neural_states_complete','tasks':sorted(wanted)}
def encoded_audit(evaluation,canonical):
    pcat=load(ROOT/'code/model_revision_20261203_round2/encoded_projection.py','_formal_encoded_auditor');records=[];violations=reviews=0
    for name,columns in pcat.groups(evaluation).items():
        valid=(all(evaluation.data.features[j] in evaluation.data.binary_features and evaluation.data.features[j] in evaluation.data.percent_features for j in columns)
            and not evaluation.transforms.iloc[columns].log1p.any() and evaluation.transforms.iloc[columns].percent_divisor.eq(1).all())
        if not valid:records.append({'source':name,'status':'review_encoding_or_units'});continue
        for row in range(len(canonical)):
            keep=evaluation.fixed_mask[row,columns];known=evaluation.original_values[row,columns][keep]
            if not np.isin(known,[0.,1.]).all() or known.sum()>1.:reviews+=1;continue
            values=canonical[row,columns];bad=bool((values < -pcat.TOL).any() or (values>1+pcat.TOL).any() or values.sum()>1+pcat.TOL);violations+=bad
            records.append({'source':name,'row_index':row,'lawful_fixed':True,'violates_free_subsimplex':bad})
    return {'encoded_violating_source_rows':int(violations),'fixed_source_rows_for_review':int(reviews),'sum_equals_one_required':False,'fixed_values_repaired':False,'rows':records}
def deliver(evaluation,view,raw,path):
    space_gate(32*2**20);output=unit.source_delivery(evaluation,view,raw,path);a=output['native_accounting'];a.to_csv(path.with_suffix('.accounting.csv'),index=False,float_format='%.17g')
    if ((a.feasible)&(a.status!='pass')).any():raise RuntimeError('Delivered native closure failed')
    typed=encoded_audit(evaluation,output['canonical_delivered']);dump(path.with_suffix('.encoded.json'),typed)
    return {**output['canonical_metrics'],'source_CSV':rel(path),'source_CSV_sha256':sha(path),'source_codec_signature':view.codec_signature,'fixed_source_exact':output['all_fixed_source_values_byte_exact'],'failed_feasible_groups':0,'feasible_groups':int(a.feasible.sum()),'infeasible_groups':int((~a.feasible).sum()),'encoded_violating_source_rows':typed['encoded_violating_source_rows']}
def score(stems=None,shards=1,shard_index=0):
    plan=check_frozen();wanted=dev.requested(plan['tasks'],stems,shards,shard_index);schema,view=setup(plan)
    pcat=load(ROOT/'code/model_revision_20261203_round2/encoded_projection.py','_formal_original_Pcat')
    for task in plan['tasks']:
        if task['stem'] not in wanted:continue
        evaluation,safe=evaluation_for(schema,task);folder=OUT/'splits'/task['stem']/'delivery';folder.mkdir(parents=True,exist_ok=True)
        # Close before writing an incomplete comparison: every baseline is required.
        states={m:load_state(plan,task,safe,view,m) for m in BASELINES+[OURS]};rows=[]
        for method in BASELINES+[OURS]:
            state,receipt=states[method];path=folder/(slug(method)+'.csv');metric=deliver(evaluation,view,state['raw'],path)
            rows.append({'cohort':COHORT,'protocol':task['protocol'],'seed':task['seed'],'method':method,'role':'unique_final_Ours' if method==OURS else 'independent_comparator',**metric,'state_record_sha256':sha(folder_for(task,method)/'record.json')})
        for label,parent in PCAT.items():
            parentrow=next(r for r in rows if r['method']==parent);canonical=codec.read_source_csv(resolve(parentrow['source_CSV']),view,evaluation.fixed_mask)
            normalized=unit.canonical_normalize(canonical,evaluation.transforms);corrected,diagnostic=pcat.project(safe,normalized)
            path=folder/(slug(label)+'.csv');metric=deliver(evaluation,view,corrected,path);suite_core.save_trace(folder/(slug(label)+'_trace'),{'raw':corrected,'parent':parent,'parent_CSV_sha256':parentrow['source_CSV_sha256'],'correction':diagnostic})
            rows.append({'cohort':COHORT,'protocol':task['protocol'],'seed':task['seed'],'method':label,'role':'postprocessing_component_control','parent_method':parent,'parent_CSV_sha256':parentrow['source_CSV_sha256'],'parent_model_retrained':False,**metric})
        dump(folder/'record.json',{'status':'complete','identity':source_identity(plan,task,safe),'results':rows,'required_methods':methods(),'artifact_sha256':artifacts(folder),'new_fits_during_score':0})
    return {'status':'requested_complete_comparisons_delivered','tasks':sorted(wanted)}
def collect():
    plan=check_frozen();schema,view=setup(plan);rows=[]
    for task in plan['tasks']:
        evaluation,safe=evaluation_for(schema,task);folder=OUT/'splits'/task['stem']/'delivery';record=read(folder/'record.json')
        if record['status']!='complete' or record['identity']!=source_identity(plan,task,safe) or set(r['method'] for r in record['results'])!=set(methods()) or len(record['results'])!=len(methods()):raise RuntimeError('Incomplete/wrong formal comparison')
        pin_check(record['artifact_sha256'])
        for row in record['results']:
            if row['cohort']!=COHORT or row['protocol']!=task['protocol'] or row['seed']!=task['seed'] or sha(resolve(row['source_CSV']))!=row['source_CSV_sha256']:raise RuntimeError('Formal row/source identity changed')
            canonical=codec.read_source_csv(resolve(row['source_CSV']),view,evaluation.fixed_mask);prediction=unit.canonical_normalize(canonical,evaluation.transforms);continuous=np.array(['::' not in f and f not in safe.data.binary_features for f in safe.data.features],bool)
            for prefix,target in [('all',evaluation.test_mask),('continuous',evaluation.test_mask&continuous[None,:])]:
                e=(prediction-evaluation.truth_norm)[target];values=[float(np.abs(e).mean()),float(np.sqrt(np.mean(e*e)))]
                if not np.isfinite(values).all() or row[prefix+'_cells']!=int(target.sum()) or any(abs(row[prefix+'_'+m]-v)>1e-12 for m,v in zip(['nmae','nrmse'],values)):raise RuntimeError('Formal sourceCSV metric replay mismatch')
            if row['method'] in PCAT:
                parent=next(r for r in record['results'] if r['method']==PCAT[row['method']]);pcat=load(ROOT/'code/model_revision_20261203_round2/encoded_projection.py','_formal_verify_Pcat');base=codec.read_source_csv(resolve(parent['source_CSV']),view,evaluation.fixed_mask);raw,_=pcat.project(safe,unit.canonical_normalize(base,evaluation.transforms))
            else:raw=load_state(plan,task,safe,view,row['method'])[0]['raw']
            final,_=common.fixed_projection(evaluation,raw);physical=common.to_physical(evaluation,final);expected=codec.source_values(physical,view,evaluation.fixed_mask)
            actual=pd.read_csv(resolve(row['source_CSV']),float_precision='round_trip',dtype=np.float64).to_numpy(float)
            if expected.shape!=actual.shape or expected.dtype!=actual.dtype or expected.tobytes()!=actual.tobytes():raise RuntimeError('Formal raw/native/source typed readback differs')
            accounting=common.audit_physical(evaluation,canonical)
            if ((accounting.feasible)&(accounting.status!='pass')).any():raise RuntimeError('Formal readback closure fails')
            typed=encoded_audit(evaluation,canonical)
            if typed!=read(resolve(row['source_CSV']).with_suffix('.encoded.json')) or typed['encoded_violating_source_rows']!=row['encoded_violating_source_rows']:raise RuntimeError('Encoded audit readback differs')
            rows.append(row)
    frame=pd.DataFrame(rows)
    if len(frame)!=ROW_COUNT or frame.duplicated(['protocol','seed','method']).any() or set(frame.method)!=set(methods()):raise RuntimeError('Full fresh formal Cartesian comparison required')
    return plan,frame
def verify():
    plan,frame=collect();frame.to_csv(OUT/'by_seed.csv',index=False,float_format='%.17g');aggregate=[]
    for (protocol,method),group in frame.groupby(['protocol','method'],sort=False):
        expected={t['seed'] for t in plan['tasks'] if t['protocol']==protocol}
        if set(group.seed)!=expected or len(group)!=len(expected):raise RuntimeError('Incomplete paired original-seed aggregation')
        row={'protocol':protocol,'method':method,'n_seeds':len(group)}
        for metric in METRICS:row[metric+'_mean']=float(group[metric].mean());row[metric+'_sd']=float(group[metric].std(ddof=1))
        aggregate.append(row)
    pd.DataFrame(aggregate).to_csv(OUT/'aggregate.csv',index=False,float_format='%.17g')
    dump(OUT/'verification.json',{'status':'passed','cohort':COHORT,'tasks_verified':TASK_COUNT,'method_rows_verified':ROW_COUNT,'selected':plan['selected'],'execution_plan_sha256':sha(EXECUTION),'unit_identity':plan['unit_identity'],'source_sha256':plan['source_sha256'],'by_seed_sha256':sha(OUT/'by_seed.csv'),'aggregate_sha256':sha(OUT/'aggregate.csv'),'old_fits_or_results_reused':False,'independent_numeric_audit_still_required':True})
    return {'status':'passed','tasks':TASK_COUNT,'rows':len(frame)}
def main():
    p=argparse.ArgumentParser(description=__doc__);a=p.add_mutually_exclusive_group(required=True)
    for n in ['prepare','freeze','fitbank','neural','score','verify']:a.add_argument('--'+n,action='store_true')
    p.add_argument('--stems',nargs='+');p.add_argument('--shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--device',default='auto');args=p.parse_args()
    if not (args.fitbank or args.neural or args.score) and (args.stems or args.shards!=1 or args.shard_index):p.error('Filters only for fitbank/neural/score')
    if args.prepare:r=prepare()
    elif args.freeze:r=freeze()
    elif args.fitbank:r=fitbank(args.stems,args.shards,args.shard_index)
    elif args.neural:r=neural(args.stems,args.shards,args.shard_index,args.device)
    elif args.score:r=score(args.stems,args.shards,args.shard_index)
    else:r=verify()
    print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
