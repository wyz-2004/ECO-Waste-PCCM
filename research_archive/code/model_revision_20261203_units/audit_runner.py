"""Fresh canonical-unit review queues for the one frozen final operator.

The historical acquisition policy, budgets, masks and evaluation functions are
retained. Point predictions, uncertainties, calibration labels and revealed-cell
refits are newly computed; historical predictions are never imported.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
import argparse,ast,copy,gc,hashlib,importlib.util,json,sys,time
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
formal=load(HERE/'formal_runner.py','_queue_canonical_formal_provider')
np,pd,unit,codec,guard,models,suite_core=formal.np,formal.pd,formal.unit,formal.codec,formal.guard,formal.models,formal.suite_core
native=formal.common
OUT=ROOT/'outputs/model_revision_20261203_units/formal/audit';OUT.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'code/consensus_suite_20261202/audit_runner.py'
POLICY=ROOT/'code/supplemental_20261030/audit.py'
OLD_OUTPUT=ROOT/'outputs/consensus_suite_20261202/audit'
legacy=load(POLICY,'_queue_immutable_acquisition_policy')
SEEDS=[11,23,37,53,71];BUDGETS=[0,20,40,60]
QUEUES=['random','uncertainty-only','P-delta','constraint-only','no-evidence','full']
PROTOCOLS=['same_candidate_queue','end_to_end_reveal_refit']
PREFLIGHT=OUT/'implementation_preflight.json';PEER=OUT/'independent_review/runner_peer_review.json'
_SOURCE=None;_CALLS={};_PHASE='run'
def stamp():return datetime.now(timezone.utc).isoformat()
def dump(p,value):
    p=Path(p).resolve()
    if not p.is_relative_to(OUT):raise PermissionError('Queue outputs must stay in their new E namespace')
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=_json),'utf-8');tmp.replace(p)
def _json(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)
def source():
    global _SOURCE
    if _SOURCE is None:_SOURCE=formal.source_setup()
    return _SOURCE
def canonical_schema():return source()[0]
# The inherited driver has an isolated namespace; no original module is patched.
common=SimpleNamespace(base=native.base,load_schema=canonical_schema,split_data=unit.canonical_split,update_known=native.update_known)
def hashes():
    plan=formal.check_frozen();pins=dict(plan['source_sha256']);pins[formal.rel(formal.EXECUTION)]=sha(formal.EXECUTION)
    for p in [Path(__file__),OLD,POLICY,OLD_OUTPUT/'protocol_frozen.json']:
        pins[formal.rel(p)]=sha(p)
    for seed in SEEDS:
        p=OLD_OUTPUT/f'seed_{seed}/masks.npz';pins[formal.rel(p)]=sha(p)
    return pins
def split(schema,seed):
    pool=native.base.make_random_mask(schema,.20,seed+6200)
    eligible=schema.observed_mask&~pool
    reference=eligible&(np.random.default_rng(seed+16200).random(pool.shape)<.10);eligible&=~reference
    calibration=eligible&(np.random.default_rng(seed+16201).random(pool.shape)<.12);train=eligible&~calibration
    with np.load(OLD_OUTPUT/f'seed_{seed}/masks.npz',allow_pickle=False) as z:
        for key,a in [('audit',pool),('reference',reference),('calibration',calibration),('train',train)]:
            if z[key].dtype!=bool or not np.array_equal(z[key],a):raise RuntimeError('Exact original queue role mask changed: '+key)
    return pool,reference,calibration,train
def verify_freeze():
    frozen=formal.read(OUT/'protocol_frozen.json')
    if frozen['source_sha256']!=hashes() or frozen['selected']!=formal.check_frozen()['selected']:raise RuntimeError('Queue source/model authority changed')
    formal.pin_check(frozen['source_sha256']);formal.pin_check(frozen['engineering_sha256']);return frozen
def freeze():
    plan=formal.check_frozen()
    for p in [PREFLIGHT,PEER]:
        proof=formal.read(p)
        if proof['status']!='passed' or proof['source_sha256'].get(formal.rel(Path(__file__)))!=sha(__file__) or not all(c['passed'] for c in proof['checks']):raise PermissionError('Current queue engineering proof required')
        formal.pin_check(proof['source_sha256'])
    engineering={formal.rel(p):sha(p) for p in [PREFLIGHT,PEER]}
    for p in [PREFLIGHT,PEER]:
        proof=formal.read(p)
        if 'script' in proof:
            script=formal.resolve(proof['script'])
            if sha(script)!=proof['script_sha256']:raise RuntimeError('Queue verification script changed')
            engineering[formal.rel(script)]=sha(script)
    result={'status':'frozen_before_new_queue_fits','selected':plan['selected'],'operator':plan['operator'],'seeds':SEEDS,'budgets':BUDGETS,'queues':QUEUES,'protocols':PROTOCOLS,'engineering_sha256':engineering,
        'source_sha256':hashes(),'unit_identity':plan['unit_identity'],'actual_point_calls':95,'independent_IPR_calls':20,'metric_states':260,'reveal_records':3900,
        'point_uncertainty':'Actual selected-operator heuristic U, not historical fixed double-expert formula; uncalibrated.',
        'scale':'Initial imputer-train-only scale retained on reveal; each nested model fold fits permitted visible labels.',
        'calibration':'Calibration labels only for ranker; audit/reference truth excluded from fit and acquisition.',
        'evidence_gate':'Unchanged saved policy: budget>=120 and >1% calibration capture gain; budgets0/20/40/60 cannot activate.',
        'method_names':{'Ours':'one frozen semantic operator','SoftImpute':'independent matched-IPR rank18/shrink.16/epochs32'},
        'old_predictions_or_fitted_states_reused':False,'statistical_scope':'Five-seed descriptive bootstrap, no significance or calibrated-uncertainty claim.'}
    p=OUT/'protocol_frozen.json'
    if p.exists() and formal.read(p)!=result:raise RuntimeError('Existing queue freeze differs')
    dump(p,result);return {'status':result['status'],'sha256':sha(p)}
def fit(bundle,method,seed):
    frozen=verify_freeze();formal.space_gate(256*2**20)
    safe=unit.canonical_sanitize(bundle);signature=guard.view_signature(safe);t=time.monotonic()
    counter=(_PHASE,seed);count=_CALLS.get(counter,0);_CALLS[counter]=count+1
    directory=OUT/'producers'/_PHASE/f'{seed}_{count:02d}_{method}'
    if directory.exists():raise RuntimeError('Previous queue fit attempt retained; explicit recovery needed')
    directory.mkdir(parents=True)
    dump(directory/'started.json',{'seed':seed,'method':method,'model_input_signature':signature,'queue_freeze_sha256':sha(OUT/'protocol_frozen.json')})
    if method=='Ours':
        serializer=load(HERE/'serialization_adapter.py','_queue_certified_serializer')
        with formal.threadpool_limits(limits=1):
            raw,unc,logs,trace=serializer.predict_selected(safe,seed,operator_source=formal.resolve(frozen['operator']['source']),operator_fixed_kwargs=frozen['operator']['fixed_kwargs'],callbacks=formal.callbacks(),workdir=directory/'serialization')
        if trace['fresh_original_bank_batches']!=3 or trace['fresh_Coverage_bank_batches']!=0:raise RuntimeError('Unexpected selected model budget')
    elif method=='SoftImpute':
        with formal.threadpool_limits(limits=1),formal.legacy_folds():raw,unc,logs=models.predict(safe,'SoftImpute',seed)
        trace={'method':'matched-IPR','config':{'rank':18,'shrink':.16,'epochs':32},'independent_imputer':True}
    else:raise ValueError(method)
    if guard.view_signature(safe)!=signature:raise RuntimeError('Queue point fit mutated visible input')
    formal.dev.validate_prediction(raw,unc,safe.fixed_mask.shape)
    projected,diag=native.fixed_projection(bundle,raw)
    return {'raw':raw,'prediction':projected,'unc':unc,'diagnostic':diag,'trace':trace,'logs':logs,'experts':{},'fit_seconds':time.monotonic()-t,
            'input_signature':signature,'producer_path':formal.rel(directory)}
def save_fit(folder,stem,bundle,result):
    f=folder/'fits'/stem;f.mkdir(parents=True,exist_ok=True)
    if (f/'receipt.json').exists():raise RuntimeError('Do not overwrite completed queue fit')
    path=f/'source_completed.csv';delivery=unit.source_delivery(bundle,source()[1],result['raw'],path)
    accounting=delivery['native_accounting']
    if (accounting.feasible&(accounting.status!='pass')).any():raise RuntimeError('Queue native source closure failed')
    canonical=delivery['canonical_delivered'];prediction=unit.canonical_normalize(canonical,bundle.transforms)
    np.savez_compressed(f/'prediction.npz',raw_prediction=result['raw'],projected_prediction=prediction,uncertainty=result['unc'],fixed_mask=bundle.fixed_mask,
        truth_normalized=bundle.truth_norm,preprocessing_centre=bundle.data.feature_mean,preprocessing_scale=bundle.data.feature_scale)
    bundle.transforms.to_csv(f/'preprocessing.csv',index=False,float_format='%.17g');accounting.to_csv(f/'closure.csv',index=False,float_format='%.17g')
    native.cell_flags(bundle,prediction,diagnostics=accounting).to_csv(f/'cell_flags.csv.gz',index=False,float_format='%.17g')
    suite_core.save_trace(f/'model_trace',result['trace']);loaded=formal.dev.load_trace(f/'model_trace')
    if 'fitted_cache' in loaded:
        serializer=load(HERE/'serialization_adapter.py','_queue_final_saved_validator')
        safe=unit.canonical_sanitize(bundle);serializer.validate_saved_cache(safe,loaded['fitted_cache'],formal.callbacks(),False)
        again=formal.dev.load_trace(f/'model_trace')
        if serializer.pooled._cache_signature(loaded['fitted_cache'])!=serializer.pooled._cache_signature(again['fitted_cache']):raise RuntimeError('Queue final bank is not type-stable')
    result['prediction']=prediction
    dump(f/'receipt.json',{'status':'complete','source_csv_sha256':sha(path),'source_fixed_byte_exact':delivery['all_fixed_source_values_byte_exact'],
        'source_codec_signature':source()[1].codec_signature,'model_input_signature':result['input_signature'],'producer_path':result['producer_path'],
        'queue_freeze_sha256':sha(OUT/'protocol_frozen.json'),'fit_seconds':result['fit_seconds'],'actual_heuristic_uncertainty_saved':True,'model_logs':result['logs']})
    return str(f.relative_to(folder)),{str(p.relative_to(folder)):sha(p) for p in f.rglob('*') if p.is_file()}
class _PublicationName(ast.NodeTransformer):
    def visit_Constant(self,node):
        if isinstance(node.value,str) and 'Consensus' in node.value:return ast.copy_location(ast.Constant(node.value.replace('Consensus','Ours')),node)
        return node
def inherit_driver():
    tree=ast.parse(OLD.read_text('utf-8-sig'));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'run_seed','merge'}]
    if {n.name for n in nodes}!={'run_seed','merge'}:raise RuntimeError('Historical queue driver inventory changed')
    transformed=_PublicationName().visit(ast.Module(body=nodes,type_ignores=[]));exec(compile(ast.fix_missing_locations(transformed),str(OLD)+'::canonical_isolated_driver','exec'),globals())
inherit_driver();_run_seed=run_seed
def probe():
    """Real point/queue isolation, with counterfactual labels for QA only."""
    global _PHASE
    frozen=verify_freeze();path=OUT/'isolation_probe.json'
    if path.exists():raise RuntimeError('Isolation probe already attempted; inspect retained evidence')
    schema=canonical_schema();pool,reference,calibration,train=split(schema,SEEDS[0])
    def perturbed(mask,factor,offset):
        clone=copy.deepcopy(schema);values=clone.raw_values.to_numpy(float).copy();values[mask]=values[mask]*factor+offset
        clone.raw_values=pd.DataFrame(values,columns=schema.features)
        # Diagnostic schema is explicitly still in canonical coordinates; it is
        # never a source-unit dataset and is never used as a published result.
        unit._register(clone,unit._identity(schema));return clone
    hidden=pool|reference;changed=perturbed(hidden,1.37,13.7)
    a=unit.canonical_split(schema,pool|reference|calibration,fit_mask=train)
    b=unit.canonical_split(changed,pool|reference|calibration,fit_mask=train)
    _PHASE='isolation_probe'
    pa=fit(a,'Ours',SEEDS[0]+6400);pb=fit(b,'Ours',SEEDS[0]+6400)
    ra=legacy.ranker_fit(a,pa['prediction'],pa['raw'],pa['unc'],train,calibration,SEEDS[0])
    rb=legacy.ranker_fit(b,pb['prediction'],pb['raw'],pb['unc'],train,calibration,SEEDS[0])
    random=np.random.default_rng(SEEDS[0]+16300).random(pool.shape)
    checks=[{'name':'hidden_truth_invariant_'+k,'passed':bool(np.array_equal(pa[k],pb[k]))} for k in ['raw','prediction','unc']]
    for strategy in QUEUES:
        qa,_=legacy.score_queue(a,pa['prediction'],pa['raw'],pa['unc'],train,pool,strategy,ra,random,20)
        qb,_=legacy.score_queue(b,pb['prediction'],pb['raw'],pb['unc'],train,pool,strategy,rb,random,20)
        checks.append({'name':'hidden_truth_invariant_queue_'+strategy,'passed':bool(np.array_equal(qa,qb))})
    continuous=np.array(['::' not in x and x not in schema.binary_features for x in schema.features]);visible=train&continuous[None,:]
    c=unit.canonical_split(perturbed(visible,1.11,.11),pool|reference|calibration,fit_mask=train)
    pc=fit(c,'Ours',SEEDS[0]+6400)
    checks.extend([{'name':'visible_training_changes_prediction','passed':not np.array_equal(pa['prediction'],pc['prediction'])},
        {'name':'hidden_perturb_transform_unchanged','passed':a.transforms.equals(b.transforms)},
        {'name':'frozen_sources_unchanged','passed':frozen['source_sha256']==hashes()}])
    result={'status':'passed' if all(q['passed'] for q in checks) else 'failed','checks':checks,'source_sha256':hashes(),
        'queue_freeze_sha256':sha(OUT/'protocol_frozen.json'),'actual_point_calls':3,'actual_bank_batches':9,'formal_benchmark_scores':0,
        'scope':'Counterfactual audit/reference truth and visible-training perturbation isolation only; no performance metric or candidate selection.'}
    dump(path,result);_PHASE='run'
    if result['status']!='passed':raise AssertionError('Actual point/queue isolation failed')
    return {'status':'passed','checks':len(checks),'actual_bank_batches':9}
def run_seed(seed):
    if seed not in SEEDS:raise ValueError('Original registered queue seed required')
    verify_freeze();proof=formal.read(OUT/'isolation_probe.json')
    if proof['status']!='passed' or proof['source_sha256']!=hashes() or proof['queue_freeze_sha256']!=sha(OUT/'protocol_frozen.json'):raise PermissionError('Current real isolation probe required')
    folder=OUT/f'seed_{seed}'
    if (folder/'started.json').exists() and not (folder/'run_manifest.json').exists():raise RuntimeError('Incomplete queue seed retained; no quiet refit')
    if not (folder/'run_manifest.json').exists():dump(folder/'started.json',{'seed':seed,'queue_freeze_sha256':sha(OUT/'protocol_frozen.json')})
    _run_seed(seed)
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',action='store_true');g.add_argument('--probe',action='store_true');g.add_argument('--merge',action='store_true');g.add_argument('--seeds',nargs='+',type=int)
    a=p.parse_args()
    if a.freeze:print(json.dumps(freeze(),indent=2))
    elif a.probe:print(json.dumps(probe(),indent=2))
    elif a.merge:merge()
    else:
        if len(set(a.seeds))!=len(a.seeds) or any(s not in SEEDS for s in a.seeds):raise ValueError('Original five unique seeds only')
        for seed in a.seeds:run_seed(seed)
if __name__=='__main__':main()
