"""Independent fresh reference-comparator extension: primary80 + cross120.

Only the frozen parent masks, fit-only canonical units and final native rule
are reused. Ours/old controls/files are never trained, rewritten or relabelled.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,importlib.metadata,json,os,shutil,sys,time,gc
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'outputs/comparator_validity_20261204';PROTOCOL=OUT/'reference_protocol.json';FROZEN=OUT/'frozen_reference_plan.json'
FORMAL=ROOT/'code/model_revision_20261203_units/formal_runner.py';FORMAL_SHA='46024ab0d0e4e0fe22753175fb6862d40fa867d71371989daf2263f227ec78b4'
SOLVER=ROOT/'code/model_revision_20261203_projection_numerics/solver.py';SOLVER_SHA='29887fb9ac11392cd707384b6f22add5859d114bc7e66913a1f608fb5db5d301'
METHODS=['Reference-MissForest','Reference-SoftImpute-r18','Reference-SoftImpute-r30','Reference-IterativeExtraTrees'];METRICS=['all_nmae','all_nrmse','continuous_nmae','continuous_nrmse']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def path(name):
    p=(ROOT/name).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Path leaves E workspace')
    return p
def dump(p,d):
    p=Path(p).resolve()
    if not p.is_relative_to(OUT):raise ValueError('Write leaves new comparator namespace')
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n','utf-8');q.replace(p)
def configure():
    (OUT/'tmp').mkdir(parents=True,exist_ok=True)
    for key in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER']:os.environ[key]=str(OUT/'tmp')
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
configure();adapter=load('_new_reference_adapters',HERE/'standard_adapters.py');np,pd=adapter.np,adapter.pd
def pins_check(pins):
    for n,h in pins.items():
        if sha(path(n))!=h:raise RuntimeError('Frozen reference dependency changed: '+n)
def cohort_of(task):
    if task['cohort']=='primary':return 'primary'
    if task['cohort']=='cross_mechanism_canonical_masks':return 'cross'
    raise ValueError('Unknown parent cohort')
def tasks_contract():
    p=read(PROTOCOL)
    if p['methods']!=METHODS or p['required_rows']!=200 or len(p['tasks'])!=50:raise RuntimeError('Registered200 cross-product changed')
    for cohort,count in [('primary',20),('cross',30)]:
        parent=p['parent_authorities'][cohort];source=path(parent['path']);old=read(source)
        if sha(source)!=parent['sha256'] or [t for t in p['tasks'] if cohort_of(t)==cohort]!=[{'cohort':cohort,**t} for t in old['tasks']] or len(old['tasks'])!=count:raise RuntimeError('Exact parent task inventory changed')
        verify=read(source.parent/'verification.json')
        if verify['status']!='passed' or verify['tasks_verified']!=count or verify['method_rows_verified']!=(380 if cohort=='primary' else 300):raise RuntimeError('Completed parent verification required')
    if len({(t['cohort'],t['stem']) for t in p['tasks']})!=50:raise RuntimeError('Duplicate case')
    return p
def runtime():
    if sha(FORMAL)!=FORMAL_SHA or sha(SOLVER)!=SOLVER_SHA:raise RuntimeError('Frozen canonical/native provider changed')
    f=load('_reference_readonly_canonical_provider',FORMAL);configure();solver=load('_reference_original_residual_solver',SOLVER)
    return f,solver
def prepare():
    p=tasks_contract();rows=[]
    for t in p['tasks']:
        q=path(t['mask_path'])
        if sha(q)!=t['mask_file_sha256']:raise RuntimeError('Exact parent mask file changed')
        with np.load(q,allow_pickle=False) as z:
            test=z['test' if cohort_of(t)=='primary' else 'test_mask'];fixed=z['train' if cohort_of(t)=='primary' else 'fixed_mask']
        if test.dtype!=bool or fixed.dtype!=bool or test.shape!=(262,231) or fixed.shape!=test.shape or (test&fixed).any():raise RuntimeError('Boolean mask contract differs')
        rows.append({'cohort':t['cohort'],'stem':t['stem'],'model_seed':t['model_seed'],'test_cells':int(test.sum()),'fixed_cells':int(fixed.sum()),'mask_sha256':sha(q)})
    result={'status':'metadata_ready_no_source_conversion_or_fit','tasks':rows,'required_rows':200,'methods':METHODS,'protocol_sha256':sha(PROTOCOL),'E_free_bytes':shutil.disk_usage(ROOT).free,'new_fits':0,'new_scores':0};dump(OUT/'reference_preparation.json',result);return result
def expected_pins():
    p=tasks_contract();pins=adapter.source_hashes()
    for q in [FORMAL,SOLVER,Path(__file__),OUT/'reference_implementation_review.json',OUT/'standard_adapter_preflight.json',OUT/'reference_runner_preflight.json',OUT/'reference_runner_review.json',ROOT/'tools/comparator_validity_20261204/download_manifest.json']:
        pins[rel(q)]=sha(q)
    for t in p['tasks']:pins[t['mask_path']]=t['mask_file_sha256']
    for row in p['parent_authorities'].values():pins[row['path']]=row['sha256']
    for q in [ROOT/'code/model_revision_20261203_units/protocol.py',ROOT/'code/model_revision_20261203_units/codec.py',ROOT/'code/model_revision_20261203_units/development_runner.py',ROOT/'code/model_revision_20261203/protocol_guard.py',ROOT/'code/supplemental_20261030/common.py',ROOT/'code/ecowaste_core.py']:
        pins[rel(q)]=sha(q)
    return pins
def environment():return {'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','pandas']}}
def freeze():
    prepare();proof=read(OUT/'reference_implementation_review.json');smoke=read(OUT/'standard_adapter_preflight.json');runner=read(OUT/'reference_runner_preflight.json');peer=read(OUT/'reference_runner_review.json')
    for d in [proof,smoke,runner,peer]:
        if d['status']!='passed' or not d.get('checks') or not all(x['passed'] for x in d['checks']):raise PermissionError('Complete implementation/runtime certificates required')
        pins_check(d['source_sha256'])
    if runner['source_sha256'].get(rel(Path(__file__)))!=sha(__file__):raise RuntimeError('Current runner not certified')
    p=tasks_contract();pins=expected_pins()
    result={'status':'frozen_reference_comparison_before_real_fit','methods':METHODS,'tasks':p['tasks'],'required_rows':200,'source_sha256':pins,'protocol_sha256':sha(PROTOCOL),'environment':environment(),'all_models_fresh':True,'old_prediction_reuse':False,'native_rule':'raw -> frozen native Pi; original residual-only Decimal recovery at original objective/tolerance, recorded per run','new_global_parameters_selected':False}
    if FROZEN.exists() and read(FROZEN)!=result:raise RuntimeError('Do not overwrite another frozen reference plan')
    dump(FROZEN,result);return {'status':result['status'],'sha256':sha(FROZEN)}
def checked():
    d=read(FROZEN);p=tasks_contract()
    if d['status']!='frozen_reference_comparison_before_real_fit' or d['all_models_fresh'] is not True or d['old_prediction_reuse'] is not False or d['new_global_parameters_selected'] is not False or d['source_sha256']!=expected_pins() or d['environment']!=environment():raise RuntimeError('Frozen reference status/freshness/source registry changed')
    pins_check(d['source_sha256'])
    if d['tasks']!=p['tasks'] or d['methods']!=METHODS or d['required_rows']!=200 or d['protocol_sha256']!=sha(PROTOCOL):raise RuntimeError('Frozen reference task/method policy changed')
    return d
def evaluation(f,schema,t):
    with np.load(path(t['mask_path']),allow_pickle=False) as z:
            test=z['test' if cohort_of(t)=='primary' else 'test_mask'].copy();fixed=z['train' if cohort_of(t)=='primary' else 'fixed_mask'].copy()
    if f.codec.array_sha(test)!=t['test_array_sha256_typed'] or f.codec.array_sha(fixed)!=t['fixed_array_sha256_typed']:raise RuntimeError('Typed mask commitment differs')
    e=f.unit.canonical_split(schema,test,fit_mask=fixed);safe=f.unit.canonical_sanitize(e);f.guard.assert_sanitized(safe)
    return e,safe
def folder(t,m):return OUT/(cohort_of(t)+'_standard')/'splits'/t['stem']/m.replace('-','_')
def static_identity(t):return {'cohort':cohort_of(t),'parent_cohort':t['cohort'],'stem':t['stem'],'protocol':t['protocol'],'seed':t['seed'],'model_seed':t['model_seed'],'mask_path':t['mask_path'],'test_array_sha256_typed':t['test_array_sha256_typed'],'fixed_array_sha256_typed':t['fixed_array_sha256_typed'],'reference_frozen_sha256':sha(FROZEN)}
def identity(f,t,safe):return static_identity(t)|{'safe_signature':f.guard.view_signature(safe)}
def check_record(t,m,directory,record,wanted=None):
    ident=record['identity'];static={k:v for k,v in ident.items() if k!='safe_signature'}
    if record['status']!='complete' or record['method']!=m or static!=static_identity(t) or (wanted is not None and ident!=wanted):raise RuntimeError('Reference record task/seed/mask/frozen identity changed')
    expected={'raw_state':'raw_state.npz','fit_receipt':'fit_receipt.json','transforms':'transforms.json'}
    if any(record[k]!=rel(directory/v) for k,v in expected.items()) or record['export']['source_CSV']!=rel(directory/'source.csv'):raise RuntimeError('Reference artifact points outside its exact task folder')
    actual={rel(p):sha(p) for p in directory.iterdir() if p.is_file() and p.name!='record.json'}
    required={'started.json','raw_state.npz','fit_receipt.json','masks.npz','transforms.json','unit_identity.json','source.csv','native_accounting.csv','encoded_audit.json','projection_recovery.json'}
    if {Path(n).name for n in actual}!=required:raise RuntimeError('Reference run is missing a mandatory artifact or contains an uncommitted artifact')
    if record['artifact_sha256']!=actual:raise RuntimeError('Reference artifact registry incomplete or changed')
    receipt=read(directory/'fit_receipt.json')
    if receipt['identity']!=ident or receipt['method']!=m or receipt['status']!='fresh_fit_committed' or receipt['new_estimator_fit'] is not True or receipt['old_result_reused'] is not False:raise RuntimeError('Reference fit receipt/identity changed')
    if receipt['raw_state_sha256']!=sha(directory/'raw_state.npz') or record['export']['source_CSV_sha256']!=sha(directory/'source.csv'):raise RuntimeError('Raw/source commitment differs from recorded artifact')
    with np.load(directory/'raw_state.npz',allow_pickle=False) as z:raw=z['raw'];unc=z['uncertainty']
    if raw.dtype!=np.float64 or unc.dtype!=np.float64 or raw.shape!=tuple(receipt['raw_shape']) or unc.shape!=raw.shape or not np.isfinite(raw).all() or not np.isfinite(unc).all() or (unc<0).any() or adapter.array_sha(raw)!=receipt['raw_sha256'] or adapter.array_sha(unc)!=receipt['uncertainty_sha256']:raise RuntimeError('Completed raw/U typed commitment invalid')
def check_raw_receipt(receipt,wanted,m,safe,rawfile,raw,unc):
    if receipt['identity']!=wanted or receipt['method']!=m or receipt['status']!='fresh_fit_committed' or receipt['new_estimator_fit'] is not True or receipt['old_result_reused'] is not False or sha(rawfile)!=receipt['raw_state_sha256']:raise RuntimeError('Interrupted reference fit commitment changed')
    if raw.shape!=safe.fixed_mask.shape or unc.shape!=raw.shape or receipt['raw_shape']!=list(raw.shape) or not np.isfinite(raw).all() or not np.isfinite(unc).all() or (unc<0).any() or adapter.array_sha(raw)!=receipt['raw_sha256'] or adapter.array_sha(unc)!=receipt['uncertainty_sha256']:raise RuntimeError('Interrupted raw/U shape, typed hash or finite contract changed')
    if raw[safe.fixed_mask].tobytes()!=np.asarray(safe.data.model_values)[safe.fixed_mask].tobytes():raise RuntimeError('Interrupted raw state changed fixed observations')
def output_csv(file,values,columns):
    if not file.resolve().is_relative_to(OUT):raise PermissionError('Reference export leaves own namespace')
    def number(v):return ('-0.0' if np.signbit(v) else '0.0') if v==0 else format(v,'.17g')
    pd.DataFrame(values,columns=columns).to_csv(file,index=False,float_format=number)
def delivered(f,solver,e,view,raw,directory):
    with solver.NativeResidualRecovery(f.common) as recovery:final,diag=f.common.fixed_projection(e,raw)
    physical=f.common.to_physical(e,final);physical[e.fixed_mask]=e.original_values[e.fixed_mask]
    source=f.codec.source_values(physical,view,e.fixed_mask);csv=directory/'source.csv';output_csv(csv,source,view.features)
    canonical=f.codec.read_source_csv(csv,view,e.fixed_mask)
    predicted=f.unit.canonical_normalize(canonical,e.transforms);truth=f.unit.canonical_normalize(e.original_values,e.transforms)
    continuous=np.array(['::' not in name and name not in e.data.binary_features for name in e.data.features]);scores={}
    for prefix,mask in [('all',e.test_mask),('continuous',e.test_mask&continuous[None,:])]:
        error=(predicted-truth)[mask]
        if not len(error) or not np.isfinite(error).all():raise RuntimeError('Nonfinite or empty reference scored targets')
        scores[prefix+'_nmae']=float(np.mean(np.abs(error)));scores[prefix+'_nrmse']=float(np.sqrt(np.mean(error**2)));scores[prefix+'_cells']=int(len(error))
    accounting=f.common.audit_physical(e,canonical)
    if ((accounting.feasible)&(accounting.status!='pass')).any():raise RuntimeError('Reference source-native feasible closure failed')
    accounting.to_csv(directory/'native_accounting.csv',index=False,float_format='%.17g');encoded=f.encoded_audit(e,canonical);dump(directory/'encoded_audit.json',encoded);dump(directory/'projection_recovery.json',{'rule':'original residual-only recovery; original objective, bounds and tolerance unchanged','events':recovery.events})
    return scores,{'source_CSV':rel(csv),'source_CSV_sha256':sha(csv),'fixed_source_exact':source[e.fixed_mask].tobytes()==view.raw_original_values[e.fixed_mask].tobytes(),'native_feasible_failed':int(((accounting.feasible)&(accounting.status!='pass')).sum()),'native_feasible':int(accounting.feasible.sum()),'native_fixed_infeasible':int((~accounting.feasible).sum()),'encoded_violating_source_rows':encoded['encoded_violating_source_rows'],'residual_recoveries':len(recovery.events)}
def run(cohort,shards,index):
    d=checked();f,solver=runtime();schema,view=f.source_setup();configure();jobs=[(t,m) for t in d['tasks'] for m in METHODS if cohort=='all' or cohort_of(t)==cohort]
    if shards<1 or not 0<=index<shards:raise ValueError('Invalid shard')
    jobs=[job for k,job in enumerate(jobs) if k%shards==index]
    for t,m in jobs:
        if shutil.disk_usage(ROOT).free<5*2**30+32*2**20:raise OSError('Retain5GiB on E; never spill to C or delete evidence')
        e,safe=evaluation(f,schema,t);directory=folder(t,m);directory.mkdir(parents=True,exist_ok=True);wanted=identity(f,t,safe)
        record=directory/'record.json';fitfile=directory/'fit_receipt.json';rawfile=directory/'raw_state.npz'
        if record.exists():
            old=read(record)
            check_record(t,m,directory,old,wanted);print('RESUME_COMPLETE',t['cohort'],t['stem'],m,flush=True);continue
        if fitfile.exists():
            receipt=read(fitfile)
            if receipt['identity']!=wanted or receipt['method']!=m or sha(rawfile)!=receipt['raw_state_sha256']:raise RuntimeError('Interrupted raw-state commitment changed')
            with np.load(rawfile,allow_pickle=False) as z:raw=z['raw'].copy();unc=z['uncertainty'].copy()
            check_raw_receipt(receipt,wanted,m,safe,rawfile,raw,unc)
        else:
            if (directory/'started.json').exists():raise RuntimeError('Interrupted fit without committed raw; no quiet refit')
            dump(directory/'started.json',{'identity':wanted,'method':m});sig=f.guard.view_signature(safe);start=time.perf_counter();raw,unc,meta=adapter.predict(safe,m,t['model_seed'])
            if f.guard.view_signature(safe)!=sig:raise RuntimeError('Reference estimator changed safe input')
            np.savez_compressed(rawfile,raw=raw,uncertainty=unc);receipt={'status':'fresh_fit_committed','identity':wanted,'method':m,'fit_elapsed_seconds':time.perf_counter()-start,'implementation':meta,'raw_state_sha256':sha(rawfile),'raw_sha256':adapter.array_sha(raw),'uncertainty_sha256':adapter.array_sha(unc),'raw_shape':list(raw.shape),'new_estimator_fit':True,'old_result_reused':False};dump(fitfile,receipt)
        np.savez_compressed(directory/'masks.npz',test=e.test_mask,fixed=e.fixed_mask);dump(directory/'transforms.json',e.transforms.to_dict('records'));dump(directory/'unit_identity.json',f.codec.protocol_identity(view,unit_protocol_id=read(PROTOCOL)['study_id'],study_registration_sha256=sha(PROTOCOL)))
        scores,export=delivered(f,solver,e,view,raw,directory)
        if not export['fixed_source_exact']:raise RuntimeError('Known source byte changed')
        artifacts={rel(p):sha(p) for p in directory.iterdir() if p.is_file() and p.name!='record.json'}
        dump(record,{'status':'complete','identity':wanted,'method':m,'implementation_role':'reference implementation' if m!='Reference-IterativeExtraTrees' else 'explicit mixed-type iterative ExtraTrees wrapper','metrics':scores,'export':export,'raw_state':rel(rawfile),'fit_receipt':rel(fitfile),'transforms':rel(directory/'transforms.json'),'artifact_sha256':artifacts})
        print('COMPLETED',t['cohort'],t['stem'],m,'fit_seconds',round(receipt['fit_elapsed_seconds'],3),flush=True);del e,safe,raw,unc;gc.collect()
    return {'status':'requested_reference_jobs_complete','jobs':len(jobs)}
def verify():
    d=checked();rows=[]
    for t in d['tasks']:
        for m in METHODS:
            record=folder(t,m)/'record.json';r=read(record)
            check_record(t,m,folder(t,m),r)
            pins_check(r['artifact_sha256']);rows.append({'cohort':cohort_of(t),'protocol':t['protocol'],'seed':t['seed'],'model_seed':t['model_seed'],'method':m,**r['metrics'],**r['export'],'record':rel(record),'record_sha256':sha(record)})
    frame=pd.DataFrame(rows)
    for cohort,count in [('primary',80),('cross',120)]:
        a=frame[frame.cohort==cohort]
        if len(a)!=count or a.duplicated(['protocol','seed','method']).any() or not np.isfinite(a[METRICS].to_numpy()).all():raise RuntimeError('Reference summary incomplete/nonfinite')
        output=OUT/(cohort+'_standard');a.to_csv(output/'by_seed.csv',index=False,float_format='%.17g');aggregate=a.groupby(['protocol','method'],sort=False)[METRICS].agg(['mean','std']);aggregate.columns=['_'.join(x) for x in aggregate.columns];aggregate.reset_index().to_csv(output/'aggregate.csv',index=False,float_format='%.17g')
    result={'status':'passed','cases_verified':50,'new_method_rows_verified':200,'primary_rows':80,'cross_rows':120,'all_methods_fresh':True,'old_results_overwritten':False,'frozen_sha256':sha(FROZEN),'source_sha256':d['source_sha256'],'record_sha256':dict(zip(frame.record,frame.record_sha256)),'by_seed_sha256':{cohort:sha(OUT/(cohort+'_standard')/'by_seed.csv') for cohort in ['primary','cross']},'scope':'Producer completion/bytes/finite checks only; independent source-unit numeric verification is separate.'};dump(OUT/'verification.json',result);return {'status':'passed','rows':200,'verification_sha256':sha(OUT/'verification.json')}
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','freeze','run','verify']:g.add_argument('--'+name,action='store_true')
    p.add_argument('--cohort',choices=['all','primary','cross'],default='all');p.add_argument('--shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0);a=p.parse_args();r=prepare() if a.prepare else freeze() if a.freeze else verify() if a.verify else run(a.cohort,a.shards,a.shard_index);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
