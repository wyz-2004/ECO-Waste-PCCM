"""Production IO Cartesian/resume negative tests; invented arrays, no real fits."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];SOURCE=Path(__file__).with_name('reference_runner.py')
s=importlib.util.spec_from_file_location('_reference_IO_test',SOURCE);r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r);np,pd=r.np,r.pd
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    checks=[]
    def check(name,ok,detail=None):
        checks.append({'name':name,'passed':bool(ok),'detail':detail})
        if not ok:raise AssertionError(name)
    def reject(name,fn):
        try:fn()
        except (RuntimeError,ValueError,KeyError):check(name,True);return
        raise AssertionError(name)
    actual=r.tasks_contract();check('exact_parent_metadata_20plus30_200Cartesian',len(actual['tasks'])==50 and len(actual['methods'])==4)
    f_real,solver=r.runtime();check('real_frozen_runtime_entrypoint_imports',f_real.guard is not None and callable(solver.NativeResidualRecovery))
    jobs=[(t['cohort'],t['stem'],m) for t in actual['tasks'] for m in r.METHODS];parts=[set(jobs[i::8]) for i in range(8)]
    check('8shards_exact_complete_disjoint200',len(set.union(*parts))==200 and sum(map(len,parts))==200)
    original_checked=r.checked;oldOUT=r.OUT;r.OUT=oldOUT/'synthetic_io'/('run_'+str(time.time_ns()));r.OUT.mkdir(parents=True);r.FROZEN=r.OUT/'frozen_fixture.json';r.dump(r.FROZEN,{'status':'invented200IO'});frozen={'tasks':actual['tasks'],'methods':r.METHODS,'source_sha256':{}};r.checked=lambda:frozen
    fixed=np.array([[True,False],[False,True],[True,False]],bool);test=~fixed;truth=np.array([[-0.,.2],[.3,.4],[.5,.6]],float);factor=np.array([[1.,100.]]*3)
    transforms=pd.DataFrame([{'feature':'x','log1p':False,'percent_divisor':1.,'centre':0.,'scale':1.},{'feature':'y','log1p':False,'percent_divisor':1.,'centre':0.,'scale':1.}])
    e=SimpleNamespace(data=SimpleNamespace(features=['x','y'],binary_features=set()),original_values=truth,transforms=transforms,fixed_mask=fixed,test_mask=test)
    safe=SimpleNamespace(data=SimpleNamespace(model_values=np.where(fixed,truth,np.nan)),fixed_mask=fixed)
    view=SimpleNamespace(features=('x','y'),raw_original_values=truth*factor)
    def source_values(p,v,m):
        a=p*factor;a[m]=v.raw_original_values[m];return a
    def read_csv(p,v,m):
        a=pd.read_csv(p,float_precision='round_trip').to_numpy(float)
        if a[m].tobytes()!=v.raw_original_values[m].tobytes():raise ValueError('fixture fixed source mismatch')
        return a/factor
    common=SimpleNamespace(fixed_projection=lambda e,p:(np.clip(p,0,1),{}),to_physical=lambda e,p:p.copy(),audit_physical=lambda e,p:pd.DataFrame([{'feasible':True,'status':'pass'}]))
    codec=SimpleNamespace(source_values=source_values,read_source_csv=read_csv,protocol_identity=lambda *a,**k:{'fixture':True})
    unit=SimpleNamespace(canonical_normalize=lambda a,t:a)
    f=SimpleNamespace(source_setup=lambda:(object(),view),guard=SimpleNamespace(view_signature=lambda s:'invented-safe-signature'),common=common,codec=codec,unit=unit,encoded_audit=lambda *a:{'encoded_violating_source_rows':0})
    class Context:
        def __init__(self,*a):self.events=[]
        def __enter__(self):return self
        def __exit__(self,*a):pass
    r.runtime=lambda:(f,SimpleNamespace(NativeResidualRecovery=Context));r.evaluation=lambda *a:(e,safe)
    calls=[]
    def predict(s,m,seed):
        calls.append((m,seed));p=np.where(fixed,truth,.25);return p,np.ones_like(p),{'fit_elapsed_seconds':0.,'invented_IO_fixture_not_a_real_fit':True}
    r.adapter.predict=predict
    r.run('all',1,0);check('whole200raw_source_records_actual_IO',len(calls)==200 and len(list(r.OUT.glob('*_standard/splits/*/*/record.json')))==200)
    verified=r.verify();check('primary80_cross120_complete_summary_IO',verified['status']=='passed' and len(pd.read_csv(r.OUT/'primary_standard/by_seed.csv'))==80 and len(pd.read_csv(r.OUT/'cross_standard/by_seed.csv'))==120)
    check('50times4RawU_saved',len(list(r.OUT.glob('*_standard/splits/*/*/raw_state.npz')))==200)
    check('source17g_signedzero_fixedbyte',all(r.read(p)['export']['fixed_source_exact'] for p in r.OUT.glob('*_standard/splits/*/*/record.json')))
    before=len(calls);r.run('all',1,0);check('all200_resume_no_quiet_refit',len(calls)==before)
    t=actual['tasks'][0];m=r.METHODS[0];directory=r.folder(t,m);record=directory/'record.json';saved=record.read_bytes();data=r.read(record);data['identity']['model_seed']+=1;r.dump(record,data)
    reject('wrong_modelseed_record_rejected',lambda:r.run('all',8,0));record.write_bytes(saved)
    raw=directory/'raw_state.npz';rawbytes=raw.read_bytes();raw.write_bytes(rawbytes[:-1]+bytes([rawbytes[-1]^1]));reject('raw_state_byte_tamper_rejected',lambda:r.run('all',8,0));raw.write_bytes(rawbytes)
    record.unlink();receipt=directory/'fit_receipt.json';receiptbytes=receipt.read_bytes();receipt.unlink()
    reject('interrupted_fit_no_commit_no_refit',lambda:r.run('all',8,0));check('negative_gates_add_no_fit',len(calls)==before);receipt.write_bytes(receiptbytes);record.write_bytes(saved)
    original=r.read(record);record.unlink();r.run('all',8,0);check('committed_raw_resume_native_only_no_refit',len(calls)==before and r.read(record)['metrics']==original['metrics'])
    check('previous_parent_results_untouched',r.sha(r.path(actual['parent_authorities']['primary']['path']))==actual['parent_authorities']['primary']['sha256'] and r.sha(r.path(actual['parent_authorities']['cross']['path']))==actual['parent_authorities']['cross']['sha256'])
    bad=r.read(record);bad['raw_state']=r.rel(r.folder(actual['tasks'][1],m)/'raw_state.npz');r.dump(record,bad);reject('cross_task_artifact_path_rejected_by_verify',r.verify);record.write_bytes(saved)
    for missing in ['raw_state.npz','source.csv','transforms.json']:
        artifact=directory/missing;blob=artifact.read_bytes();artifact.unlink();bad=r.read(record);bad['artifact_sha256'].pop(r.rel(artifact));r.dump(record,bad);reject('missing_mandatory_'+missing,r.verify);artifact.write_bytes(blob);record.write_bytes(saved)
    frozenbytes=r.FROZEN.read_bytes();dependency=r.OUT/'checked_dependency.json';r.dump(dependency,{'fixture':True});expected={r.rel(dependency):sha(dependency)};r.expected_pins=lambda:expected
    good={'status':'frozen_reference_comparison_before_real_fit','tasks':actual['tasks'],'methods':r.METHODS,'required_rows':200,'protocol_sha256':sha(r.PROTOCOL),'source_sha256':expected,'environment':r.environment(),'all_models_fresh':True,'old_prediction_reuse':False,'new_global_parameters_selected':False};r.dump(r.FROZEN,good);check('exact_source_registry_positive',original_checked()['status']==good['status'])
    for key,value in [('source_sha256',{}),('status','wrong'),('all_models_fresh',False),('old_prediction_reuse',True),('new_global_parameters_selected',True)]:
        bad={**good,key:value};r.dump(r.FROZEN,bad);reject('bad_frozen_'+key,original_checked)
    r.FROZEN.write_bytes(frozenbytes)
    proof={'status':'passed','checks':checks,'scope':'Actual producer200-file Cartesian save/export/collect/resume execution on invented3x2 arrays and evaluator/native/model fixture functions. The real frozen runtime import and50parent task/mask metadata are checked. Actual library algorithm/hidden-poison tests are separately certified by adapter28 and independent98; no real response conversion, reference fit or score occurs here.','real_fit_calls':0,'real_score_calls':0,'source_sha256':{str(SOURCE.relative_to(ROOT)).replace('\\','/'):sha(SOURCE),str(Path(__file__).relative_to(ROOT)).replace('\\','/'):sha(__file__),str((oldOUT/'reference_protocol.json').relative_to(ROOT)).replace('\\','/'):sha(oldOUT/'reference_protocol.json')},'invented_IO_case_count':50,'invented_IO_rows':200}
    target=oldOUT/'reference_runner_preflight.json';target.write_text(json.dumps(proof,indent=2)+'\n','utf-8');print(json.dumps({'status':'passed','checks':len(checks),'proof_sha256':sha(target)}))
if __name__=='__main__':main()
