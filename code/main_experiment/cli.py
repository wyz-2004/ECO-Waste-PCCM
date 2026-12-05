"""Reproduce one registered primary experiment with the frozen manuscript model."""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,importlib.util,json,os,sys,time,traceback
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/adaptive_revision_20261205/main_only'
MODEL='8d36224ce5e995c43a05c5ea57febb9a7f2a58a173df5ca999ed706cc4f91002'
AUTH='69b32447ddf60fa96f03705bac61e7aeb6a5dcb0395278ad5d1157b3a29d7da1'
RAW='e714edabb34808985539a368b30638216326a08ae211898a63f16614374e6fc9'
PROTOCOLS={'individual-cell':'legacy_cells','source-field':'source_grouped'}
METHODS={'Ours':'Full','Median':'Median','MissForest':'Reference-MissForest','SoftImpute-r18':'Reference-SoftImpute-r18','SoftImpute-r30':'Reference-SoftImpute-r30','ExtraTrees':'Reference-IterativeExtraTrees'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def load(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def configure():
 temp=OUT/'tmp';temp.mkdir(parents=True,exist_ok=True)
 for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER','XDG_CACHE_HOME','XDG_CONFIG_HOME','NUMBA_CACHE_DIR','HF_HOME','HF_HUB_CACHE','TORCH_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR']:os.environ[k]=str(temp)
 for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
 os.environ['ECOWASTE_PROJECT_ROOT']=str(ROOT);os.environ['PYTHONDONTWRITEBYTECODE']='1'
 sys.path[:0]=[str(ROOT/p) for p in ['code/main_experiment','code/adaptive_revision_20261205','code/model_revision_20261203_round2','code/model_revision_20261203','code/consensus_suite_20261202','code/supplemental_20261030','code','tools/supplemental_pydeps','tools/ems_figure_pydeps']]
def identity():
 configure();manifest=read(ROOT/'RELEASE_MANIFEST.json')
 if manifest['model_source_sha256']!=MODEL:raise RuntimeError('Wrong primary-release identity')
 for name,item in manifest['files'].items():
  p=(ROOT/name).resolve()
  if not p.is_relative_to(ROOT) or sha(p)!=item['sha256']:raise RuntimeError('Release source or result changed: '+name)
 if sha(ROOT/'code/adaptive_revision_20261205/predictor.py')!=MODEL or sha(ROOT/'outputs/adaptive_revision_20261205/FINAL_PREDICTOR_SELECTION.json')!=AUTH:raise RuntimeError('Frozen identity differs')
 import predictor
 predictor.require_final_selection();return predictor
def runtime():
 predictor=identity();unit=load(ROOT/'code/model_revision_20261203_units/protocol.py','_main_exact_canonical_protocol');solver=load(ROOT/'code/model_revision_20261203_projection_numerics/solver.py','_main_exact_native_residual_recovery')
 import warnings
 warnings.filterwarnings('ignore',category=unit.pd.errors.PerformanceWarning)
 from threadpoolctl import threadpool_limits
 return SimpleNamespace(predictor=predictor,unit=unit,codec=unit.codec,np=unit.np,pd=unit.pd,common=unit.common,guard=unit.guard,solver=solver,threads=threadpool_limits,callbacks={'projection':None,'fold_factory':unit.canonical_split,'sanitizer':unit.canonical_sanitize,'signature_fn':unit.guard.view_signature})
def original_source(rt):
 p=ROOT/'data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx'
 if not p.is_file() or sha(p)!=RAW:raise RuntimeError('Supply the unchanged registered City workbook at data/raw; input is bound to its unit metadata')
 source=rt.common.load_schema();recipe=load(ROOT/'code/main_experiment/local_input_recipe.py','_main_local_input_recipe');doc=recipe.unit_document(rt,source,p);schema,view=rt.unit.canonicalize_schema(source,doc,workbook_sha256=RAW,row_ids=doc['row_ids'])
 if view.codec_signature!='ea6f73b0b790f42dbbb3877d6dc81195fae4cde931514ae777d0d80d0cb1c7a9':raise RuntimeError('Unit signature differs')
 return schema,view
def typed_sha(rt,a):return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+rt.np.ascontiguousarray(a).tobytes()).hexdigest()
def evaluation(rt,schema,task):
 recipe=load(ROOT/'code/main_experiment/local_input_recipe.py','_main_local_mask_recipe');test,fixed=recipe.masks(rt,schema,task)
 if test.dtype!=bool or fixed.dtype!=bool or test.shape!=(262,231) or fixed.shape!=test.shape:raise RuntimeError('Boolean mask dimensions differ')
 observed=rt.np.asarray(schema.observed_mask,bool)
 if (test&~observed).any() or not rt.np.array_equal(fixed,observed&~test):raise RuntimeError('Mask roles overlap or expose missing labels')
 if typed_sha(rt,test)!=task['test_array_sha256_typed'] or typed_sha(rt,fixed)!=task['fixed_array_sha256_typed']:raise RuntimeError('Generated registered typed masks differ')
 e=rt.unit.canonical_split(schema,test,fit_mask=fixed);safe=rt.unit.canonical_sanitize(e);rt.guard.assert_sanitized(safe)
 if rt.guard.view_signature(safe)!=task['model_input_signature']:raise RuntimeError('Exact original fit-only preprocessing signature differs')
 return e,safe
def write_frame(rt,p,values,features):
 def fmt(v):return ('-0.0' if rt.np.signbit(v) else '0.0') if v==0 else format(v,'.17g')
 rt.pd.DataFrame(values,columns=features).to_csv(p,index=False,float_format=fmt)
def dump(p,d):
 p=Path(p).resolve()
 if not p.is_relative_to(OUT):raise PermissionError('Only a new local primary-run output is writable')
 with p.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')
def score(rt,e,canonical):
 # Same delivered-source residual operations and column partition as the study.
 error=rt.unit.canonical_normalize(canonical,e.transforms)-rt.unit.canonical_normalize(e.original_values,e.transforms)
 cont=rt.np.array(['::' not in f and f not in e.data.binary_features for f in e.data.features],bool);scores={}
 for prefix,mask in [('all',e.test_mask),('continuous',e.test_mask&cont[None,:]),('encoded',e.test_mask&~cont[None,:])]:
  r=error[mask]
  if not len(r) or not rt.np.isfinite(r).all():raise RuntimeError('Nonfinite or absent delivered target residuals')
  scores[prefix+'_nmae']=float(rt.np.mean(rt.np.abs(r)));scores[prefix+'_nrmse']=float(rt.np.sqrt(rt.np.mean(r*r)));scores[prefix+'_cells']=int(len(r))
 mask=e.test_mask&~cont[None,:];r=canonical[mask]-e.original_values[mask];scores['encoded_brier']=float(rt.np.mean(r**2));return scores
def run(rt,task,method,run_id):
 schema,view=original_source(rt);e,safe=evaluation(rt,schema,task);folder=OUT/run_id;folder.mkdir(parents=True,exist_ok=False);dump(folder/'started.json',{'stem':task['stem'],'method':method,'model_seed':task['model_seed'],'model_input_signature':task['model_input_signature']});started=time.perf_counter()
 try:
  with rt.threads(limits=1),rt.solver.NativeResidualRecovery(rt.common):
   if method=='Full':
    cache=rt.predictor.fit_cache(safe,task['model_seed'],**rt.callbacks,extension_workdir=folder/'fresh_spectral_candidates')
    raw,u,logs,trace=rt.predictor.apply_cached(safe,cache,'Full',**rt.callbacks,routing_key=task['stem'])
   elif method=='Median':
    import models
    raw,u,logs=models.predict(safe,'Median',task['model_seed'])
   else:
    standard=load(ROOT/'code/comparator_validity_20261204/standard_adapters.py','_main_exact_standard_imputers');raw,u,logs=standard.predict(safe,method,task['model_seed'])
   final,_=rt.common.fixed_projection(e,raw);canonical=rt.common.to_physical(e,final);canonical[e.fixed_mask]=e.original_values[e.fixed_mask]
  source=rt.codec.source_values(canonical,view,e.fixed_mask);write_frame(rt,folder/'source.csv',source,view.features)
  with (folder/'raw_state.npz').open('xb') as f:rt.np.savez_compressed(f,raw=raw,uncertainty=u)
  # Commit predictions before opening held-out residuals for evaluation.
  dump(folder/'prediction_commitment.json',{'status':'prediction_committed_before_outer_score','model_source_sha256':MODEL,'stem':task['stem'],'method':method,'source_CSV_sha256':sha(folder/'source.csv'),'raw_state_sha256':sha(folder/'raw_state.npz'),'model_input_signature':task['model_input_signature']})
  reread=rt.codec.read_source_csv(folder/'source.csv',view,e.fixed_mask);audit=rt.common.audit_physical(e,reread);audit.to_csv(folder/'native_accounting.csv',index=False,float_format='%.17g');scores=score(rt,e,reread)
  fixed_exact=source[e.fixed_mask].tobytes()==view.raw_original_values[e.fixed_mask].tobytes()
  if not fixed_exact or ((audit.feasible)&(audit.status!='pass')).any():raise RuntimeError('Source observations or feasible native accounts changed')
  expected=task['reference_results'][method]
  if sha(folder/'source.csv')!=expected['source_CSV_sha256'] or scores!=expected['metrics']:raise RuntimeError('Current primary reproduction differs from the registered final result')
  result={'status':'complete_primary_reproduction','stem':task['stem'],'protocol':task['protocol'],'method':method,'model_seed':task['model_seed'],'routing_key':task['stem'],'model_input_signature':task['model_input_signature'],'model_source_sha256':MODEL,'authority_sha256':AUTH,'metrics':scores,'source_CSV_sha256':sha(folder/'source.csv'),'source_CSV_byte_equal_registered':True,'metrics_equal_registered':True,'original_fixed_source_bytes_exact':fixed_exact,'fixed_cells':int(e.fixed_mask.sum()),'test_cells':int(e.test_mask.sum()),'native_feasible_groups':int(audit.feasible.sum()),'native_conflict_groups':int((~audit.feasible).sum()),'native_feasible_failures':0,'fresh_candidate_bank_batches':3 if method=='Full' else 0,'old_fitted_cache_reused':False,'local_elapsed_after_preprocessing_seconds':time.perf_counter()-started,'timing_scope':'Local interface timing only; the separate registered resource table supplies supervised process wall/RSS.'}
  dump(folder/'record.json',result);return result
 except BaseException as exc:dump(folder/'failure.json',{'status':'failed_retained_no_automatic_retry','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',nargs='?',choices=['run','preflight','list'],default='run');p.add_argument('--protocol',choices=list(PROTOCOLS),default='individual-cell');p.add_argument('--seed',type=int,default=1043204465);p.add_argument('--method',choices=list(METHODS)+['TabImpute'],default='Ours');p.add_argument('--run-id');a=p.parse_args()
 if a.action=='list':print(json.dumps(read(ROOT/'metadata/main_protocol.json')['tasks'],indent=2));return
 if a.action=='preflight':identity();print(json.dumps({'status':'passed_current_primary_identity','model_source_sha256':MODEL,'model_fit_calls':0}));return
 if a.method=='TabImpute':raise SystemExit('TabImpute uses a separate optional GPU checkpoint environment. See metadata/tabimpute.json for the official pinned checkout, installation and weight path; this minimal entry does not execute it.')
 rt=runtime();tasks=read(ROOT/'metadata/main_protocol.json')['tasks'];task=next((t for t in tasks if t['protocol']==PROTOCOLS[a.protocol] and t['seed']==a.seed),None)
 if task is None:raise ValueError('Choose one of the twenty registered protocol/seed tasks listed by run.py list; no new masks are drawn')
 method=METHODS[a.method];run_id=a.run_id or task['stem']+'_'+method.replace('-','_')
 if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):raise ValueError('Simple unique run id required')
 print(json.dumps(run(rt,task,method,run_id),indent=2))
if __name__=='__main__':main()
