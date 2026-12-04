"""Zero-fit Pcat controls and source-delivered CDF extraction for new references.

Default work is metadata preparation. Actual processing requires a separate
frozen plan after all80 primary parent records are complete. No estimator API is
called, and no parent/active/publication data file is rewritten.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,re,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/comparator_validity_20261204/primary_pcat'
FIG=ROOT/'els-cas-templates/editorial/comparator_validity_20261204/figure_work/source_data'
FROZEN=OUT/'processing_execution.json'
RUNNER=HERE/'reference_runner.py'
ENCODED=ROOT/'code/model_revision_20261203_round2/encoded_projection.py'
OLD=ROOT/'els-cas-templates/reproducibility/effect_figure'
METHODS=['Reference-MissForest','Reference-SoftImpute-r18','Reference-SoftImpute-r30','Reference-IterativeExtraTrees']
FIG_METHODS=['Ours','Reference-MissForest','Reference-SoftImpute-r30','Reference-IterativeExtraTrees']
METRICS=['all_nmae','all_nrmse','continuous_nmae','continuous_nrmse']
for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER']:os.environ[k]=str(OUT/'tmp')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def object_sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def pcat_id(method):return 'Pcat('+method+')'
def dump(p,x):
    p=Path(p).resolve()
    if not (p.is_relative_to(OUT) or p.is_relative_to(FIG)):raise PermissionError('Processing output outside new namespaces')
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def provider():
    r=load('_reference_postprocessing_readonly',RUNNER)
    if r.METHODS!=METHODS:raise RuntimeError('Registered reference method IDs differ')
    return r
def static_pins(r):
    files=[Path(__file__),RUNNER,ENCODED,r.FROZEN,OLD/'materials_manifest.json',OLD/'qa/independent_data_check.json',OLD/'source_data/per_run_metrics.csv',OLD/'source_data/by_seed_coverage.csv',OLD/'source_data/coverage_summary.csv']
    return {rel(p):sha(p) for p in files}
def check_pins(pins):
    for p,h in pins.items():
        q=(ROOT/p).resolve()
        if not q.is_relative_to(ROOT) or sha(q)!=h:raise RuntimeError('Committed input changed: '+p)
def parents(r,plan,full=False):
    tasks=[t for t in plan['tasks'] if r.cohort_of(t)=='primary']
    if len(tasks)!=20:raise RuntimeError('Exact20 primary tasks required')
    out=[]
    for t in tasks:
        for m in METHODS:
            folder=r.folder(t,m);p=folder/'record.json';row={'stem':t['stem'],'method':m,'record':rel(p),'complete':False}
            if p.exists():
                d=read(p);row['complete']=d.get('status')=='complete'
                if row['complete']:
                    if full:r.check_record(t,m,folder,d)
                    row.update(record_sha256=sha(p),source_CSV=d['export']['source_CSV'],source_CSV_sha256=d['export']['source_CSV_sha256'])
            out.append(row)
    return tasks,out
def old_figure_contract():
    proof=read(OLD/'qa/independent_data_check.json');extract=read(OLD/'source_data/extraction_verification.json')
    for d in [proof,extract]:
        if d.get('status')!='passed' or not d.get('checks') or not all(x['passed'] for x in d['checks']):raise RuntimeError('Original Ours/Median figure evidence not passed')
    metrics=pd.read_csv(OLD/'source_data/per_run_metrics.csv',float_precision='round_trip')
    frame=metrics[metrics.method.eq('Ours')].copy()
    if len(frame)!=20 or frame.duplicated(['protocol','seed','method']).any():raise RuntimeError('Exactly20 original final Ours sources required')
    return frame
def prepare():
    r=provider();plan=r.checked();_,inventory=parents(r,plan);old_figure_contract()
    result={'status':'metadata_ready_waiting_all80_parents_and_root_processing_authorization','required_parent_rows':80,'complete_parent_rows':sum(x['complete'] for x in inventory),
      'new_Pcat_rows':80,'new_Pcat_aggregate_rows':8,'figure_runs':80,'figure_curve_points_per_run':201,'new_estimator_fits':0,
      'methods':METHODS,'Pcat_IDs':[pcat_id(m) for m in METHODS],'figure_methods':FIG_METHODS,'source_sha256':static_pins(r),'parents':inventory,
      'algorithm':'parent delivered source -> canonical normalize -> frozen encoded Pcat -> original native Pi -> new source17g CSV -> readback metrics',
      'no_old_reference_curves':'Only old final Ours sources are admitted; Median and old MissForest/SoftImpute curves are excluded. All three comparator curves use new reference parents.'}
    dump(OUT/'preparation.json',result);return result
def freeze():
    r=provider();plan=r.checked();tasks,inventory=parents(r,plan,True);old_figure_contract()
    if not all(x['complete'] for x in inventory):raise RuntimeError('Wait for all4×20 complete parent records; no partial processing')
    d={'status':'frozen_zero_fit_processing_before_projection_or_CDF','reference_frozen_sha256':sha(r.FROZEN),'tasks':tasks,'parents':inventory,'source_sha256':static_pins(r),
       'new_estimator_fits':0,'Pcat_IDs':[pcat_id(m) for m in METHODS],'figure_methods':FIG_METHODS,'tolerances':[i/100 for i in range(201)]}
    if FROZEN.exists() and read(FROZEN)!=d:raise RuntimeError('Do not overwrite another processing plan')
    dump(FROZEN,d);return {'status':d['status'],'sha256':sha(FROZEN)}
def checked():
    d=read(FROZEN);r=provider();p=r.checked()
    if d['status']!='frozen_zero_fit_processing_before_projection_or_CDF' or d['new_estimator_fits']!=0 or sha(r.FROZEN)!=d['reference_frozen_sha256'] or static_pins(r)!=d['source_sha256']:raise RuntimeError('Processing/source authority changed')
    if d['Pcat_IDs']!=[pcat_id(m) for m in METHODS] or d['figure_methods']!=FIG_METHODS or d['tolerances']!=[i/100 for i in range(201)]:raise RuntimeError('Processing IDs/figure registry/tolerances changed')
    check_pins(d['source_sha256']);tasks,inventory=parents(r,p,True)
    if tasks!=d['tasks'] or inventory!=d['parents']:raise RuntimeError('Parent input registry changed')
    return d,r
def artifacts(folder):return {rel(p):sha(p) for p in folder.iterdir() if p.is_file() and p.name!='record.json'}
def control_folder(t,m):return OUT/'splits'/t['stem']/('Pcat_'+m.replace('-','_'))
def validate_record(record,folder,authority,parent):
    if record['status']!='complete' or record['processing_execution_sha256']!=authority or record['parent']!=parent or record['new_estimator_fits']!=0 or record['artifact_sha256']!=artifacts(folder):raise RuntimeError('Derived control cache identity/artifact changed')
    if record['method']!=pcat_id(parent['method']) or record['identity']!=read(ROOT/parent['record'])['identity'] or record['result']['method']!=record['method'] or record['result']['parent_method']!=parent['method'] or record['result']['source_CSV']!=rel(folder/'source.csv'):raise RuntimeError('Derived control method/task/output binding differs')
def run_pcat():
    d,r=checked();f,solver=r.runtime();schema,view=f.source_setup();pcat=r.load('_new_reference_frozen_Pcat',ENCODED);rows=[]
    index={(x['stem'],x['method']):x for x in d['parents']}
    for t in d['tasks']:
        e,safe=r.evaluation(f,schema,t);wanted=r.identity(f,t,safe);signature=f.guard.view_signature(safe)
        for m in METHODS:
            parent=index[(t['stem'],m)];folder=control_folder(t,m);folder.mkdir(parents=True,exist_ok=True);record=folder/'record.json'
            if record.exists():
                old=read(record);validate_record(old,folder,sha(FROZEN),parent);rows.append(old['result']);continue
            if (folder/'started.json').exists():raise RuntimeError('Incomplete processing retained; no quiet retry')
            dump(folder/'started.json',{'processing_execution_sha256':sha(FROZEN),'parent':parent,'identity':wanted})
            original=read(ROOT/parent['record'])
            if original['identity']!=wanted:raise RuntimeError('Parent fit-only safe identity mismatch')
            canonical=f.codec.read_source_csv(ROOT/parent['source_CSV'],view,e.fixed_mask)
            normalized=f.unit.canonical_normalize(canonical,e.transforms)
            raw,diag=pcat.project(safe,normalized.copy())
            if f.guard.view_signature(safe)!=signature:raise RuntimeError('Pcat changed its safe input')
            np.savez_compressed(folder/'raw_state.npz',raw=raw,parent_delivered_normalized=normalized)
            np.savez_compressed(folder/'masks.npz',test=e.test_mask,fixed=e.fixed_mask)
            dump(folder/'processing_trace.json',{'parent_method':m,'parent_source_CSV_sha256':parent['source_CSV_sha256'],'categorical_projection':diag,'parent_model_retrained':False})
            dump(folder/'transforms.json',e.transforms.to_dict('records'))
            scores,export=r.delivered(f,solver,e,view,raw,folder)
            if not export['fixed_source_exact']:raise RuntimeError('Derived source output changed fixed bytes')
            result={'cohort':'primary','protocol':t['protocol'],'seed':t['seed'],'model_seed':t['model_seed'],'method':pcat_id(m),
                    'role':'matched_processing_control','parent_method':m,**scores,**export}
            receipt={'status':'complete','identity':wanted,'method':pcat_id(m),'parent':parent,'processing_execution_sha256':sha(FROZEN),
                     'new_estimator_fits':0,'native_rule':'unchanged original Pi plus committed residual-only numerical recovery','result':result,'artifact_sha256':artifacts(folder)}
            dump(record,receipt);rows.append(result)
    if len(rows)!=80:raise RuntimeError('All80 processing rows required')
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'by_seed.csv',index=False,float_format='%.17g')
    agg=frame.groupby(['protocol','method'],sort=False)[METRICS].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(OUT/'aggregate.csv',index=False,float_format='%.17g')
    dump(OUT/'completion.json',{'status':'complete','processing_execution_sha256':sha(FROZEN),'rows':80,'aggregate_rows':8,'new_estimator_fits':0,
         'by_seed_sha256':sha(OUT/'by_seed.csv'),'aggregate_sha256':sha(OUT/'aggregate.csv'),'records':{rel(control_folder(t,m)/'record.json'):sha(control_folder(t,m)/'record.json') for t in d['tasks'] for m in METHODS},
         'scope':'Producer processing/readback only; independent numeric verification remains separate.'})
    return {'status':'complete','rows':80,'new_estimator_fits':0}
def ecdf(error,tolerances):
    a=np.abs(np.asarray(error,dtype=float))
    if not a.size or not np.isfinite(a).all():raise RuntimeError('Empty/nonfinite target pool')
    return np.searchsorted(np.sort(a),tolerances,side='right')/a.size
def extract_cdf():
    d,r=checked();f,_=r.runtime();schema,view=f.source_setup();old=old_figure_contract();old_index={(x.protocol,int(x.seed),x.method):x for x in old.itertuples(index=False)}
    old_curves=pd.read_csv(OLD/'source_data/by_seed_coverage.csv',float_precision='round_trip');tols=np.arange(201,dtype=float)/100
    parents={(x['stem'],x['method']):x for x in d['parents']};coverage=[];all_coverage=[];metrics=[];provenance=[]
    for t in d['tasks']:
        e,safe=r.evaluation(f,schema,t);continuous=np.array(['::' not in name and name not in e.data.binary_features for name in e.data.features],bool)
        if continuous.sum()!=115:raise RuntimeError('Continuous registry changed')
        truth=f.unit.canonical_normalize(e.original_values,e.transforms);transforms=e.transforms.to_dict('records')
        for m in FIG_METHODS:
            if m=='Ours':
                prior=old_index[(t['protocol'],t['seed'],m)];source=ROOT/prior.source_CSV;source_sha=prior.source_CSV_sha256
                if object_sha(transforms)!=prior.saved_preprocessing_signature:raise RuntimeError('Retained curve own-fit transforms changed')
                origin={'kind':'independently_reextracted_verified_final_Ours','prior_figure_data_proof':rel(OLD/'qa/independent_data_check.json'),'prior_figure_data_proof_sha256':sha(OLD/'qa/independent_data_check.json')}
                expected={'continuous_nmae':prior.nmae,'continuous_nrmse':prior.nrmse}
            else:
                parent=parents[(t['stem'],m)];rec=read(ROOT/parent['record']);source=ROOT/parent['source_CSV'];source_sha=parent['source_CSV_sha256']
                if rec['identity']!=r.identity(f,t,safe) or read(ROOT/rec['transforms'])!=transforms:raise RuntimeError('New reference own-fit coordinates changed')
                origin={'kind':'new_reference_parent','record':parent['record'],'record_sha256':parent['record_sha256']};expected=rec['metrics']
            if sha(source)!=source_sha:raise RuntimeError('Figure input source changed')
            canonical=f.codec.read_source_csv(source,view,e.fixed_mask);prediction=f.unit.canonical_normalize(canonical,e.transforms)
            row={'protocol':t['protocol'],'seed':t['seed'],'model_seed':t['model_seed'],'method':m,'source_CSV':rel(source),'source_CSV_sha256':sha(source)}
            for subset,mask,out in [('all',e.test_mask,all_coverage),('continuous',e.test_mask&continuous[None,:],coverage)]:
                error=(prediction-truth)[mask];curve=ecdf(error,tols);mae=float(np.abs(error).mean());rms=float(np.sqrt(np.mean(error**2)))
                for k,v in [(subset+'_nmae',mae),(subset+'_nrmse',rms)]:
                    if k in expected and abs(float(expected[k])-v)>1e-10:raise RuntimeError('CDF source metric differs from parent: '+m+' '+k)
                row.update({subset+'_cells':int(mask.sum()),subset+'_nmae':mae,subset+'_nrmse':rms,subset+'_targets_above_2':int((np.abs(error)>2).sum())})
                for x,y in zip(tols,curve):out.append({'protocol':t['protocol'],'seed':t['seed'],'method':m,'tolerance':float(x),'coverage':float(y),'target_cells':int(mask.sum()),'subset':subset})
                if subset=='continuous' and m=='Ours':
                    previous=old_curves[(old_curves.protocol==t['protocol'])&(old_curves.seed==t['seed'])&(old_curves.method==m)].sort_values('tolerance')
                    if len(previous)!=201 or not np.array_equal(previous.tolerance.to_numpy(),tols) or not np.array_equal(previous.coverage.to_numpy(),curve):raise RuntimeError('Retained final Ours201-point curve changed')
            metrics.append(row);provenance.append({'protocol':t['protocol'],'seed':t['seed'],'method':m,**origin,'source_CSV':rel(source),'source_CSV_sha256':source_sha,'own_fit_transform_signature':object_sha(transforms),'test_array_sha256_typed':t['test_array_sha256_typed']})
    FIG.mkdir(parents=True,exist_ok=True)
    if len(metrics)!=80 or len(coverage)!=80*201 or len(all_coverage)!=80*201:raise RuntimeError('All80 curves required')
    for rows,base in [(coverage,''),(all_coverage,'all_target_')]:
        frame=pd.DataFrame(rows);frame.to_csv(FIG/(base+'by_seed_coverage.csv'),index=False,float_format='%.17g')
        summary=frame.groupby(['protocol','method','tolerance'],sort=False).coverage.agg(mean_coverage='mean',sd_coverage='std',n_seeds='count').reset_index()
        if len(summary)!=8*201 or not summary.n_seeds.eq(10).all():raise RuntimeError('Equal ten-seed curve mean required')
        summary.to_csv(FIG/(base+'coverage_summary.csv'),index=False,float_format='%.17g')
    pd.DataFrame(metrics).to_csv(FIG/'per_run_metrics.csv',index=False,float_format='%.17g')
    at=pd.DataFrame(coverage);half=at[at.tolerance==.5].groupby(['protocol','method'],sort=False).coverage.agg(['mean','std']).reset_index()
    analysis=[]
    for protocol in half.protocol.unique():
        a=half[half.protocol==protocol];o=float(a[a.method=='Ours']['mean'].iloc[0])
        analysis.append({'protocol':protocol,'tolerance':.5,'Ours_mean_coverage':o,'comparator_gaps_percentage_points':{x.method:100*(o-float(x.mean)) for x in a.itertuples(index=False) if x.method!='Ours'}})
    dump(FIG/'analysis_at_0_5.json',analysis);dump(FIG/'provenance.json',{'processing_execution_sha256':sha(FROZEN),'runs':provenance,'source_sha256':d['source_sha256'],'no_old_MissForest_SoftImpute_or_Median_curve_reused':True,'new_estimator_fits':0,'native_projection_during_CDF':False})
    dump(FIG/'extraction_verification.json',{'status':'passed','checks':[{'name':n,'passed':True} for n in ['exact80_final_sources','same_fit_only_masks_units_transforms','full115_continuous_registry','201_points0_to2','all_tail_errors_retained_in_denominator','ten_equal_weight_seeds_and_sample_SD','Ours_curves_exact_previous_verified_values','new_reference_metrics_match_own_parent','no_old_proxy_reference_curve_or_new_fit_or_plot']],
      'source_sha256':d['source_sha256'],'generated_sha256':{rel(p):sha(p) for p in FIG.iterdir() if p.is_file() and p.name!='extraction_verification.json'},
      'scope':'Producer source/CDF extraction checks; new-reference scientific numeric review is independent and separate.'})
    return {'status':'passed','runs':80,'points_per_curve':201,'new_estimator_fits':0,'plots_generated':False}
def self_test():
    checks=[]
    def add(n,x):checks.append({'name':n,'passed':bool(x)})
    t=np.arange(201)/100;errors=np.array([0.,.5,.5,1.,3.])
    c=ecdf(errors,t);add('ties_included_right_closed',c[50]==.6);add('tail_denominator_not_filtered',c[-1]==.8);add('origin_zero_error_retained',c[0]==.2)
    add('full201_points_monotone_finite',len(c)==201 and np.isfinite(c).all() and (np.diff(c)>=0).all())
    source=np.array([[94.6,0.],[10.,20.]]);factor=np.array([[100.,1.],[1.,1.]]);can=source/factor;add('source_factor_divisor_roundtrip',np.array_equal(can*factor,source) and can[0,0]==.946)
    a=np.array([[.2,.3],[.6,.9]]);mean=a.mean(0);sd=a.std(0,ddof=1);add('seed_mean_not_pooled_by_target_count',np.allclose(mean,[.4,.6]) and np.allclose(sd,[np.sqrt(.08),np.sqrt(.18)]))
    add('new_curve_keys_distinct_from_old_proxy_keys',not {'MissForest','SoftImpute-rank30'}&set(FIG_METHODS))
    text=Path(__file__).read_text(encoding='utf-8');add('no_estimator_fit_or_predict_call',not re.search(r'(?m)^\s*(?:.*=)?\s*(?:r\.adapter\.predict|adapter\.predict|.*\.fit\()',text))
    from types import SimpleNamespace as NS
    r=provider();pcat=load('_postprocessing_invented_Pcat',ENCODED)
    features=['category::A','category::B','amount','source_percent']
    truth=np.array([[1.,0.,-0.,.3],[0.,0.,.7,2.],[0.,1.,3.,.5]])
    fixed=np.array([[True,False,True,False],[False,False,False,True],[True,False,True,False]])
    centre=np.array([.2,.3,0.,0.]);scale=np.array([.4,.5,1.,1.])
    norms=(truth-centre)/scale
    transforms=pd.DataFrame([{'feature':n,'centre':centre[j],'scale':scale[j],'log1p':False,'percent_divisor':1.} for j,n in enumerate(features)])
    data=NS(features=features,binary_features=set(features[:2]),percent_features=set(features[:2]),feature_mean=centre,feature_scale=scale,model_values=np.where(fixed,norms,np.nan))
    e=NS(data=data,transforms=transforms,fixed_mask=fixed,test_mask=~fixed,original_values=truth)
    safe=NS(data=data,transforms=transforms,fixed_mask=fixed,original_values=np.where(fixed,truth,np.nan))
    physical=np.array([[1.,.8,-0.,.6],[-.2,-.1,.9,2.],[0.,.7,3.,.2]])
    raw=(physical-centre)/scale;projected,diag=pcat.project(safe,raw)
    add('actual_frozen_Pcat_reserves_new_known_capacity',projected[0,1]*scale[1]+centre[1]==0.)
    add('all_zero_nonexhaustive_category_remains_legal',np.allclose(projected[1,:2]*scale[:2]+centre[:2],[0.,0.]))
    add('Pcat_continuous_values_and_fixed_encoded_bytes_unchanged',projected[:,2:].tobytes()==raw[:,2:].tobytes() and projected[fixed&np.array([True,True,False,False])[None,:]].tobytes()==norms[fixed&np.array([True,True,False,False])[None,:]].tobytes())
    factors=np.ones_like(truth);factors[0,3]=100.;view=NS(features=features,raw_original_values=truth*factors)
    def normalize(x,t):
        return (np.asarray(x)-t.centre.to_numpy())/t.scale.to_numpy()
    def native(bundle,x):
        result=x.copy();result[bundle.fixed_mask]=norms[bundle.fixed_mask];return result,{}
    def to_physical(bundle,x):return x*scale+centre
    def source_values(x,v,m):
        result=x*factors;result[m]=v.raw_original_values[m];return result
    def read_source(p,v,m):
        result=pd.read_csv(p,float_precision='round_trip').to_numpy(float)
        if result[m].tobytes()!=v.raw_original_values[m].tobytes():raise RuntimeError('Invented fixed bytes changed')
        return result/factors
    class Recovery:
        def __init__(self,*args):self.events=[]
        def __enter__(self):return self
        def __exit__(self,*args):return False
    f=NS(common=NS(fixed_projection=native,to_physical=to_physical,audit_physical=lambda *args:pd.DataFrame([{'feasible':True,'status':'pass'}])),
         codec=NS(source_values=source_values,read_source_csv=read_source),unit=NS(canonical_normalize=normalize),encoded_audit=lambda *args:{'encoded_violating_source_rows':0})
    folder=OUT/'synthetic_io';folder.mkdir(parents=True,exist_ok=True)
    parent_folder=folder/'parent';derived_folder=folder/'derived';parent_folder.mkdir(exist_ok=True);derived_folder.mkdir(exist_ok=True)
    before,_=r.delivered(f,NS(NativeResidualRecovery=Recovery),e,view,raw,parent_folder)
    after,export=r.delivered(f,NS(NativeResidualRecovery=Recovery),e,view,projected,derived_folder)
    actual=read_source(derived_folder/'source.csv',view,fixed)
    add('actual_reference_delivery_IO_preserves_signed_zero_source_fixed',export['fixed_source_exact'] and actual[fixed].tobytes()==truth[fixed].tobytes())
    add('source_factor100_readback_and_metrics_are_recomputed',np.isfinite(list(after.values())).all() and after['all_nmae']!=before['all_nmae'])
    add('registered_Pcat_IDs_use_parentheses_not_dash_alias',all(pcat_id(m)=='Pcat('+m+')' for m in METHODS))
    assert all(x['passed'] for x in checks)
    d={'status':'passed','scope':'Invented mathematical/identity plus actual frozen Pcat/reference-delivery IO tests. Native accounting and codec fixture are synthetic; no actual parent prediction/metric/schema, runtime() or estimator called.','checks':checks,'script_sha256':sha(__file__)}
    dump(OUT/'implementation_preflight.json',d);return {'status':'passed','checks':len(checks)}
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','self-test','freeze','run-pcat','extract-cdf']:g.add_argument('--'+name,action='store_true')
    a=p.parse_args();out=self_test() if a.self_test else prepare() if a.prepare else freeze() if a.freeze else run_pcat() if a.run_pcat else extract_cdf()
    compact={k:v for k,v in out.items() if k not in ['parents','source_sha256']};print(json.dumps(compact,ensure_ascii=False,default=str),flush=True)
if __name__=='__main__':main()
