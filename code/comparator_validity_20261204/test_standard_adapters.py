"""Small invented-data API/guard smoke; no outer outcome scoring."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/comparator_validity_20261204';SOURCE=Path(__file__).with_name('standard_adapters.py')
s=importlib.util.spec_from_file_location('_reference_smoke_adapter',SOURCE);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);np,pd=m.np,m.pd
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    checks=[]
    def check(name,ok,detail=None):
        checks.append({'name':name,'passed':bool(ok),'detail':detail})
        if not ok:raise AssertionError(name)
    rng=np.random.default_rng(94011);n,p=64,10;values=rng.normal(size=(n,p));values[:,1]=np.where(rng.random(n)<.4,-2.,3.);values[:,3]=np.where(rng.random(n)<.5,0.,1.)
    mask=rng.random((n,p))<.7;mask[:,9]=False
    context=pd.DataFrame({'region_id':['a','b']*(n//2),'income_id':['x']*n,'income_id_2022':['l','m','h','l']*(n//4)})
    visible=np.where(mask,values,np.nan);before=visible.copy();data=SimpleNamespace(model_values=visible,features=['x0','category::one','x2','flag','x4','x5','x6','x7','x8','empty'],binary_features={'flag'},context=context)
    class Safe:
        fixed_mask=mask
        @property
        def truth_norm(self):raise AssertionError('Hidden truth accessed')
        @property
        def original_values(self):raise AssertionError('Hidden response alias accessed')
    safe=Safe();safe.data=data;results={}
    for method in m.METHODS:
        state=np.random.get_state();raw,u,receipt=m.predict(safe,method,17)
        results[method]={'seconds':receipt['fit_elapsed_seconds'],'iterations':receipt['iterations'],'estimator_fit_calls':receipt.get('estimator_fit_calls'),'tree_fit_count':receipt.get('tree_fit_count'),'auxiliary_columns':receipt['auxiliary_columns']}
        check(method+'_finite_shape',raw.shape==(n,p) and np.isfinite(raw).all() and u.shape==raw.shape)
        check(method+'_fixed_byte_exact',raw[mask].tobytes()==values[mask].tobytes())
        check(method+'_input_unchanged',np.array_equal(visible,before,equal_nan=True))
        now=np.random.get_state();check(method+'_RNG_restored',state[0]==now[0] and np.array_equal(state[1],now[1]) and state[2:]==now[2:])
        check(method+'_same_public_aux_only',receipt['public_context_fields']==m.CONTEXT and receipt['auxiliary_fully_observed'] and not receipt['auxiliary_scored'] and not receipt['outer_truth_accessed'])
        if 'SoftImpute' not in method:
            check(method+'_mixed_categories_and_empty_fallback',set(np.unique(raw[:,1]))<={-2.,3.} and set(np.unique(raw[:,3]))<={0.,1.} and receipt['empty_target_columns']==[9] and np.array_equal(raw[:,9],np.zeros(n)))
            check(method+'_true_sklearn_forests',all(x['estimator'] in (['RandomForestRegressor','RandomForestClassifier'] if method=='Reference-MissForest' else ['ExtraTreesRegressor','ExtraTreesClassifier']) for x in receipt['estimator_fits']))
            check(method+'_auto_compat_per_type',all(x['parameters']['max_features']==('sqrt' if x['categorical'] else 1.0) for x in receipt['estimator_fits']))
        else:check(method+'_official_lambda_rank_no_blend_clip',receipt['shrinkage_value']==receipt['train_only_sigma_max']/50 and receipt['max_rank']==(18 if 'r18' in method else 30) and receipt['no_median_blend'] and receipt['no_prediction_clipping'])
    report={'status':'passed','scope':'Only invented64x10 strict-visible matrix, two categorical targets, three public metadata fields and one all-missing target. No real masks/response conversion, fitting, test loss or selection.','checks':checks,'timing':results,'source_sha256':m.source_hashes()|{str(Path(__file__).relative_to(ROOT)).replace('\\','/'):sha(__file__)},'real_fit_calls':0,'real_score_calls':0}
    path=OUT/'standard_adapter_preflight.json';path.write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps({'status':'passed','checks':len(checks),'timing':results,'proof_sha256':sha(path)}))
if __name__=='__main__':main()
