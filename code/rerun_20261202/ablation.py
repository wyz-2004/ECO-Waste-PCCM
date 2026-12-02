"""Controlled city component ablations of the corrected split-isolated workflow.

Original modules and formal results are read-only. The hooks are process-local,
restored after every prediction, and expose the exact changed factor in logs.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
TMP=ROOT/'tmp/rerun_20261202/ablation'
TMP.mkdir(parents=True,exist_ok=True)
for k in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER','XDG_CACHE_HOME'):
    os.environ[k]=str(TMP)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'tools/supplemental_pydeps'))
sys.path.insert(0,str(ROOT/'code/supplemental_20261030'))
import argparse
import builtins
import copy
import hashlib
import json
import time
from contextlib import contextmanager
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import common
import models
import fields
legacy=models.legacy
base=common.base
OUT=ROOT/'outputs/rerun_20261202/ablation'
SEEDS=[11,23,37,53,71]
VARIANTS={
    'ours_l1':('Full Ours-L1','Unchanged corrected nested-validation robust head.'),
    'no_projection':('w/o joint closure projection','Remove only joint closure projection; preserve identical independent physical bounds, finite fallback and observed-value restoration.'),
    'no_crossfit':('w/o internal cross-fitting','Keep validation cell draws but fit internal candidates on their parent visible set, including those validation cells; final test cells remain excluded. This is deliberate resubstitution calibration.'),
    'unweighted_projection':('Unweighted projection','Replace feature scales by ones in the joint constrained solver only.'),
    'no_softimpute':('w/o SoftImpute expert','Remove SoftImpute from both inner and outer expert banks, constrain its weight to zero and refit remaining mixture weights with renormalized priors. Other experts and folds unchanged.'),
    'uniform_weights':('Uniform expert weights','Use uniform simplex weights in both inner and outer mixture gates, keeping candidates, folds and residual-bias calibration unchanged.'),
    'l2_stack':('Ours-L2 stack','Keep squared-loss stack and validation candidates; fix outer rank-30 blend coefficient alpha to one.'),
    'ours_l2':('Ours-L2','Unchanged corrected squared-loss head with validation-selected rank-30 blend.'),
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths=[Path(__file__),ROOT/'code/ecowaste_core.py',ROOT/'code/run_experiment.py',ROOT/'code/run_longterm_experiment.py',
           ROOT/'code/run_topvenue_method_comparison.py']
    paths += [ROOT/'code/supplemental_20261030'/f for f in ('common.py','models.py','fields.py')]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


@contextmanager
def controls(variant,events):
    """Only process-local hooks; each attribute is restored, including on errors."""
    originals={}
    def replace(obj,name,value):
        originals[(obj,name)]=(hasattr(obj,name),getattr(obj,name,None));setattr(obj,name,value)
    original_validation=models.validation_mask
    original_fold=models.fold_bundle
    original_convex=legacy.convex_weights
    original_robust=legacy.robust_convex_weights
    def validation(bundle,seed,offset,rate,minimum,fallback_rate=None):
        val=original_validation(bundle,seed,offset,rate,minimum,fallback_rate)
        assert not np.any(val & bundle.test_mask)
        actual_fit=bundle.fixed_mask if variant=='no_crossfit' else bundle.fixed_mask & ~val
        events.append(dict(seed=int(seed),offset=int(offset),validation=val.copy(),fit=actual_fit.copy(),
                           heldout_test=bundle.test_mask.copy(),resubstitution=variant=='no_crossfit'))
        return val
    replace(models,'validation_mask',validation)
    if variant=='no_crossfit':
        replace(models,'fold_bundle',lambda bundle,mask:bundle)
    if variant=='uniform_weights':
        def uniform(A,y,prior=None,ridge=.08,**kwargs):
            return np.full(A.shape[1],1./A.shape[1])
        replace(legacy,'convex_weights',uniform);replace(legacy,'robust_convex_weights',uniform)
    if variant=='no_softimpute':
        def remove_weight(solver):
            def fit(A,y,prior=None,ridge=.08,**kwargs):
                # Inner squared gates use .10/.16; outer gates use .08/.12 or .07/.11.
                removed=3 if np.isclose(ridge,.10) or np.isclose(ridge,.16) else 1
                keep=np.arange(A.shape[1])!=removed
                p=np.full(A.shape[1],1/A.shape[1]) if prior is None else np.asarray(prior,float)
                p=p[keep];p=p/p.sum() if p.sum()>0 else np.full(keep.sum(),1/keep.sum())
                w=np.zeros(A.shape[1]);w[keep]=solver(A[:,keep],y,prior=p,ridge=ridge,**kwargs)
                return w
            return fit
        replace(legacy,'convex_weights',remove_weight(original_convex))
        replace(legacy,'robust_convex_weights',remove_weight(original_robust))
        def experts(bundle,seed):
            d,m=bundle.data,bundle.fixed_mask
            return np.stack([models.fast_group_median(d,m),base.weighted_city_knn(d,m,k=14),
                             base.matrix_factorization(d,m,rank=14,epochs=34,seed=seed,use_evidence=False),
                             np.zeros_like(bundle.truth_norm)])
        def candidates(bundle,seed,logs):
            d,m=bundle.data,bundle.fixed_mask
            core,unc=models._group_stack(bundle,seed+13,logs)
            return np.stack([legacy.stat_imputer(d,m,'median'),np.zeros_like(bundle.truth_norm),
                             base.matrix_factorization(d,m,rank=14,epochs=36,seed=seed,use_evidence=False),core]),unc
        replace(models,'_experts',experts);replace(models,'_candidates',candidates)
    if variant=='l2_stack':
        def select_stack(options,*args,**kwargs):
            if isinstance(options,list) and len(options)==8 and all(isinstance(x,tuple) and len(x)==2 for x in options):
                return next(x for x in options if x[1]==1.)
            return builtins.min(options,*args,**kwargs)
        replace(models,'min',select_stack)
    try:yield
    finally:
        for (obj,name),(existed,value) in reversed(list(originals.items())):
            if existed:setattr(obj,name,value)
            else:delattr(obj,name)


def predict_variant(bundle,variant,seed):
    if variant not in VARIANTS:raise ValueError(variant)
    events=[]
    head='Ours-L2' if variant in ('l2_stack','ours_l2') else 'Ours-L1'
    with controls(variant,events):
        raw,unc,logs=models.predict(bundle,head,seed)
    logs.append(dict(stage='ablation_definition',variant=variant,label=VARIANTS[variant][0],definition=VARIANTS[variant][1],
                     final_test_labels_visible=False,model_seed=seed,
                     uncertainty_scope='not evaluated as a separate calibrated endpoint in these completion ablations'))
    if variant=='no_softimpute':
        for row in logs:
            if row.get('stage')=='inner_group_gate':assert row['weights'][3]==0
            if row.get('stage')=='outer_stack':assert row['weights'][1]==0
    if variant=='uniform_weights':
        for row in logs:
            if row.get('stage') in ('inner_group_gate','outer_stack'):assert np.allclose(row['weights'],.25)
    if variant=='l2_stack':assert next(x for x in logs if x.get('stage')=='selection_summary')['selected_alpha']==1
    return raw,unc,logs,events


def project_variant(bundle,raw,variant):
    if variant=='unweighted_projection':
        original=common.bounded_weighted_simplex
        try:
            common.bounded_weighted_simplex=lambda z,scales,total,*args,**kwargs:original(z,np.ones_like(scales),total,*args,**kwargs)
            return common.fixed_projection(bundle,raw)
        finally:common.bounded_weighted_simplex=original
    if variant=='no_projection':
        fixed=bundle.fixed_mask
        physical=common.to_physical(bundle,raw)
        fallback=common.to_physical(bundle,np.zeros_like(raw))
        physical=np.where(np.isfinite(physical),physical,fallback)
        for j,f in enumerate(bundle.data.features):
            if f in bundle.data.percent_features:physical[~fixed[:,j],j]=np.clip(physical[~fixed[:,j],j],0,1)
        for j in np.flatnonzero(bundle.transforms.log1p.to_numpy(bool)):
            physical[~fixed[:,j],j]=np.maximum(physical[~fixed[:,j],j],0)
        physical[fixed]=bundle.physical[fixed]
        norm=common.to_normalized(bundle,physical);norm[fixed]=bundle.truth_norm[fixed]
        return norm,common.audit_physical(bundle,physical)
    return common.fixed_projection(bundle,raw)


def save_events(path,events):
    arrays={}
    metadata=[]
    for i,event in enumerate(events):
        metadata.append({k:v for k,v in event.items() if k not in ('validation','fit','heldout_test')})
        for name in ('validation','fit','heldout_test'):arrays[f'fold_{i}_{name}']=event[name]
    np.savez_compressed(path,**arrays)
    return metadata


def measure(bundle,pred,values,diag):
    rows=fields.evaluate_strata(bundle.truth_norm,pred,bundle.test_mask,bundle.data.features,bundle.data.binary_features)
    allrow=next(x for x in rows if x['stratum']=='all');cont=next(x for x in rows if x['stratum']=='continuous')
    feasible=diag[diag.feasible]
    return dict(nmae=allrow['mae_norm'],nrmse=allrow['rmse_norm'],n_cells=allrow['n_cells'],
                continuous_nmae=cont['mae_norm'],continuous_nrmse=cont['rmse_norm'],continuous_cells=cont['n_cells'],
                continuous_macro_nmae=cont['macro_mae_norm'],continuous_macro_nrmse=cont['macro_rmse_norm'],
                feasible_groups=int(diag.feasible.sum()),infeasible_groups=int((~diag.feasible).sum()),
                feasible_failures=int(((diag.status!='pass')&diag.feasible).sum()),
                max_feasible_closure_error=float(feasible.closure_error.max()),
                mean_feasible_closure_error=float(feasible.closure_error.mean()),
                mean_all_group_closure_error=float(diag.closure_error.mean()),
                max_fixed_change_source_units=float(np.max(np.abs(values[bundle.fixed_mask]-bundle.original_values[bundle.fixed_mask]))))


def run(seeds):
    for name in ('protocol','predictions','workbooks','diagnostics','records','tables','validation'):(OUT/name).mkdir(parents=True,exist_ok=True)
    version=source_hashes();schema=common.load_schema()
    spec=dict(seeds=seeds,protocol='legacy_cells',mask_probability=.20,model_seed_offset=17,variants=VARIANTS,
              truth_clipping=False,split_fitting='common.split_data with nested transforms on permitted fits',
              source_hashes=version,input_sha256=sha(ROOT/'data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx'),
              forced_evidence=dict(status='excluded_from_completion_causal_ablation',reason='Original forced-evidence branch only rescales uncertainty; corrected point predictor remains evidence-neutral. No distinct point-error causal claim is warranted.'),
              old_protocol_difference='Old component script used seed+2200 masks and an extra calibration holdout; this controlled rerun uses the corrected benchmark masks and nested validation, so old absolute values are not directly comparable.')
    (OUT/'protocol/design.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
    for seed in seeds:
        mask=base.make_random_mask(schema,.20,seed);bundle=common.split_data(schema,mask)
        prior=ROOT/f'outputs/supplemental_20261030/protocol/legacy_cells_{seed}_masks.npz'
        assert np.array_equal(np.load(prior)['test'],mask)
        np.savez_compressed(OUT/f'protocol/seed_{seed}_masks.npz',test=mask,train=bundle.fixed_mask)
        bundle.transforms.to_csv(OUT/f'protocol/seed_{seed}_preprocessing.csv',index=False)
        baseline_cache=None
        for variant in VARIANTS:
            stem=f'seed_{seed}_{variant}';rp=OUT/f'records/{stem}.json'
            if rp.exists():
                previous=json.loads(rp.read_text())
                if previous.get('source_hashes')==version and previous.get('status')=='complete':continue
            start=time.perf_counter()
            # Projection-only interventions share exactly the same freshly fitted
            # base prediction, avoiding nuisance changes in mixture fitting.
            if variant in ('no_projection','unweighted_projection') and baseline_cache is not None:
                raw,unc,logs,events=copy.deepcopy(baseline_cache)
                logs.append(dict(stage='projection_only_intervention',variant=variant,definition=VARIANTS[variant][1]))
            else:raw,unc,logs,events=predict_variant(bundle,variant,seed+17)
            if variant=='ours_l1':baseline_cache=copy.deepcopy((raw,unc,logs,events))
            projected,_=project_variant(bundle,raw,variant)
            wp=OUT/f'workbooks/{stem}.csv.gz'
            common.export_frame(bundle,projected).to_csv(wp,index=False,float_format='%.17g',compression='gzip')
            saved=pd.read_csv(wp,float_precision='round_trip');values=saved[schema.features].to_numpy(float)
            pred=common.to_normalized(bundle,values/bundle.transforms.percent_divisor.to_numpy()[None,:])
            diag=common.audit_export(bundle,wp);diag.to_csv(OUT/f'diagnostics/{stem}.csv',index=False)
            metrics=measure(bundle,pred,values,diag)
            assert np.isfinite(pred).all() and metrics['max_fixed_change_source_units']==0
            if variant!='no_projection':assert metrics['feasible_failures']==0
            npz=OUT/f'predictions/{stem}.npz';np.savez_compressed(npz,raw=raw,delivered=pred,uncertainty=unc)
            fp=OUT/f'protocol/{stem}_internal_splits.npz';eventmeta=save_events(fp,events)
            rec=dict(status='complete',seed=seed,model_seed=seed+17,variant=variant,label=VARIANTS[variant][0],
                     definition=VARIANTS[variant][1],metrics=metrics,selection=logs,internal_splits=eventmeta,
                     source_hashes=version,elapsed_seconds=time.perf_counter()-start,
                     workbook=str(wp.relative_to(ROOT)),workbook_sha256=sha(wp),prediction_sha256=sha(npz),split_sha256=sha(fp),
                     expected_closure_failures=variant=='no_projection')
            rp.write_text(json.dumps(rec,indent=2),encoding='utf8')
            print(f'DONE {stem} {rec["elapsed_seconds"]:.2f}s NMAE={metrics["nmae"]:.6f} cont={metrics["continuous_nmae"]:.6f} feasible_fail={metrics["feasible_failures"]}',flush=True)
    summarize();verify(seeds)


def summarize():
    records=[json.loads(p.read_text()) for p in sorted((OUT/'records').glob('*.json'))]
    frame=pd.DataFrame([dict(seed=r['seed'],variant=r['variant'],label=r['label'],**r['metrics'],elapsed_seconds=r['elapsed_seconds']) for r in records])
    frame.to_csv(OUT/'tables/ablation_by_seed.csv',index=False)
    cols=[c for c in frame if c not in ('seed','variant','label')]
    agg=frame.groupby(['variant','label'])[cols].agg(['mean','std'])
    agg.columns=[f'{a}_{b}' for a,b in agg.columns]
    agg=agg.reset_index();agg['seeds']=agg.variant.map(frame.groupby('variant').size())
    agg.to_csv(OUT/'tables/ablation_summary.csv',index=False)


def verify(seeds):
    schema=common.load_schema();version=source_hashes();checks=[];max_metric_error=0.
    for seed in seeds:
        masks=np.load(OUT/f'protocol/seed_{seed}_masks.npz');b=common.split_data(schema,masks['test'])
        assert np.array_equal(masks['train'],b.fixed_mask)
        base_raw=None
        for variant in VARIANTS:
            stem=f'seed_{seed}_{variant}';r=json.loads((OUT/f'records/{stem}.json').read_text())
            assert r['source_hashes']==version
            wp=ROOT/r['workbook'];assert sha(wp)==r['workbook_sha256']
            saved=pd.read_csv(wp,float_precision='round_trip');values=saved[schema.features].to_numpy(float)
            pred=common.to_normalized(b,values/b.transforms.percent_divisor.to_numpy()[None,:])
            diag=common.audit_export(b,wp);m=measure(b,pred,values,diag)
            diff=max(abs(m[k]-r['metrics'][k]) for k in m);max_metric_error=max(max_metric_error,diff);assert diff<1e-11
            pp=OUT/f'predictions/{stem}.npz';assert sha(pp)==r['prediction_sha256'];arr=np.load(pp)
            assert np.array_equal(arr['delivered'],pred)
            if variant=='ours_l1':base_raw=arr['raw']
            if variant in ('no_projection','unweighted_projection'):assert np.array_equal(base_raw,arr['raw'])
            fp=OUT/f'protocol/{stem}_internal_splits.npz';assert sha(fp)==r['split_sha256'];folds=np.load(fp)
            for i in range(len(r['internal_splits'])):
                train,val,test=[folds[f'fold_{i}_{name}'] for name in ('fit','validation','heldout_test')]
                assert not np.any(train&test) and not np.any(val&test)
                if variant=='no_crossfit':assert np.all(train[val])
                else:assert not np.any(train&val)
            assert m['max_fixed_change_source_units']==0
            assert variant=='no_projection' or m['feasible_failures']==0
            checks.append(dict(seed=seed,variant=variant,metric_max_abs_error=diff,feasible_failures=m['feasible_failures']))
    result=dict(status='passed',verified_records=len(checks),expected_records=len(seeds)*len(VARIANTS),
                max_metric_absolute_error=max_metric_error,source_hashes=version,checks=checks,
                withheld_test_excluded_from_all_fits=True,no_crossfit_internal_overlap_intentional=True,
                no_projection_failures_expected=True,forced_evidence_point_effect='not separately claimed')
    (OUT/'validation/final_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('VERIFIED '+str(len(checks))+' controlled runs',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS);parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.verify_only:verify(args.seeds)
        else:run(args.seeds)
