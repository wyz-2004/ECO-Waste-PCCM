"""Independent delivered-table score, accounting and Consensus-fusion audit.

This checker does not import or execute the fitting/projection implementation.
All floating point labels are retained; no wins-based selection is performed.
"""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
for k in ['TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER']:
    os.environ[k]=str(ROOT/'tmp/consensus_suite_20261202/external')
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'tools/supplemental_pydeps')]
import argparse,hashlib,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def normalized(values,tr):
    out=values/tr.percent_divisor.to_numpy()[None,:]
    for j in np.flatnonzero(tr.log1p.to_numpy(bool)):out[:,j]=np.log1p(out[:,j])
    return (out-tr.centre.to_numpy()[None,:])/tr.scale.to_numpy()[None,:]
def manual_transforms(original,fixed,features,fraction):
    records=[]
    for j,f in enumerate(features):
        visible=original[fixed[:,j],j]
        divisor=100. if f in fraction and len(visible) and np.quantile(visible,.95)>1.5 else 1.
        log=bool(f not in fraction and len(visible) and visible.min()>=0 and np.quantile(visible,.95)>1000)
        values=np.log1p(visible) if log else visible/divisor
        centre=float(np.median(values)) if len(values) else 0.
        scale=float(np.quantile(values,.75)-np.quantile(values,.25)) if len(values) else 1.
        if not np.isfinite(scale) or scale<=1e-9:scale=float(np.std(values)) if len(values) else 1.
        if not np.isfinite(scale) or scale<=1e-9:scale=1.
        records.append(dict(feature=f,fit_cells=len(visible),percent_divisor=divisor,log1p=log,centre=centre,scale=scale))
    return pd.DataFrame(records)
def closure_groups(features):
    groups={
      'composition':[j for j,f in enumerate(features) if f.startswith('composition_msw_') and f.endswith('_percent')],
      'separation':[j for j,f in enumerate(features) if f.startswith('separation_breakdown_') and f.endswith('_percent')],
      'treatment':[j for j,f in enumerate(features) if (f.startswith('waste_treatment_') and f.endswith('_percent')) or f=='waste_uncollected_percent']}
    return {k:v for k,v in groups.items() if len(v)>=3}

def check(domain,ablation=False):
    original_out=ROOT/'outputs/consensus_suite_20261202'/domain
    out=ROOT/'outputs/consensus_suite_20261202'/('defra_ablation' if ablation else domain)
    plan_path=original_out/'protocol/frozen_plan.json';plan=json.loads(plan_path.read_text())
    preflight_path=original_out/'protocol/input_preflight.json';assert sha(preflight_path)==plan['input_preflight_sha256']
    preflight=json.loads(preflight_path.read_text())
    for name,digest in preflight['input_hashes'].items():assert sha(original_out/'inputs'/name)==digest,('Input snapshot changed',name)
    original_frame=pd.read_csv(original_out/'inputs/source_unit_workbook.csv.gz',float_precision='round_trip')
    original=original_frame.to_numpy(float);features=list(original_frame);meta=pd.read_csv(original_out/'inputs/public_metadata.csv',float_precision='round_trip')
    fraction={f for f in features if f.startswith(('composition_msw_','waste_treatment_','rate__'))} if domain=='defra' else {f for f in features if f.startswith('carbon_share__') or f=='sector_share_emissions'}
    for name,digest in plan['source_hashes'].items():assert sha(ROOT/name)==digest,('Scientific source changed',name)
    expected=plan['expected_ablation_exports'] if ablation else plan['expected_primary_exports']
    records=[json.loads(p.read_text()) for p in sorted((out/'records').glob('*.json'))];assert len(records)==expected,(domain,ablation,len(records),expected)
    details=[];max_metric_error=max_fusion_error=max_transform_error=0.;all_folds=0
    for r in records:
        assert r['status']=='complete' and r['method']=='Ours-L2-Consensus' and r['display_name']=='Ours'
        assert r['source_hashes']==plan['source_hashes'] and r['frozen_plan_sha256']==sha(plan_path)
        stem=f'{r["protocol"]}_{r["seed"]}_{r["variant"]}'
        ms=np.load(out/f'protocol/{stem}_masks.npz');test=ms['test'];fixed=ms['fixed']
        assert not(test&fixed).any() and np.array_equal(fixed,np.isfinite(original)&~test)
        assert array_sha(test)==r['mask_sha256']
        planned=next(t for t in (plan['ablation_tasks'] if ablation else plan['tasks']) if t['protocol']==r['protocol'] and t['seed']==r['seed'])
        assert array_sha(test)==planned['test_sha256'] and array_sha(fixed)==planned['fixed_sha256']
        tr=pd.read_csv(out/f'protocol/{stem}_preprocessing.csv',float_precision='round_trip');manual=manual_transforms(original,fixed,features,fraction)
        for col in ['percent_divisor','log1p','fit_cells']:assert np.array_equal(tr[col].to_numpy(),manual[col].to_numpy()),(stem,col)
        for col in ['centre','scale']:
            error=float(np.max(abs(tr[col].to_numpy()-manual[col].to_numpy())));max_transform_error=max(max_transform_error,error);assert error<1e-10,(stem,col,error)
        wp=ROOT/r['workbook'];assert sha(wp)==r['workbook_sha256']
        saved=pd.read_csv(wp,float_precision='round_trip')[features].to_numpy(float)
        fixed_change=float(np.max(abs(saved[fixed]-original[fixed])));assert fixed_change==0
        truth=normalized(original,tr);pred=normalized(saved,tr);assert np.isfinite(pred).all()
        e=pred[test]-truth[test];metrics=dict(mae_norm=float(np.mean(abs(e))),rmse_norm=float(np.sqrt(np.mean(e*e))))
        for key,value in metrics.items():
            error=abs(value-r['metrics'][key]);max_metric_error=max(max_metric_error,error);assert error<1e-10,(stem,key,error)
        assert int(test.sum())==r['metrics']['test_cells']
        diag=pd.read_csv(out/f'diagnostics/{stem}.csv',float_precision='round_trip');physical=saved/tr.percent_divisor.to_numpy()[None,:]
        if domain=='defra':
            failures=0;groups=closure_groups(features);max_accounting=0.
            for group,cols in groups.items():
                sub=physical[:,cols];subfixed=fixed[:,cols];fixed_sum=np.sum(np.where(subfixed,sub,0.),axis=1);free=(~subfixed).sum(axis=1)
                fixed_bounds=np.all(~subfixed|((sub>=-1e-10)&(sub<=1+1e-10)),axis=1)
                feasible=fixed_bounds&(fixed_sum>=-1e-10)&(fixed_sum<=1+1e-10)&(fixed_sum+free>=1-1e-10)
                errors=abs(np.sum(sub,axis=1)-1.)
                failures+=int(np.sum(feasible&(errors>1e-8)))
                if np.any(feasible):max_accounting=max(max_accounting,float(np.max(errors[feasible])))
            if r['variant']!='no_joint_projection':assert failures==0,(stem,failures,max_accounting)
        else:
            components=[j for j,f in enumerate(features) if f.startswith('carbon__')];tj=features.index('carbon_total');years=meta.year.to_numpy();failures=0;max_accounting=0.
            for year,d in diag.set_index('year').iterrows():
                rows=np.flatnonzero(years==year)
                row_error=float(np.max(abs(physical[np.ix_(rows,components)].sum(axis=1)-physical[rows,tj])))
                relative=row_error
                for j in components:
                    target=float(meta.loc[rows[0],'national_'+features[j]])
                    relative=max(relative,abs(float(physical[rows,j].sum())-target)/max(abs(target),1))
                if bool(d.feasible):
                    max_accounting=max(max_accounting,relative);failures+=int(relative>1e-5)
                    for j in components:
                        share='carbon_share__'+features[j].removeprefix('carbon__')
                        if share in features:
                            sj=features.index(share);positive=physical[rows,tj]>1e-12
                            ratios=np.divide(physical[rows,j],physical[rows,tj],out=np.zeros(len(rows)),where=positive)
                            assert np.max(abs(physical[rows,sj][positive]-ratios[positive]),initial=0)<1e-5,(stem,'share_ratio')
            assert failures==0,(stem,failures,max_accounting)
        for j,f in enumerate(features):
            free=~fixed[:,j]
            if f in fraction:assert (physical[free,j]>=-1e-8).all() and (physical[free,j]<=1+1e-8).all()
            nonnegative=bool(tr.iloc[j].log1p) if domain=='defra' else (f.startswith(('carbon__','energy__')) or f in {'carbon_total','energy_activity_proxy','emission_intensity_proxy'})
            if nonnegative:assert (physical[free,j]>=-1e-8).all(),(stem,f,'negative_free_physical_value')
        payload=ROOT/r['predictions'];assert sha(payload)==r['predictions_sha256'];state=np.load(payload)
        assert np.max(abs(state['delivered']-pred))<1e-10
        trace_path=ROOT/r['trace_artifacts']['trace']['path'];arr_path=ROOT/r['trace_artifacts']['arrays']['path']
        assert sha(trace_path)==r['trace_artifacts']['trace']['sha256'] and sha(arr_path)==r['trace_artifacts']['arrays']['sha256']
        trace=json.loads(trace_path.read_text());arrays=np.load(arr_path)
        for event in trace['validation_events']:
            fit=arrays[event['fit']['npz']];val=arrays[event['validation']['npz']];held=arrays[event['heldout_test']['npz']]
            assert np.array_equal(held,test) and not(fit&held).any() and not(val&held).any()
            assert bool((fit&val).any())==(r['variant']=='no_crossfit')
            if r['variant']=='no_crossfit':assert np.all(fit[val])
            all_folds+=1
        comp={k:arrays[v['npz']] for k,v in trace['components'].items()}
        if r['variant']=='without_mf':expected_raw=comp['raw_l2'];expected_unc=comp['uncertainty_l2']
        elif r['variant']=='without_l2':expected_raw=comp['projected_mf'];expected_unc=comp['uncertainty_mf']
        else:
            first=comp['raw_l2'] if r['variant']=='mix_then_project' else comp['projected_l2']
            second=comp['raw_mf'] if r['variant']=='mix_then_project' else comp['projected_mf']
            expected_raw=.5*first+.5*second
            expected_unc=np.maximum(.5*comp['uncertainty_l2']+.5*comp['uncertainty_mf']+.5*abs(first-second),1e-4)
        fusion_error=float(np.max(abs(expected_raw-state['raw'])));max_fusion_error=max(max_fusion_error,fusion_error)
        assert fusion_error==0 and np.array_equal(np.maximum(expected_unc,1e-4),state['uncertainty']),(stem,fusion_error)
        details.append(dict(stem=stem,model=r['method'],fixed_change=fixed_change,test_cells=int(test.sum()),**metrics,feasible_accounting_failures=failures,max_feasible_accounting_error=max_accounting))
    report=dict(status='passed',domain=domain,ablation=ablation,verified_at=datetime.now(timezone.utc).isoformat(),verifier_sha256=sha(__file__),
        expected_exports=expected,delivered_exports_rescored=len(details),nested_folds_audited=all_folds,max_metric_error=max_metric_error,max_transform_error=max_transform_error,
        exact_consensus_fusion=True,max_fusion_error=max_fusion_error,all_targets_unclipped=True,all_original_fixed_values_unchanged=True,source_hashes_unchanged=True,
        independence='No imports of fitting, projection, common, models or primary scorer. Manually rederive fold transforms, source-unit scores, physical accounting, fixed values and saved-branch arithmetic.',records=details)
    target=out/'verification/independent_algorithm_audit.json';target.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('INDEPENDENT AUDIT PASSED',domain,'ablation' if ablation else 'primary',len(details),'exports',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--domain',choices=['defra','ceads'],required=True);ap.add_argument('--ablation',action='store_true');args=ap.parse_args();check(args.domain,args.ablation)
