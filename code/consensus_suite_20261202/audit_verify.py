"""Independent read-back audit: every budget, actual serialized workbook.

Metric/mask/coordinate/closure checks do not call runner scoring/projection.
Frozen older verifier supplies independent coordinate and closure arithmetic.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER']:
    os.environ[k]=str(ROOT/'tmp/consensus_suite_20261202/audit_verify')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'code/supplemental_20261030'))
import hashlib,json
import numpy as np
import pandas as pd
import common,verify_results as independent
OUT=ROOT/'outputs/consensus_suite_20261202/audit'
SEEDS=[11,23,37,53,71]
QUEUES=['random','uncertainty-only','P-delta','constraint-only','no-evidence','full']
checks=[]
def check(ok,context,detail):
    checks.append({'passed':bool(ok),'context':str(context),'detail':str(detail)})
def close(x,y,c,d):check(np.asarray(x).shape==np.asarray(y).shape and np.allclose(x,y,rtol=2e-11,atol=2e-11,equal_nan=True),c,d)
def metric(pred,truth,mask):
    e=pred[mask]-truth[mask]
    return {'nmae':float(np.mean(np.abs(e))),'nrmse':float(np.sqrt(np.mean(e*e)))}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def queue_scores(schema,pred,raw,unc,physical,fixed,remaining,strategy,ranker,random):
    """Independent arithmetic for the frozen prospective ranking rules."""
    if strategy=='random':return random[remaining]
    uncertainty=np.maximum(np.nan_to_num(unc,nan=1.),1e-4)
    if strategy in ['uncertainty-only','matched-IPR']:return uncertainty[remaining]
    if strategy=='P-delta':return np.abs(pred-raw)[remaining]
    impact=np.broadcast_to(np.array([1. if common.base.group_id(f) in ['composition','treatment','separation'] else .25 for f in schema.features]),pred.shape)
    if strategy=='constraint-only':return impact[remaining]
    gap=1-np.clip(np.nan_to_num(schema.static_reliability,nan=.35),0,1)
    risk={'waste_treatment_open_dumpsite_percent':1,'waste_uncollected_percent':1,'waste_treatment_unaccounted_for_percent':1,
      'waste_collection_coverage_total_percent_of_population':-1,'waste_collection_coverage_total_percent_of_waste':-1,
      'waste_treatment_recycling_percent':-1,'waste_treatment_compost_percent':-1}
    terms=[np.clip(physical[:,j],0,1) if risk[f]>0 else 1-np.clip(physical[:,j],0,1) for j,f in enumerate(schema.features) if f in risk]
    city=pd.Series(np.mean(terms,axis=0) if terms else np.zeros(pred.shape[0])).rank(method='average',pct=True).to_numpy()
    arrays=[uncertainty,gap,np.broadcast_to(1-fixed.mean(axis=0),pred.shape),impact,np.broadcast_to(city[:,None],pred.shape),uncertainty*gap]
    x=np.column_stack([a[remaining] for a in arrays]);z=np.nan_to_num((x-np.asarray(ranker['low']))/np.asarray(ranker['scale']))
    # All scored budgets are below the saved120 gate. No evaluation outcome enters this branch.
    return z[:,ranker['no_columns']]@np.asarray(ranker['no_weights'])
def main():
    freeze=json.loads((OUT/'protocol_frozen.json').read_text(encoding='utf-8'))
    for p,h in freeze['source_sha256'].items():check(sha(ROOT/p)==h,'sources',p)
    manifest=json.loads((OUT/'run_manifest.json').read_text(encoding='utf-8'))
    check(manifest['status']=='complete','manifest','complete, not partial')
    probe=json.loads((OUT/'isolation_probe.json').read_text(encoding='utf-8'))
    check(probe['status']=='passed' and all(probe['checks'].values()),'probe','hidden truth invariant, visible training responsive')
    frame=pd.read_csv(OUT/'audit_by_seed.csv',float_precision='round_trip')
    selected=pd.read_csv(OUT/'selected_cells.csv',float_precision='round_trip')
    states=pd.read_csv(OUT/'states.csv',float_precision='round_trip')
    check(len(frame)==len(states)==260,'all','260 actual metric states')
    check(len(selected)==3900,'all','3900 prospective reveal records')
    check(not frame.duplicated(['seed','protocol','strategy','budget']).any(),'all','unique metric states')
    check(not selected.duplicated(['seed','protocol','strategy','row','column']).any(),'all','each trajectory reveals each cell at most once')
    check((frame.evidence_enabled==False).all() and (selected.evidence_enabled==False).all(),'all','saved gate inactive at budgets <=60')
    schema=common.load_schema();original=schema.raw_values.to_numpy(float);observed=np.isfinite(original)
    scored=0;fit_count=0;closure_count=0;maxfixed=0.;maxclosure=0.;equiv=[];allclosure=[];capture_rows=[]
    for seed in SEEDS:
      folder=OUT/f'seed_{seed}';m=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
      for p,h in m['artifact_sha256'].items():check(sha(folder/p)==h,f'seed{seed} hashes',p)
      with np.load(folder/'masks.npz') as z:pool,reference,calibration,train0=[z[k].copy() for k in ['audit','reference','calibration','train']]
      expected=independent.legacy_mask(observed,seed+6200);eligible=observed&~expected
      ref=eligible&(np.random.default_rng(seed+16200).random(pool.shape)<.1);eligible&=~ref
      cal=eligible&(np.random.default_rng(seed+16201).random(pool.shape)<.12);train=eligible&~cal
      for x,y,n in [(pool,expected,'audit'),(reference,ref,'reference'),(calibration,cal,'calibration'),(train0,train,'train')]:check(np.array_equal(x,y),f'seed{seed}',f'independent original {n} mask')
      check(np.array_equal(pool.astype(int)+reference+calibration+train0,observed.astype(int)),f'seed{seed}','disjoint roles cover every observation')
      c=independent.coordinates(original,train0,schema.features,schema.percent_features)
      ranker=json.loads((folder/'ranker.json').read_text(encoding='utf-8'))
      random=np.random.default_rng(seed+16300).random(pool.shape)
      cached={}
      seedchoices=selected[selected.seed==seed]
      for state in states[states.seed==seed].itertuples():
        context=f'{seed}/{state.protocol}/{state.strategy}/{state.budget}'
        pick=seedchoices[(seedchoices.protocol==state.protocol)&(seedchoices.strategy==state.strategy)&(seedchoices.reveal_at_budget<=state.budget)]
        chosen=np.zeros_like(pool)
        for r in pick.itertuples():chosen[r.row,r.column]=True
        remaining=pool&~chosen;fixed=train0|chosen if state.protocol=='end_to_end_reveal_refit' else train0
        check(chosen.sum()==state.budget,context,'exact reveal budget')
        check(not np.any(chosen&~pool) and not np.any(chosen&(reference|calibration)),context,'only audit cells revealed; reference/calibration withheld')
        with np.load(folder/state.state_path) as masks:
          for k,x in [('initial_pool',pool),('remaining_pool',remaining),('reference_pool',reference),('selected_mask',chosen),('fixed_mask',fixed)]:check(np.array_equal(masks[k],x),context,k+' retained')
        for fitpath in [state.fit_path,state.initial_fit_path]:
          if fitpath in cached:continue
          f=folder/fitpath;workbook=pd.read_csv(f/'completed.csv.gz',float_precision='round_trip')
          values=workbook[schema.features].to_numpy(float);pred,physical=independent.normalized(values,c)
          with np.load(f/'prediction.npz') as z:
            close(z['preprocessing_centre'],c['centre'],context,'initial centre unchanged')
            close(z['preprocessing_scale'],c['scale'],context,'initial scale unchanged')
            close(z['truth_normalized'],c['truth'],context,'untruncated original normalized truth')
            close(pred,z['projected_prediction'],context,'CSV candidate equals projected archive')
            check(np.array_equal(values[z['fixed_mask']],original[z['fixed_mask']]),context,'source-unit fixed observations exact')
            check(np.isfinite(z['raw_prediction']).all() and np.isfinite(z['uncertainty']).all(),context,'raw/unc finite')
            check((z['uncertainty']>=1e-4).all(),context,'heuristic uncertainty nonnegative floor')
            savedfixed=z['fixed_mask'].copy()
            raw=z['raw_prediction'].copy();unc=z['uncertainty'].copy()
            if 'raw_l2' in z.files:
              cont=np.array(['::' not in x and x not in schema.binary_features for x in schema.features])
              check(np.array_equal(z['raw_prediction'][:,~cont],z['raw_l2'][:,~cont]),context,'encoded raw retained from final L2 expert')
              check(np.array_equal(z['uncertainty'][:,~cont],np.maximum(z['unc_l2'][:,~cont],1e-4)),context,'encoded uncertainty retained')
              # All four raw expert arrays retained independently for re-execution.
              check(all(z[k].shape==original.shape for k in ['raw_l2','raw_missforest','unc_l2','unc_missforest']),context,'both actual expert outputs retained')
          diag=pd.read_csv(f/'closure.csv',float_precision='round_trip')
          before=len(independent.FAILURES)
          independent.verify_closure(physical,c['physical_truth'],savedfixed,schema.features,diag,context)
          check(len(independent.FAILURES)==before,context,'independent bounds/simplex/fixed closure arithmetic')
          fail=int((diag.feasible&(diag.status!='pass')).sum());check(fail==0,context,'no feasible closure failure')
          maxfixed=max(maxfixed,float(diag.max_fixed_change.max()));maxclosure=max(maxclosure,float(diag.loc[diag.feasible,'closure_error'].max()))
          flags=pd.read_csv(f/'cell_flags.csv.gz',usecols=['row','feature','fixed','imputed','status'])
          check(len(flags)==original.size,context,'cell flags cover all cells')
          check(np.array_equal(flags.fixed.to_numpy().reshape(original.shape),savedfixed),context,'cell flag fixed mask')
          check(np.array_equal(flags.imputed.to_numpy(),~flags.fixed.to_numpy()),context,'flag imputation complement')
          trace=json.loads((f/'model_trace/trace.json').read_text(encoding='utf-8'))
          check(sha(f/'model_trace/arrays.npz')==trace['array_payload_sha256'],context,'lossless nested trace hash')
          with np.load(f/'model_trace/arrays.npz') as tracearrays:
            for name in tracearrays.files:
              if name.endswith('.fit') and '.validation_events.' in name:
                held=name[:-4]+'.heldout_test';validation=name[:-4]+'.validation'
                check(not np.any(tracearrays[name]&tracearrays[held]),context,'every nested fit excludes outer heldout')
                check(not np.any(tracearrays[validation]&tracearrays[held]),context,'every nested validation excludes outer heldout')
          cached[fitpath]=(pred,savedfixed,raw,unc,physical);fit_count+=1;closure_count+=len(diag)
          allclosure.append({'seed':seed,'fit_path':fitpath,'feasible_groups':int(diag.feasible.sum()),'review_groups':int((diag.status=='review').sum()),'failed_feasible_groups':fail,'max_fixed_change':float(diag.max_fixed_change.max()),'max_feasible_closure_error':float(diag.loc[diag.feasible,'closure_error'].max())})
        pred,savedfixed,raw,unc,physical=cached[state.fit_path];initial=cached[state.initial_fit_path][0]
        check(np.array_equal(savedfixed,fixed),context,'actual model fitting mask equals allowed observations')
        row=frame[(frame.seed==seed)&(frame.protocol==state.protocol)&(frame.strategy==state.strategy)&(frame.budget==state.budget)].iloc[0]
        a=metric(initial,c['truth'],pool);b=metric(initial,c['truth'],remaining);d=metric(pred,c['truth'],remaining)
        r0=metric(initial,c['truth'],reference);rt=metric(pred,c['truth'],reference)
        for name in ['nmae','nrmse']:
          values={f'initial_{name}':a[name],f'initial_on_remaining_{name}':b[name],f'remaining_{name}':d[name],
             f'total_gain_{name}':a[name]-d[name],f'pool_removal_{name}':a[name]-b[name],f'same_remaining_refit_{name}':b[name]-d[name],
             f'reference_initial_{name}':r0[name],f'reference_current_{name}':rt[name],f'reference_gain_{name}':r0[name]-rt[name]}
          for key,value in values.items():close(row[key],value,context,key+' from saved CSV')
        error=np.abs(initial-c['truth']);cut=np.quantile(error[pool],.8);high=pool&(error>=cut)
        close(row.top_quintile_threshold,cut,context,'fixed initial quintile threshold')
        captures=pd.read_csv(folder/'capture_by_class.csv',float_precision='round_trip')
        capture=captures[(captures.protocol==state.protocol)&(captures.strategy==state.strategy)&(captures.budget==state.budget)&(captures.category=='all')].iloc[0]
        close(capture.initial_error_capture,error[chosen].sum()/error[pool].sum(),context,'initial error capture independent')
        check(capture.selected_top_quintile_cells==int((chosen&high).sum()),context,'initial top quintile selected count')
        if state.budget<60:
          scores=queue_scores(schema,pred,raw,unc,physical,fixed,remaining,state.strategy,ranker,random)
          entries=np.argwhere(remaining);order=np.argsort(-scores,kind='stable')[:20]
          actual=seedchoices[(seedchoices.protocol==state.protocol)&(seedchoices.strategy==state.strategy)&(seedchoices.reveal_at_budget==state.budget+20)].sort_values('rank_within_round')
          check(np.array_equal(actual[['row','column']].to_numpy(),entries[order]),context,'actual next20 are independently ranked maximum scores')
          close(actual.score.to_numpy(),scores[order],context,'saved selected scores independently recomputed')
        capture_rows.append({'seed':seed,'protocol':state.protocol,'strategy':state.strategy,'budget':state.budget,'initial_error_capture':float(capture.initial_error_capture),'selected_top_quintile_cells':int(capture.selected_top_quintile_cells)})
        scored+=1
      for protocol in ['same_candidate_queue','end_to_end_reveal_refit']:
        a=seedchoices[(seedchoices.protocol==protocol)&(seedchoices.strategy=='full')].sort_values(['reveal_at_budget','rank_within_round'])
        b=seedchoices[(seedchoices.protocol==protocol)&(seedchoices.strategy=='no-evidence')].sort_values(['reveal_at_budget','rank_within_round'])
        equal=np.array_equal(a[['row','column']].to_numpy(),b[['row','column']].to_numpy())
        check(equal,f'seed{seed}/{protocol}','observed Full/no-evidence actual reveal equality')
        equiv.append({'seed':seed,'protocol':protocol,'actual_trajectory_equal':equal})
    pd.DataFrame(allclosure).to_csv(OUT/'all_export_verification.csv',index=False,float_format='%.17g')
    pd.DataFrame(capture_rows).to_csv(OUT/'independent_capture_by_seed.csv',index=False,float_format='%.17g')
    pd.DataFrame(equiv).to_csv(OUT/'independent_queue_equivalence.csv',index=False)
    failed=[c for c in checks if not c['passed']]
    result={'status':'passed' if not failed else 'failed','checks':len(checks),'failures':failed,
      'metric_rows_prediction_recomputed':scored,'nonterminal_refit_rows_without_saved_predictions':0,'unique_actual_fits':fit_count,
      'closure_groups_independently_checked':closure_count,'max_export_fixed_change':maxfixed,'max_feasible_closure_error':maxclosure,
      'scope':'all260 budget states from source-unit serialized workbooks; train-only fixed coordinates; prospective reveal masks; same-remaining and independent-reference decomposition; full/no-evidence empirical equality',
      'note':'descriptive five-seed comparisons; uncertainty heuristic; numerical closure does not establish semantic validity of closure definitions'}
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'independent_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    if failed:raise AssertionError('Independent checks failed')
if __name__=='__main__':main()
