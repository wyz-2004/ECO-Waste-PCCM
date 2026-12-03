"""Frozen Consensus review queues. Writes exclusively to the new E: suite.

Reuse the saved queue policy, not any saved predictions or outcome numbers.
Every dynamic strategy separately refits both Consensus experts every round.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / 'tmp/consensus_suite_20261202/audit'
TMP.mkdir(parents=True, exist_ok=True)
for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER','HF_HOME','TORCH_HOME']:
    os.environ[k] = str(TMP)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code/supplemental_20261030'))
sys.path.insert(0, str(ROOT / 'code/model_improvement_20261202/nrmse_v5'))
import argparse, copy, hashlib, json, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import common, models, audit as legacy, newconsensus, suite_core

OUT = ROOT / 'outputs/consensus_suite_20261202/audit'
SEEDS = [11,23,37,53,71]
BUDGETS = [0,20,40,60]
QUEUES = ['random','uncertainty-only','P-delta','constraint-only','no-evidence','full']
PROTOCOLS = ['same_candidate_queue','end_to_end_reveal_refit']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def stamp(): return datetime.now(timezone.utc).isoformat()
def source_paths():
    return [Path(__file__),Path(__file__).with_name('audit_verify.py'),
        Path(__file__).with_name('suite_core.py'),Path(__file__).with_name('ablation_controls.py'),
        ROOT/'code/model_improvement_20261202/nrmse_v5/newconsensus.py',
        *[ROOT/'code/supplemental_20261030'/x for x in ['audit.py','common.py','models.py','fields.py','verify_results.py']],
        *[ROOT/'code'/x for x in ['ecowaste_core.py','run_experiment.py','run_longterm_experiment.py','run_topvenue_method_comparison.py']],
        ROOT/'data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx']
def hashes(): return {str(p.relative_to(ROOT)):sha(p) for p in source_paths()}
def verify_freeze():
    f=json.loads((OUT/'protocol_frozen.json').read_text(encoding='utf-8'))
    if f['source_sha256'] != hashes(): raise RuntimeError('Frozen source or original workbook changed')
    return f
def split(schema,seed):
    pool=common.base.make_random_mask(schema,.20,seed+6200)
    eligible=schema.observed_mask & ~pool
    reference=eligible & (np.random.default_rng(seed+16200).random(pool.shape)<.10)
    eligible &= ~reference
    calibration=eligible & (np.random.default_rng(seed+16201).random(pool.shape)<.12)
    train=eligible & ~calibration
    return pool,reference,calibration,train
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol_frozen.json').exists(): return verify_freeze()
    protocol={
      'frozen_at_utc':stamp(),'seeds':SEEDS,'budgets':BUDGETS,
      'point_model':'Consensus','publication_name':'Ours','source_sha256':hashes(),
      'consensus':newconsensus.CONFIG,
      'audit_pool':'original make_random_mask(schema,.20,seed+6200)',
      'reference_pool':'10% Bernoulli outside audit, seed+16200; never acquisition or fit',
      'calibration_pool':'12% Bernoulli outside audit/reference, seed+16201; ranker labels only',
      'fit_seed':'seed+6400 for initial and every reveal round; no outcome tuning',
      'preprocessing':'initial imputer-train-only transform held fixed; nested model validation fits its own visible folds',
      'same_candidate_queue':'six strategies rank the same newly fitted initial Consensus prediction; no reveal/refit',
      'end_to_end_reveal_refit':'six Consensus queue strategies, plus independent matched-IPR imputer, each separately refitted at20/40/60',
      'full_no_evidence':'run separately; evidence gate budget>=120 AND calibration capture>1%; budgets0..60 cannot activate gate',
      'matched_IPR':'independent rank18 SoftImpute shrink.16 epochs32 with same fixed projection; uncertainty-only queue; not a Consensus variant',
      'uncertainty':'saved fixed .5 old L2 + .5 MF + .5 projected disagreement on continuous; encoded old L2; heuristic, uncalibrated',
      'tie_rule':'descending stable row-major; random seed+16300 shared per seed',
      'capture':'evaluation-only initial absolute-error mass and >=80th percentile threshold fixed separately per imputer',
      'cost':'one abstract unit per revealed cell; no human time claim',
      'decomposition':'same remaining mask: total=pool removal+refit; independent reference mask fixed',
      'primary_truth':'original untruncated normalized truth, no observation exclusion',
      'inference_limit':'five-seed descriptive bootstrap; no statistical significance or calibrated uncertainty claim',
      'save_policy':'every one of260 metric states has state mask and links to actual raw/expert/unc/projection/source-unit workbook/closure/cell flags; full and no evidence dynamic fits separately stored',
    }
    dump(OUT/'protocol_frozen.json',protocol)
    return protocol
def fit(bundle,method,seed):
    t=time.monotonic()
    if method=='Consensus':
        raw,unc,logs,trace=suite_core.predict(bundle,seed)
        a=trace['components']
        extra=dict(raw_l2=a['raw_l2'],raw_missforest=a['raw_mf'],unc_l2=a['uncertainty_l2'],unc_missforest=a['uncertainty_mf'])
    else:
        raw,unc,logs=models.predict(bundle,'SoftImpute',seed)
        trace={'method':'matched-IPR','config':{'rank':18,'shrink':.16,'epochs':32},'independent_imputer':True}
        extra={}
    projected,diag=common.fixed_projection(bundle,raw)
    if not np.isfinite(projected).all(): raise ValueError('Nonfinite candidate')
    return {'raw':raw,'prediction':projected,'unc':unc,'diagnostic':diag,'trace':trace,'logs':logs,
            'experts':extra,'fit_seconds':time.monotonic()-t}
def save_fit(folder,stem,bundle,fit_result):
    f=folder/'fits'/stem; f.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f/'prediction.npz',raw_prediction=fit_result['raw'],projected_prediction=fit_result['prediction'],
      uncertainty=fit_result['unc'],fixed_mask=bundle.fixed_mask,truth_normalized=bundle.truth_norm,
      preprocessing_centre=bundle.data.feature_mean,preprocessing_scale=bundle.data.feature_scale,**fit_result['experts'])
    bundle.transforms.to_csv(f/'preprocessing.csv',index=False,float_format='%.17g')
    common.export_frame(bundle,fit_result['prediction']).to_csv(f/'completed.csv.gz',index=False,encoding='utf-8-sig',float_format='%.17g')
    exported=pd.read_csv(f/'completed.csv.gz',float_precision='round_trip')
    diag=common.audit_export(bundle,exported)
    diag.to_csv(f/'closure.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    common.cell_flags(bundle,fit_result['prediction'],diagnostics=diag).to_csv(f/'cell_flags.csv.gz',index=False,encoding='utf-8-sig')
    feasible=diag[diag.feasible]
    if (feasible.status!='pass').any() or (diag.max_fixed_change>common.TOL).any(): raise AssertionError('Serialized closure/fixed violation')
    norm=common.to_normalized(bundle,exported[bundle.data.features].to_numpy(float)/bundle.transforms.percent_divisor.to_numpy()[None,:])
    if not np.allclose(norm,fit_result['prediction'],atol=2e-11,rtol=2e-11): raise AssertionError('Roundtrip failed')
    # Score and subsequent acquisition use the actual serialized workbook candidate.
    fit_result['prediction']=norm
    suite_core.save_trace(f/'model_trace',fit_result['trace'])
    dump(f/'trace.json',{'model_trace':'model_trace/trace.json','fit_seconds':fit_result['fit_seconds'],'model_logs':fit_result['logs']})
    payload={str(p.relative_to(folder)):sha(p) for p in f.iterdir() if p.is_file()}
    return str(f.relative_to(folder)),payload
def probe():
    freeze=verify_freeze();schema=common.load_schema();pool,ref,cal,train=split(schema,SEEDS[0])
    a=common.split_data(schema,pool|ref|cal,fit_mask=train)
    changed=copy.deepcopy(schema);vals=changed.raw_values.to_numpy(float).copy()
    hidden=pool|ref;vals[hidden]=vals[hidden]*1.37+13.7
    changed.raw_values=pd.DataFrame(vals,columns=schema.features)
    b=common.split_data(changed,pool|ref|cal,fit_mask=train)
    pa=fit(a,'Consensus',SEEDS[0]+6400);pb=fit(b,'Consensus',SEEDS[0]+6400)
    ra=legacy.ranker_fit(a,pa['prediction'],pa['raw'],pa['unc'],train,cal,11)
    rb=legacy.ranker_fit(b,pb['prediction'],pb['raw'],pb['unc'],train,cal,11)
    random=np.random.default_rng(11+16300).random(pool.shape)
    checks={}
    for k in ['raw','prediction','unc']: checks['outer_truth_invariant_'+k]=bool(np.array_equal(pa[k],pb[k]))
    for s in QUEUES:
        qa,_=legacy.score_queue(a,pa['prediction'],pa['raw'],pa['unc'],train,pool,s,ra,random,20)
        qb,_=legacy.score_queue(b,pb['prediction'],pb['raw'],pb['unc'],train,pool,s,rb,random,20)
        checks['outer_truth_invariant_queue_'+s]=bool(np.array_equal(qa,qb))
    visible=copy.deepcopy(schema);v=visible.raw_values.to_numpy(float).copy()
    continuous=np.array(['::' not in x and x not in schema.binary_features for x in schema.features])
    perturb=train&continuous[None,:];v[perturb]=v[perturb]*1.11+.11
    visible.raw_values=pd.DataFrame(v,columns=schema.features)
    c=common.split_data(visible,pool|ref|cal,fit_mask=train)
    pc=fit(c,'Consensus',SEEDS[0]+6400)
    checks['visible_training_changes_prediction']=not np.array_equal(pa['prediction'],pc['prediction'])
    checks['hidden_perturb_transform_unchanged']=bool(a.transforms.equals(b.transforms))
    checks['all_sources_frozen']=freeze['source_sha256']==hashes()
    result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'seed':11,
      'outer_truth_only_perturbed_cells':int(hidden.sum()),'visible_training_perturbed_cells':int(perturb.sum()),
      'fit_seconds':[p['fit_seconds'] for p in [pa,pb,pc]],'finished_at_utc':stamp(),
      'scope':'raw prediction, final projection, heuristic uncertainty, and every prospective queue invariant to hidden audit/reference truth; calibration labels intentionally retained for ranker fit'}
    dump(OUT/'isolation_probe.json',result)
    print(json.dumps(result,indent=2),flush=True)
    if result['status']!='passed': raise AssertionError('Isolation probe failed')
def run_seed(seed):
    freeze=verify_freeze()
    probe_path=OUT/'isolation_probe.json'
    if not probe_path.exists() or json.loads(probe_path.read_text())['status']!='passed': raise RuntimeError('Run isolation probe first')
    folder=OUT/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'run_manifest.json').exists():
        old=json.loads((folder/'run_manifest.json').read_text())
        if old.get('status')=='complete' and old['source_sha256']==hashes() and all(sha(folder/p)==h for p,h in old['artifact_sha256'].items()):
            print(f'Seed{seed}: verified complete',flush=True);return
        if old.get('status')=='complete': raise RuntimeError('Existing completed seed is inconsistent')
    started=stamp();schema=common.load_schema();pool,reference,calibration,train0=split(schema,seed)
    bundle0=common.split_data(schema,pool|reference|calibration,fit_mask=train0)
    np.savez_compressed(folder/'masks.npz',audit=pool,reference=reference,calibration=calibration,train=train0)
    random_score=np.random.default_rng(seed+16300).random(pool.shape)
    rows=[];captures=[];choices=[];states=[];artifacts={};fit_logs=[]
    initial={};paths={}
    for method in ['Consensus','SoftImpute']:
        initial[method]=fit(bundle0,method,seed+6400)
        paths[method],p=save_fit(folder,'initial_'+method,bundle0,initial[method]);artifacts.update(p)
        fit_logs.append({'seed':seed,'phase':'initial','method':method,'fit_seconds':initial[method]['fit_seconds']})
    start=initial['Consensus']
    ranker=legacy.ranker_fit(bundle0,start['prediction'],start['raw'],start['unc'],train0,calibration,seed)
    dump(folder/'ranker.json',{k:np.asarray(v).tolist() for k,v in ranker.items()})
    for protocol in PROTOCOLS:
      for strategy in QUEUES+(['matched-IPR'] if protocol==PROTOCOLS[1] else []):
        method='SoftImpute' if strategy=='matched-IPR' else 'Consensus'
        first=initial[method];current=first;current_bundle=bundle0
        fixed=train0.copy();remaining=pool.copy();selected_all=np.zeros_like(pool)
        cut=float(np.quantile(np.abs(first['prediction'][pool]-bundle0.truth_norm[pool]),.8))
        high=pool&(np.abs(first['prediction']-bundle0.truth_norm)>=cut)
        for budget in BUDGETS:
          state_id=f'{protocol}__{strategy}__b{budget:02d}'
          if budget and protocol==PROTOCOLS[1]:
            current_bundle=common.update_known(bundle0,fixed)
            current=fit(current_bundle,method,seed+6400)
            fitpath,p=save_fit(folder,state_id,current_bundle,current);artifacts.update(p)
            fit_logs.append({'seed':seed,'phase':state_id,'method':method,'fit_seconds':current['fit_seconds']})
          else: fitpath=paths[method]
          state=folder/'states'/f'{state_id}.npz';state.parent.mkdir(exist_ok=True)
          np.savez_compressed(state,initial_pool=pool,remaining_pool=remaining,reference_pool=reference,
                              selected_mask=selected_all,fixed_mask=fixed)
          states.append({'seed':seed,'protocol':protocol,'strategy':strategy,'budget':budget,'method':method,
                         'fit_path':fitpath,'initial_fit_path':paths[method],'state_path':str(state.relative_to(folder))})
          row=legacy.result_row(bundle0,first['prediction'],current['prediction'],pool,remaining,reference,seed,protocol,strategy,budget,cut)
          row['point_model']='Consensus' if method=='Consensus' else 'matched-IPR independent SoftImpute'
          rows.append(row)
          captures.extend(legacy.capture_rows(bundle0,first['prediction'],selected_all,pool,high,seed,protocol,strategy,budget))
          if budget==60: break
          scores,components=legacy.score_queue(current_bundle,current['prediction'],current['raw'],current['unc'],fixed,remaining,
                          'uncertainty-only' if strategy=='matched-IPR' else strategy,ranker,random_score,budget+20)
          entries=np.argwhere(remaining);order=np.argsort(-scores,kind='stable')[:20];selected=entries[order]
          for rank,(r,c),value in zip(range(1,21),selected,scores[order]):
            choices.append({'seed':seed,'protocol':protocol,'strategy':strategy,'reveal_at_budget':budget+20,
              'rank_within_round':rank,'row':int(r),'column':int(c),'city_code':schema.city.iloc[r]['city_code'],
              'feature':schema.features[c],'category':legacy.semantic_class(schema,schema.features[c]),'score':float(value),
              **{name:float(x[r,c]) for name,x in components.items()},'evidence_enabled':False})
          selected_all[selected[:,0],selected[:,1]]=True;remaining[selected[:,0],selected[:,1]]=False
          if protocol==PROTOCOLS[1]: fixed[selected[:,0],selected[:,1]]=True
        print(f'Seed={seed} {protocol} {strategy}60={rows[-1]["remaining_nmae"]:.9g}/{rows[-1]["remaining_nrmse"]:.9g}',flush=True)
        pd.DataFrame(rows).to_csv(folder/'audit_by_seed.partial.csv',index=False,float_format='%.17g')
    for name,data in [('audit_by_seed',rows),('capture_by_class',captures),('selected_cells',choices),('states',states),('fit_timings',fit_logs)]:
      pd.DataFrame(data).to_csv(folder/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    if len(rows)!=52 or len(choices)!=780: raise AssertionError('Incomplete seed')
    if freeze['source_sha256']!=hashes(): raise AssertionError('Source changed')
    artifacts={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['run_manifest.json']}
    dump(folder/'run_manifest.json',{'status':'complete','seed':seed,'started_at_utc':started,'finished_at_utc':stamp(),
      'source_sha256':hashes(),'source_unchanged_during_run':True,'result_rows':len(rows),'reveal_records':len(choices),
      'saved_metric_states':len(states),'actual_fit_count':len(fit_logs),'artifact_sha256':artifacts})
    print(f'Seed={seed} COMPLETE52states780reveals{len(fit_logs)}separatefits',flush=True)
def merge():
    freeze=verify_freeze();manifests=[]
    for seed in SEEDS:
        folder=OUT/f'seed_{seed}';m=json.loads((folder/'run_manifest.json').read_text())
        if m['status']!='complete' or m['source_sha256']!=hashes(): raise AssertionError('Incomplete or stale seed')
        if not all(sha(folder/p)==h for p,h in m['artifact_sha256'].items()): raise AssertionError('Artifact changed')
        manifests.append(m)
    for name in ['audit_by_seed','capture_by_class','selected_cells','states','fit_timings']:
        pd.concat([pd.read_csv(OUT/f'seed_{s}'/f'{name}.csv',float_precision='round_trip') for s in SEEDS],ignore_index=True).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    frame=pd.read_csv(OUT/'audit_by_seed.csv',float_precision='round_trip');equiv=[];effects=[]
    for (p,b),g in frame.groupby(['protocol','budget']):
        full=g[g.strategy=='full'].set_index('seed').sort_index()
        no=g[g.strategy=='no-evidence'].set_index('seed').sort_index()
        for seed in SEEDS: equiv.append({'seed':seed,'protocol':p,'budget':b,'nmae_abs_delta':abs(full.loc[seed,'remaining_nmae']-no.loc[seed,'remaining_nmae']),'nrmse_abs_delta':abs(full.loc[seed,'remaining_nrmse']-no.loc[seed,'remaining_nrmse'])})
        for strategy,c in g.groupby('strategy'):
            if strategy=='full':continue
            c=c.set_index('seed').reindex(full.index)
            for metric in ['remaining_nmae','remaining_nrmse','reference_gain_nmae','reference_gain_nrmse']:
                delta=(full[metric]-c[metric]).to_numpy();rng=np.random.default_rng(20261202)
                boot=delta[rng.integers(0,5,size=(20000,5))].mean(axis=1)
                # Error metrics: negative delta is better; gains: positive is better.
                direction=-1 if metric.startswith('remaining_') else 1
                effects.append({'protocol':p,'budget':b,'control':strategy,'metric':metric,'definition':'Ours minus control','seed_count':5,
                    'mean_difference':delta.mean(),'bootstrap_95_low':np.quantile(boot,.025),'bootstrap_95_high':np.quantile(boot,.975),
                    'wins':int((direction*delta>1e-12).sum()),'ties':int((abs(delta)<=1e-12).sum()),'losses':int((direction*delta < -1e-12).sum()),'bootstrap_replicates':20000})
    pd.DataFrame(equiv).to_csv(OUT/'full_no_evidence_equivalence.csv',index=False,float_format='%.17g')
    pd.DataFrame(effects).to_csv(OUT/'paired_seed_effects.csv',index=False,float_format='%.17g')
    numeric=frame.select_dtypes(include=np.number).columns.difference(['seed','budget'])
    summary=frame.groupby(['protocol','strategy','budget'])[numeric].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(x).strip('_') for x in summary.columns]
    summary.to_csv(OUT/'audit_summary.csv',index=False,float_format='%.17g')
    selected=pd.read_csv(OUT/'selected_cells.csv',float_precision='round_trip')
    captures=pd.read_csv(OUT/'capture_by_class.csv',float_precision='round_trip')
    alloc=captures[(captures.budget==60)&(captures.category!='all')][['seed','protocol','strategy','category','selected_cells']].copy()
    alloc['fraction']=alloc.selected_cells/60;alloc.to_csv(OUT/'queue_allocation_by_seed.csv',index=False,float_format='%.17g')
    allocation_summary=alloc.groupby(['protocol','strategy','category'])[['selected_cells','fraction']].agg(['mean','std']).reset_index()
    allocation_summary.columns=['_'.join(x).strip('_') for x in allocation_summary.columns]
    allocation_summary.to_csv(OUT/'queue_allocation_summary.csv',index=False,float_format='%.17g')
    capture_effects=[]
    for (p,b),g in captures[captures.category=='all'].groupby(['protocol','budget']):
      full=g[g.strategy=='full'].set_index('seed').sort_index()
      for strategy,c in g.groupby('strategy'):
        if strategy=='full':continue
        c=c.set_index('seed').reindex(full.index)
        for metric in ['initial_error_capture','top_quintile_capture','selected_top_quintile_cells']:
          delta=(full[metric]-c[metric]).to_numpy();rng=np.random.default_rng(20261202)
          boot=delta[rng.integers(0,5,size=(20000,5))].mean(axis=1)
          capture_effects.append({'protocol':p,'budget':b,'control':strategy,'metric':metric,'definition':'Ours minus control','seed_count':5,
            'mean_difference':delta.mean(),'bootstrap_95_low':np.quantile(boot,.025),'bootstrap_95_high':np.quantile(boot,.975),
            'wins':int((delta>1e-12).sum()),'ties':int((abs(delta)<=1e-12).sum()),'losses':int((delta < -1e-12).sum()),'bootstrap_replicates':20000})
    pd.DataFrame(capture_effects).to_csv(OUT/'paired_capture_effects.csv',index=False,float_format='%.17g')
    dump(OUT/'run_manifest.json',{'status':'complete','source_sha256':freeze['source_sha256'],'source_unchanged_during_run':True,
      'merged_at_utc':stamp(),'seeds':SEEDS,'result_rows':len(frame),'reveal_records':len(selected),'saved_metric_states':260,
      'actual_fit_count':sum(x['actual_fit_count'] for x in manifests),'per_seed_manifests':manifests})
    print('Merged260states3900reveals; run independent audit_verify.py',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--probe',action='store_true');p.add_argument('--merge',action='store_true');p.add_argument('--seeds',nargs='+',type=int);a=p.parse_args()
    if a.prepare: prepare()
    if a.probe: probe()
    if a.seeds:
      for seed in a.seeds:
        if seed not in SEEDS:raise ValueError(seed)
        run_seed(seed)
    if a.merge:merge()
if __name__=='__main__':main()
