"""Frozen Consensus external validation and matched Defra component experiments.

Only this new suite is writable. Legacy independent controls are verified from
their authoritative delivered CSVs rather than scientifically re-fitted.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
TMP=ROOT/'tmp/consensus_suite_20261202/external'
TMP.mkdir(parents=True,exist_ok=True)
for key in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER','TORCH_HOME','HF_HOME']:
    os.environ[key]=str(TMP)
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'tools/supplemental_pydeps'),str(ROOT/'tools/ems_figure_pydeps'),str(ROOT/'code/supplemental_20261030'),str(ROOT/'code/rerun_20261202'),str(ROOT/'code/consensus_suite_20261202')]
import argparse, copy, hashlib, json, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import common, models, fields, defra
import external_ceads_domain as ceads

VERSION='Ours-L2-Consensus'
VARIANTS=['full','no_softimpute','uniform_stack','no_crossfit','no_joint_projection','without_mf','without_l2','mix_then_project','equal_scales']
CORE=None

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');temp.replace(path)
def now():return datetime.now(timezone.utc).isoformat()
def directory(domain):return ROOT/'outputs/consensus_suite_20261202'/domain
def ensure(out):
    for name in ['inputs','protocol','records','workbooks','predictions','diagnostics','tables','verification','nested_splits']:(out/name).mkdir(parents=True,exist_ok=True)
def schema_for(domain):
    if domain=='defra':
        # Read the sealed, source-verified 2019--2023 schema. No refitting or
        # current-test-based feature/vocabulary selection is performed.
        construction=json.loads((defra.OUT/'inputs/construction.json').read_text())
        for name,digest in construction['raw_source_sha256'].items():assert sha(ROOT/name)==digest
        return defra.load_schema()
    return ceads.load()
def tasks(domain,schema):
    if domain=='defra':
        return [(p,s,defra.masks(schema,p,s)) for p in defra.PROTOCOLS for s in (defra.SEEDS if p=='random_20pct' else defra.SEEDS[:5])]
    return [(p,s,m) for s in ceads.SEEDS for p,m in ceads.old.protocol_masks(schema,s).items()]
def split(domain,schema,test,fit=None):
    return common.split_data(schema,test,fit_mask=fit) if domain=='defra' else ceads.bundle(schema,test,fixed=fit)
def projection(domain):
    if domain=='defra':return common.fixed_projection
    def project(b,pred):
        out,diag=ceads.project(b,pred)
        diag=diag.copy();diag['status']=np.where(diag.feasible & (diag.max_relative_linear_residual<=1e-5),'pass','review')
        diag['closure_error']=diag.max_relative_linear_residual
        return out,diag
    return project
def sources(domain):
    names=[Path(__file__),Path(common.__file__),Path(models.__file__),ROOT/'code/ecowaste_core.py',ROOT/'code/run_experiment.py',ROOT/'code/run_topvenue_method_comparison.py']
    names += list((ROOT/'code/consensus_suite_20261202').glob('suite_core.py'))
    names += list((ROOT/'code/consensus_suite_20261202').glob('ablation_controls.py'))
    names += [ROOT/'code/model_improvement_20261202/nrmse_v5/newconsensus.py']
    if domain=='defra':names += [Path(defra.__file__),Path(defra.original.__file__),*defra.original.RAW_DIR.glob('*.csv')]
    else:names += [Path(ceads.__file__),Path(ceads.old.__file__),*(ROOT/'data/raw/ceads').glob('*.xlsx')]
    return {str(p.relative_to(ROOT)):sha(p) for p in names}
def input_snapshot(domain,schema,out):
    schema.raw_values.to_csv(out/'inputs/source_unit_workbook.csv.gz',index=False,float_format='%.17g',compression='gzip')
    schema.city.to_csv(out/'inputs/public_metadata.csv',index=False,float_format='%.17g')
    schema.context.to_csv(out/'inputs/public_context.csv',index=False,float_format='%.17g')
    schema.codebook.to_csv(out/'inputs/feature_dictionary.csv',index=False)
    return {p.name:sha(p) for p in (out/'inputs').glob('*') if p.is_file()}
def prepare(domain):
    out=directory(domain);ensure(out);schema=schema_for(domain);input_hashes=input_snapshot(domain,schema,out)
    rows=[]
    for protocol,seed,test in tasks(domain,schema):
        b=split(domain,schema,test);stem=f'{protocol}_{seed}'
        old=np.load(ROOT/f'outputs/rerun_20261202/{domain}/protocol'/ (f'{stem}/masks.npz' if domain=='defra' else f'{stem}.npz'))
        old_test=old['test' if domain=='defra' else 'test_mask'];assert np.array_equal(test,old_test),(domain,stem)
        np.savez_compressed(out/f'protocol/{stem}_masks.npz',test=test,fixed=b.fixed_mask)
        b.transforms.to_csv(out/f'protocol/{stem}_preprocessing.csv',index=False,float_format='%.17g')
        assert not (b.fixed_mask & b.test_mask).any()
        assert np.isnan(b.data.model_values[test]).all()
        rows.append(dict(protocol=protocol,seed=seed,test_cells=int(test.sum()),fixed_cells=int(b.fixed_mask.sum()),test_sha256=array_sha(test),fixed_sha256=array_sha(b.fixed_mask),model_input_sha256=array_sha(b.data.model_values)))
    ablation_tasks=[]
    if domain=='defra':
        for seed in defra.SEEDS[:5]:
            test=defra.masks(schema,'ablation_random_20pct',seed);b=split(domain,schema,test)
            old=np.load(ROOT/f'outputs/rerun_20261202/defra/protocol/ablation_random_20pct_{seed}/masks.npz')
            assert np.array_equal(test,old['test'])
            np.savez_compressed(out/f'protocol/ablation_random_20pct_{seed}_masks.npz',test=test,fixed=b.fixed_mask)
            ablation_tasks.append(dict(protocol='ablation_random_20pct',seed=seed,test_sha256=array_sha(test),fixed_sha256=array_sha(b.fixed_mask),test_cells=int(test.sum())))
    dump(out/'protocol/input_preflight.json',dict(status='prepared_no_scores',prepared_at=now(),domain=domain,rows=len(schema.city),features=len(schema.features),input_hashes=input_hashes,tasks=rows,ablation_tasks=ablation_tasks,
        primary_model=VERSION,display_name='Ours',model_selection='fixed 0.5/0.5; no external-test tuning',
        context_policy='Existing domain public identifiers and context only; no target-derived domain grouping added.',
        domain_operator='city common simplex/bounds' if domain=='defra' else 'existing coupled CEADs yearly accounting, fixed shares, nonnegative carbon/energy, derived free ratios; public national totals retained',
        common_core='original L2 four experts, inner and outer squared gates, rank30 validation blend, plus exact two-sweep five-tree MissForest. Project each branch, average continuous predictions 0.5/0.5 in fitted normalized coordinates, project again.',
        ceads_difference='Replaces legacy three-expert CEADs head with actual common L2/MissForest core; schema/partial masks/domain accounting constraints remain identical.' if domain=='ceads' else None))
    print('PREPARED',domain,len(rows),'tasks; no external scores inspected',flush=True)
    return schema

def delivery_metrics(domain,b,values):
    fixed_delta=float(np.max(abs(values[b.fixed_mask]-b.original_values[b.fixed_mask])))
    physical=values/b.transforms.percent_divisor.to_numpy()[None,:]
    delivered=common.to_normalized(b,physical)
    if not np.isfinite(delivered).all() or fixed_delta:raise AssertionError('Nonfinite export or fixed observations changed')
    e=delivered[b.test_mask]-b.truth_norm[b.test_mask]
    if domain=='defra':
        diag=common.audit_physical(b,physical)
        fails=int(((diag.status!='pass') & diag.feasible).sum())
        maxerr=float(diag.loc[diag.feasible,'closure_error'].max())
    else:
        rows=[]
        for p in ceads.plan_projection(b):
            block=physical[np.ix_(p['rows'],p['cols'])].ravel()
            err=float(np.max(abs(p['A']@block-p['rhs'])/np.maximum(abs(p['rhs']),1),initial=0))
            rows.append(dict(year=p['year'],feasible=p['feasible'],closure_error=err,status='pass' if p['feasible'] and err<=1e-5 else 'review',reason=p['reason']))
        diag=pd.DataFrame(rows);fails=int(((diag.status!='pass') & diag.feasible).sum());maxerr=float(diag.loc[diag.feasible,'closure_error'].max()) if diag.feasible.any() else 0.
    metric=dict(mae_norm=float(np.mean(abs(e))),rmse_norm=float(np.sqrt(np.mean(e*e))),test_cells=int(b.test_mask.sum()),fixed_cells=int(b.fixed_mask.sum()),fixed_delta=fixed_delta,
                feasible_groups=int(diag.feasible.sum()),infeasible_groups=int((~diag.feasible).sum()),feasible_failures=fails,max_feasible_closure_error=maxerr)
    return delivered,metric,diag

def baseline_records(domain,schema):
    out=directory(domain);plan=json.loads((out/'protocol/frozen_plan.json').read_text())
    approved={(p,s):m for p,s,m in tasks(domain,schema)};records=[]
    old_out=ROOT/f'outputs/rerun_20261202/{domain}'
    checked_sources={}
    for path in sorted((old_out/'records').glob('*.json')):
        r=json.loads(path.read_text(encoding='utf8'));key=(r.get('protocol'),r.get('seed'))
        if key not in approved or r.get('method','').startswith('Ours') or r.get('variant') is not None:continue
        assert r['status']=='complete'
        for name,digest in r['source_hashes'].items():
            if name not in checked_sources:checked_sources[name]=sha(ROOT/name)
            assert checked_sources[name]==digest,('Changed baseline source',name)
        workbook=old_out/r['workbook'] if domain=='defra' else ROOT/r['workbook']
        assert sha(workbook)==r['workbook_sha256']
        b=split(domain,schema,approved[key]);frame=pd.read_csv(workbook,float_precision='round_trip');values=frame[schema.features].to_numpy(float)
        _,metric,diag=delivery_metrics(domain,b,values)
        for name in ['mae_norm','rmse_norm']:assert abs(metric[name]-r['metrics'][name])<1e-10,(path,name,metric[name],r['metrics'][name])
        assert metric['feasible_failures']==0
        records.append(dict(status='verified_immutable_control',protocol=r['protocol'],seed=r['seed'],method=r['method'],display_name=r['method'],primary_model=False,
                            metrics=metric,original_record=str(path.relative_to(ROOT)),original_record_sha256=sha(path),workbook=str(workbook.relative_to(ROOT)),workbook_sha256=sha(workbook),
                            frozen_suite_plan_sha256=sha(out/'protocol/frozen_plan.json')))
    expected=305 if domain=='defra' else 140
    assert len(records)==expected,(domain,len(records),expected)
    dump(out/'verification/immutable_controls.json',dict(status='passed',verified_at=now(),record_count=len(records),scope='Same mathematical controls and exact same source/masks; authoritative CSVs independently reread; no old Ours rows included',records=records))
    return records

def freeze(domain):
    out=directory(domain);ensure(out)
    if not (ROOT/'code/consensus_suite_20261202/suite_core.py').exists():raise RuntimeError('Shared core not available')
    plan_path=out/'protocol/frozen_plan.json'
    preflight=json.loads((out/'protocol/input_preflight.json').read_text())
    plan=dict(frozen_at=now(),status='frozen_before_consensus_external_scoring',domain=domain,source_hashes=sources(domain),input_preflight_sha256=sha(out/'protocol/input_preflight.json'),
              primary_model=VERSION,display_name='Ours',tasks=preflight['tasks'],expected_primary_exports=len(preflight['tasks']),
              exact_mask_reuse=True,truth_clipping=False,target_filtering=False,threads=1,gpu=False,context_policy=preflight['context_policy'],domain_operator=preflight['domain_operator'],
              comparison_policy='All non-Ours independent baseline methods retained; original Ours variants archived only.',
              ablation_variants=VARIANTS if domain=='defra' else [],ablation_tasks=preflight.get('ablation_tasks',[]),expected_ablation_exports=45 if domain=='defra' else 0)
    if plan_path.exists():
        old=json.loads(plan_path.read_text());assert old['source_hashes']==plan['source_hashes'];return old
    dump(plan_path,plan);print('FROZEN',domain,len(preflight['tasks']),'primary exports',flush=True);return plan

def fold_for_ceads(schema,test,fit_mask=None):return ceads.bundle(schema,test,fixed=fit_mask)
def predict(domain,b,seed,variant='full'):
    import suite_core
    kwargs={} if domain=='defra' else dict(projection=projection(domain),fold_factory=fold_for_ceads)
    raw,unc,logs,trace=suite_core.predict(b,seed,variant=variant,**kwargs)
    pred,diag=suite_core.project(b,raw,variant=variant,**({'projection':projection(domain)} if domain=='ceads' else {}))
    return raw,unc,logs,trace,pred,diag

def probe(domain):
    """Outer-label perturbation probe; never calculate an external error score."""
    schema=schema_for(domain);protocol,seed,test=tasks(domain,schema)[0];b=split(domain,schema,test)
    raw,unc,_,trace,pred,_=predict(domain,b,seed+17)
    changed=copy.deepcopy(schema);values=changed.raw_values.to_numpy(float).copy()
    values[test]=np.nan_to_num(values[test],nan=0)*1.7+.1234567
    changed.raw_values=pd.DataFrame(values,columns=changed.features)
    bb=split(domain,changed,test);raw2,unc2,_,_,pred2,_=predict(domain,bb,seed+17)
    checks=dict(identical_transforms=np.array_equal(b.transforms.to_numpy(),bb.transforms.to_numpy()),identical_model_inputs=np.array_equal(b.data.model_values,bb.data.model_values,equal_nan=True),
                identical_raw=np.array_equal(raw,raw2),identical_uncertainty=np.array_equal(unc,unc2),identical_projected=np.array_equal(pred,pred2))
    assert all(checks.values()),checks
    report=dict(status='passed_no_test_scores',domain=domain,protocol=protocol,seed=seed,checks=checks,source_hashes=sources(domain),raw_sha256=array_sha(raw),prediction_sha256=array_sha(pred))
    dump(directory(domain)/'verification/hidden_label_probe.json',report);print('PROBE PASSED',domain,checks,flush=True)

def run_one(domain,schema,protocol,seed,test,variant='full',ablation=False):
    import suite_core
    out=directory('defra_ablation' if ablation else domain);ensure(out)
    plan=json.loads((directory(domain)/'protocol/frozen_plan.json').read_text());version=plan['source_hashes']
    assert sources(domain)==version,('Source changed since freeze',domain)
    stem=f'{protocol}_{seed}_{variant}';record_path=out/f'records/{stem}.json'
    if record_path.exists():
        prior=json.loads(record_path.read_text());assert prior['source_hashes']==version and prior['status']=='complete';return prior
    start=time.perf_counter();b=split(domain,schema,test)
    np.savez_compressed(out/f'protocol/{stem}_masks.npz',test=test,fixed=b.fixed_mask)
    b.transforms.to_csv(out/f'protocol/{stem}_preprocessing.csv',index=False,float_format='%.17g')
    raw,unc,logs,trace,pred,_=predict(domain,b,seed+17,variant)
    trace_artifacts=suite_core.save_trace(out/f'nested_splits/{stem}',trace)
    workbook=out/f'workbooks/{stem}.csv.gz'
    common.export_frame(b,pred).to_csv(workbook,index=False,float_format='%.17g',compression='gzip')
    values=pd.read_csv(workbook,float_precision='round_trip')[schema.features].to_numpy(float)
    delivered,metric,diag=delivery_metrics(domain,b,values)
    if variant!='no_joint_projection':assert metric['feasible_failures']==0,(stem,metric)
    diag.to_csv(out/f'diagnostics/{stem}.csv',index=False,float_format='%.17g')
    payload=out/f'predictions/{stem}.npz';np.savez_compressed(payload,raw=raw,uncertainty=unc,delivered=delivered)
    result=dict(status='complete',domain=domain,protocol=protocol,seed=seed,model_seed=seed+17,method=VERSION,display_name='Ours',final_primary=VERSION,variant=variant,
                source_hashes=version,frozen_plan_sha256=sha(directory(domain)/'protocol/frozen_plan.json'),mask_sha256=array_sha(test),
                workbook=str(workbook.relative_to(ROOT)),workbook_sha256=sha(workbook),predictions=str(payload.relative_to(ROOT)),predictions_sha256=sha(payload),
                trace_artifacts=trace_artifacts,metrics=metric,selection=logs,expected_closure_failure=variant=='no_joint_projection',elapsed_seconds=time.perf_counter()-start,completed_at=now())
    dump(record_path,result);dump(out/f'progress/worker_{os.getpid()}.json',dict(last_completed=stem,elapsed_seconds=result['elapsed_seconds'],completed_records=len(list((out/'records').glob('*.json'))),updated_at=now()))
    print('DONE',domain,stem,f'{result["elapsed_seconds"]:.2f}s',f'NMAE={metric["mae_norm"]:.8f}',f'NRMSE={metric["rmse_norm"]:.8f}',flush=True)
    return result

def summarize(domain,ablation=False,verify=False):
    out=directory('defra_ablation' if ablation else domain);schema=schema_for(domain)
    plan=json.loads((directory(domain)/'protocol/frozen_plan.json').read_text());records=[json.loads(p.read_text()) for p in sorted((out/'records').glob('*.json'))]
    expected=45 if ablation else plan['expected_primary_exports'];assert len(records)==expected,(len(records),expected)
    all_records=records if ablation else records+baseline_records(domain,schema)
    frame=pd.DataFrame([{**{k:r.get(k,'full') for k in ['protocol','seed','method','variant','display_name']},**r['metrics'],
                         'provenance':'fresh_consensus_fit' if r['method']==VERSION else 'verified_immutable_control'} for r in all_records])
    frame.to_csv(out/'tables/by_seed.csv',index=False,float_format='%.17g')
    keys=['protocol','method','variant','display_name'];nums=[c for c in records[0]['metrics']]
    summary=frame.groupby(keys,as_index=False)[nums].agg(['mean','std']);summary.columns=['_'.join(c).rstrip('_') for c in summary.columns]
    summary=summary.merge(frame.groupby(keys,as_index=False).size().rename(columns={'size':'seeds'}),on=keys)
    summary.to_csv(out/'tables/summary.csv',index=False,float_format='%.17g')
    if not verify:return
    verification=[];maxerror=0.
    for r in records:
        assert r['source_hashes']==plan['source_hashes']==sources(domain)
        path=ROOT/r['workbook'];assert sha(path)==r['workbook_sha256']
        mask=np.load(out/f'protocol/{r["protocol"]}_{r["seed"]}_{r["variant"]}_masks.npz');b=split(domain,schema,mask['test'])
        assert np.array_equal(mask['fixed'],b.fixed_mask)
        values=pd.read_csv(path,float_precision='round_trip')[schema.features].to_numpy(float)
        pred,metric,diag=delivery_metrics(domain,b,values)
        for name,value in metric.items():
            difference=abs(float(value)-r['metrics'][name]);maxerror=max(maxerror,difference);assert difference<1e-10,(r['workbook'],name,difference)
        arrays=np.load(ROOT/r['predictions']);assert np.array_equal(arrays['delivered'],pred)
        for art in r['trace_artifacts'].values():assert sha(ROOT/art['path'])==art['sha256']
        trace=json.loads((ROOT/r['trace_artifacts']['trace']['path']).read_text());payload=np.load(ROOT/r['trace_artifacts']['arrays']['path'])
        for event in trace['validation_events']:
            fit=payload[event['fit']['npz']];held=payload[event['heldout_test']['npz']];val=payload[event['validation']['npz']]
            assert not (fit&held).any() and not(val&held).any()
            assert bool((fit&val).any())==(r['variant']=='no_crossfit')
        verification.append(dict(record=r['workbook'],source_hashes=True,exact_mask=True,delivered_csv_rescored=True,fixed_delta=metric['fixed_delta'],feasible_failures=metric['feasible_failures']))
    report=dict(status='passed',verified_at=now(),domain=domain,expected_exports=expected,saved_workbooks_rescored=len(records),max_metric_difference=maxerror,source_hashes_unchanged=True,
                fixed_observations_unchanged=True,expected_no_joint_projection_failures_only=all(v['feasible_failures']==0 for v,r in zip(verification,records) if r['variant']!='no_joint_projection'),records=verification)
    dump(out/'verification/independent_rescore.json',report);print('VERIFIED',domain,'ablation' if ablation else 'external',len(records),'delivered Consensus workbooks',flush=True)

def run(domain,ablation=False,shards=1,shard_index=0,skip_summary=False):
    plan=freeze(domain);schema=schema_for(domain)
    if shards<1 or not 0<=shard_index<shards:raise ValueError('Invalid task shard')
    job_tasks=[]
    if ablation:
        for seed in defra.SEEDS[:5]:
            test=defra.masks(schema,'ablation_random_20pct',seed)
            for variant in VARIANTS:job_tasks.append(('ablation_random_20pct',seed,test,variant,True))
    else:
        job_tasks=[(protocol,seed,test,'full',False) for protocol,seed,test in tasks(domain,schema)]
    assigned=[task for i,task in enumerate(job_tasks) if i%shards==shard_index]
    print('WORKER',domain,'ablation' if ablation else 'primary',shard_index,'of',shards,'assigned',len(assigned),'pid',os.getpid(),flush=True)
    for protocol,seed,test,variant,is_ablation in assigned:run_one(domain,schema,protocol,seed,test,variant,is_ablation)
    if not skip_summary:summarize(domain,ablation,True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--domain',choices=['defra','ceads'],required=True);ap.add_argument('--prepare',action='store_true');ap.add_argument('--probe',action='store_true');ap.add_argument('--freeze',action='store_true');ap.add_argument('--ablation',action='store_true');ap.add_argument('--with-ablation',action='store_true');ap.add_argument('--verify',action='store_true');ap.add_argument('--shards',type=int,default=1);ap.add_argument('--shard-index',type=int,default=0);ap.add_argument('--skip-summary',action='store_true');args=ap.parse_args()
    with threadpool_limits(limits=1):
        if args.prepare:prepare(args.domain)
        elif args.probe:probe(args.domain)
        elif args.freeze:freeze(args.domain)
        elif args.verify:summarize(args.domain,args.ablation,True)
        else:
            run(args.domain,args.ablation,args.shards,args.shard_index,args.skip_summary)
            if args.with_ablation:
                if args.domain!='defra' or args.ablation:raise ValueError('with-ablation only applies after primary Defra')
                run('defra',True,args.shards,args.shard_index,args.skip_summary)

if __name__=='__main__':main()
