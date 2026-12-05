"""Stage2: four prospectively fixed reference-relaxation candidates."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time,gc
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'outputs/adaptive_revision_20261205/relaxation_development'
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
import training_data as data
import router,relaxation
np=data.np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def write(p,d):
    p=Path(p).resolve();router.need(p.is_relative_to(OUT),'Stage2 namespace only');p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False,default=default);f.write('\n')
def prepare():
    prior=ROOT/'outputs/adaptive_revision_20261205/independent_numeric_audit/audit.json';d=read(prior)
    router.need(d['status']=='passed','Stage1 true independent result required')
    plan={'status':'stage2_training_menu_locked_before_CV','tasks':data.list_tasks(),'candidate_count':4,'heads':11,
        'lambda_proposals':[0.,1.],'fit_views':['both','auto'],'auto_menu':list(relaxation.VIEWS),
        'reference':'The prior Full algorithm fitted afresh on each routing-training subset, including its original parent-any-empty and penalized-J reference-generation policy. No prior final prediction is reused.',
        'update':'One final simplex weight vector per group; warm rows may relax from stable reference toward a weaker-ridge proposal; cold rows keep reference.',
        'alpha':'Inner held-row common-pool endpoint calculation proposes alpha. It is only a linearized proposal, not a claimed post-native convex/global optimum. Actual complete City native MAE and MSE must both pass against the explicit reference; failure returns alpha0.',
        'fit_cap':'After outer-training refit, alpha cannot exceed its OOF proposal and must pass actual unpenalized MAE/MSE versus refit reference. Final cross-group guard fails safely to the complete reference.',
        'selection':'Four candidate complete operators evaluated on five outer routing folds over all15 historical tasks. No held-row y enters route/alpha/view/acceptance selection. Macro mean MAE and mean RMSE both must not worsen prior actual Full.',
        'source':'All15 historical meta banks only; all fields/seeds retained. No released formal25 masks/outcomes or field-specific exceptions.',
        'phase1_retained':True,'new_expert_fits':0,'new_confirm_masks':0,'cold_global_search_added':False}
    write(OUT/'plan.json',plan)
    paths=[Path(__file__),HERE/'relaxation.py',HERE/'router.py',HERE/'training_data.py',OUT/'plan.json',prior]
    write(OUT/'freeze.json',{'status':'stage2_source_fixed_before_CV','source_sha256':{rel(p):sha(p) for p in paths}})
    return {'status':'prepared','candidates':4,'freeze_sha256':sha(OUT/'freeze.json')}
def check():
    for p,h in read(OUT/'freeze.json')['source_sha256'].items():router.need(sha(ROOT/p)==h,'Stage2 source changed: '+p)
    peer=read(OUT/'independent_review/preflight.json');router.need(peer['status']=='passed' and all(x['passed'] for x in peer['checks']),'Actual stage2 preflight required')
    router.need(peer['relaxation_source_sha256']==sha(HERE/'relaxation.py'),'Current stage2 source peer')
def run(shards,index):
    check();_,rt,_=data._runtime()
    for i,task in enumerate(data.list_tasks()):
        if i%shards!=index:continue
        folder=OUT/'tasks'/task['stem'];router.need(not folder.exists(),'Existing stage2 attempt preserved')
        folder.mkdir(parents=True);write(folder/'started.json',{'task':task,'freeze_sha256':sha(OUT/'freeze.json')})
        began=time.perf_counter();p=data.load_problem(task,11)
        with data.threadpool_limits(limits=1),rt.solver.NativeResidualRecovery(rt.f.common) as recovery:
            out=relaxation.evaluate(p)
        previous=ROOT/'outputs/adaptive_revision_20261205/training_tasks'/task['stem']/'validation_predictions.npz'
        with np.load(previous,allow_pickle=False) as z:
            old=z['previous_Full'].copy();uniform=z['H11_uniform'].copy();router.need(np.array_equal(p['y'],z['routing_targets']),'Exact previous target pool')
        # Each outer reference must independently reproduce the prior exact route.
        any_routes=next(iter(out.values()))['routes'];refs={f:v['reference'] for f,v in any_routes.items()};zeros={f:np.zeros(len(p['groups'])) for f in refs}
        ref_pred,_=relaxation.predict(p,refs,refs,zeros,p['folds'])
        router.need(np.array_equal(old,ref_pred),'Stable reference replay differs from prior actual operator')
        arrays={'routing_targets':p['y'],'routing_row':p['row'],'routing_group':p['group'],'routing_view':p['view'],'routing_event_warm':p['event_warm'],'reference':ref_pred,'H11_uniform':uniform}
        metrics=[];records={}
        for (lam,vp),v in out.items():
            name=f'lambda{lam}_{vp}';arrays[name]=v['prediction'];metrics.append({'stem':task['stem'],'protocol':task['protocol'],'name':name,**v['risk']});records[name]={'routes':v['routes'],'projection':v['projection']}
        for name,a in [('reference',ref_pred),('H11_uniform',uniform)]:metrics.append({'stem':task['stem'],'protocol':task['protocol'],'name':name,**router.risk(p['y'],a)})
        with (folder/'predictions.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        write(folder/'metrics.json',{'rows':metrics});write(folder/'routes.json',records)
        write(folder/'complete.json',{'status':'complete_stage2_nested_CV','task':task,'freeze_sha256':sha(OUT/'freeze.json'),'source_sha256':data.pins(p)|{rel(previous):sha(previous)},
            'outputs':{rel(q):sha(q) for q in folder.iterdir() if q.is_file()},'reference_previous_byte_equal':True,'new_expert_fits':0,'native_recovery_events':recovery.events,'elapsed_seconds':time.perf_counter()-began})
        print('COMPLETE',task['stem'],round(time.perf_counter()-began,2),flush=True);del p,out;gc.collect()
def summarize():
    check();rows=[];pins={}
    for t in data.list_tasks():
        folder=OUT/'tasks'/t['stem'];d=read(folder/'complete.json');router.need(d['status']=='complete_stage2_nested_CV','Complete15 required')
        for p,h in d['outputs'].items():router.need(sha(ROOT/p)==h,'Stage2 output changed')
        pins[rel(folder/'complete.json')]=sha(folder/'complete.json');rows+=read(folder/'metrics.json')['rows']
    router.need(len(rows)==90,'Exact15x6 stage2 rows')
    agg=[]
    for name in sorted(set(x['name'] for x in rows)):
        part=[x for x in rows if x['name']==name];rat=[]
        for x in part:
            u=next(q for q in rows if q['stem']==x['stem'] and q['name']=='H11_uniform');rat.append(.5*x['MAE']/u['MAE']+.5*x['RMSE']/u['RMSE'])
        agg.append({'name':name,'tasks':len(part),'mean_MAE':float(np.mean([x['MAE'] for x in part])),'mean_RMSE':float(np.mean([x['RMSE'] for x in part])),
            'mean_MSE':float(np.mean([x['MSE'] for x in part])),'balanced_score':float(np.mean(rat))})
    ref=next(x for x in agg if x['name']=='reference')
    ok=[x for x in agg if x['name'] not in ('reference','H11_uniform') and x['mean_MAE']<=ref['mean_MAE']+1e-12 and x['mean_RMSE']<=ref['mean_RMSE']+1e-12]
    ok.sort(key=lambda x:(round(x['balanced_score'],8),'auto' in x['name'],x['name']))
    write(OUT/'development_summary.json',{'status':'complete_stage2_pending_independent_numeric_audit','rows':rows,'aggregate':agg,'provisional_selection':ok[0] if ok else None,
        'acceptable':ok,'reference':ref,'source_sha256':pins,'freeze_sha256':sha(OUT/'freeze.json'),'new_confirmation_results':0})
    return {'status':'complete_stage2_pending_independent_numeric_audit','selection':ok[0] if ok else None,'reference':ref}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','summarize']);p.add_argument('--shards',type=int,default=4);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':print(json.dumps(prepare()))
    elif a.action=='run':run(a.shards,a.index)
    else:print(json.dumps(summarize()))
