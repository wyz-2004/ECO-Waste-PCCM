"""Training-only, cross-fitted risk-adaptive continuous routing.

The loss penalty proposes weights. Unpenalized held-row MAE/MSE accept them.
No outer response, score file, protocol name or field name enters selection.
"""
from pathlib import Path
import os,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
for p in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps']:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import numpy as np
LAMBDAS=(0.,.1,1.,10.)
FIT_VIEWS=('both','pattern_only','source_only')
STEPS=512
TOL=1e-12
MIN_EVENTS=8
MIN_ROWS=3
MIN_RELATIVE_GAIN=1e-6

def simplex(x):
    order=np.sort(x,axis=-1)[...,::-1];c=np.cumsum(order,axis=-1)-1
    ix=np.arange(1,x.shape[-1]+1);rho=np.sum(order-c/ix>0,axis=-1)-1
    theta=np.take_along_axis(c,rho[...,None],axis=-1)[...,0]/(rho+1)
    w=np.maximum(x-theta[...,None],0.);return w/w.sum(axis=-1,keepdims=True)

def route_groups(problem):
    G=len(problem['groups']);warm=np.asarray(problem['event_warm'],bool)
    need(warm.shape==problem['y'].shape,'Warm-event shape')
    return np.where(warm,problem['group'],G),G+1

def need(ok,msg):
    if not bool(ok):raise ValueError(msg)

def view_mask(problem,policy):
    need(policy in FIT_VIEWS,'View policy')
    if policy=='both':return np.ones(len(problem['y']),bool)
    name='pattern_matched' if policy=='pattern_only' else 'source_family'
    need(name in problem['views'],'Both declared view names required')
    return problem['view']==problem['views'].index(name)

def risk(y,p):
    need(len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all(),'Finite supported risk')
    e=p-y;s=e*e;need(np.isfinite(s).all(),'Finite squared error')
    mse=float(np.mean(s));return {'n':len(y),'MAE':float(np.mean(abs(e))),'MSE':mse,'RMSE':float(np.sqrt(mse))}

def safe_risk(y,p):return None if len(y)==0 else risk(y,p)

def joint_ok(value,baseline):
    return value is not None and baseline is not None and all(
        value[k]<=baseline[k]+TOL*max(1.,abs(baseline[k])) for k in ('MAE','MSE'))

def balanced(value,baseline):
    need(value is not None and baseline is not None,'Supported score')
    return .5*value['MAE']/max(1e-12,baseline['MAE'])+.5*value['RMSE']/max(1e-12,baseline['RMSE'])

def fit_grid(problem,training_rows,policy):
    """Fit all four penalties together; label access is restricted to rows."""
    X,y=problem['X'],problem['y'];rg,G=route_groups(problem);H=X.shape[1]
    train=np.isin(problem['row'],np.asarray(training_rows))&view_mask(problem,policy)
    counts=np.bincount(rg[train],minlength=G);distinct=np.zeros(G,int)
    gram=np.zeros((G,H,H));cross=np.zeros((G,H));d=np.zeros(G)
    scale=max(1.,float(np.max(abs(X[train]),initial=0.)),float(np.max(abs(y[train]),initial=0.)))
    for g in np.flatnonzero(counts):
        m=train&(rg==g);distinct[g]=len(np.unique(problem['row'][m]));x=X[m]/scale;z=y[m]/scale
        gram[g]=x.T@x/len(z);cross[g]=x.T@z/len(z);d[g]=np.mean((x-x.mean(axis=1)[:,None])**2)
    eligible=(counts>=MIN_EVENTS)&(distinct>=MIN_ROWS)
    weights=np.full((len(LAMBDAS),G,H),1/H);prior=np.zeros(H);prior[0]=1.
    ids=np.flatnonzero(eligible)
    if len(ids):
        penalty=np.asarray(LAMBDAS)[:,None]*d[ids][None,:]
        A=gram[ids][None,:,:,:]+penalty[:,:,None,None]*np.eye(H)[None,None,:,:]
        b=cross[ids][None,:,:]+penalty[:,:,None]*prior[None,None,:]
        largest=np.linalg.eigvalsh(A)[...,-1];active=largest>0
        w=np.full_like(b,1/H)
        for _ in range(STEPS):
            gradient=np.einsum('lgij,lgj->lgi',A,w)-b
            step=np.divide(gradient,largest[...,None],out=np.zeros_like(gradient),where=active[...,None])
            w=simplex(w-step)
        weights[:,ids,:]=w
    need(np.isfinite(weights).all() and np.min(weights)>=0 and np.allclose(weights.sum(axis=-1),1.,rtol=0,atol=1e-12),'Simplex grid')
    return {'weights':weights,'eligible':eligible,'counts':counts,'distinct_rows':distinct,'fit_view':policy}

def event_prediction(problem,weights):
    rg,_=route_groups(problem);return np.einsum('nh,nh->n',problem['X'],weights[rg])

def actual_prediction(problem,routes,row_folds):
    """Full-state City native correction, never an event-only closure claim."""
    model,safe=problem['model'],problem['safe'];G=len(problem['groups']);pred=[];maxchange=0.
    need(len(row_folds)==problem['n_rows'],'Row assignment shape')
    for context in problem['contexts']:
        view=context['view'];states=context['common_states'];raw=states[0].copy()
        warm=view['safe'].fixed_mask.any(axis=1)
        for g,cols in enumerate(problem['columns']):
            w=np.stack([routes[int(f)]['weights'][g if warm[r] else G] for r,f in enumerate(row_folds)])
            raw[:,cols]=np.einsum('rh,hrc->rc',w,states[:,:,cols])
        physical=model.common.to_physical(safe,raw)
        own=model.common.to_normalized(view['safe'],physical)
        own[view['safe'].fixed_mask]=view['safe'].data.model_values[view['safe'].fixed_mask]
        corrected=model._call(model.common.fixed_projection,view['safe'],own)
        corrected[view['safe'].fixed_mask]=view['safe'].data.model_values[view['safe'].fixed_mask]
        canonical=model.common.to_normalized(safe,model.common.to_physical(view['safe'],corrected))
        rr,cc=context['rows'],context['fields'];p=canonical[rr,cc]
        need(np.isfinite(p).all(),'Actual native prediction finite')
        maxchange=max(maxchange,float(np.max(abs(p-raw[rr,cc]),initial=0.)));pred.append(p)
    return np.concatenate(pred),{'native_calls':len(problem['contexts']),'max_projection_change':maxchange}

def uniform_route(problem):
    _,G=route_groups(problem);return {'weights':np.full((G,problem['X'].shape[1]),1/problem['X'].shape[1])}

def inner_workspace(problem,training_rows):
    """Reusable OOF grids; all fit/selection labels stay in training_rows."""
    train_rows=np.asarray(training_rows,int);folds=np.asarray(problem['folds'],int)
    active=sorted(set(folds[train_rows].tolist()));need(len(active)>=2,'At least two routing folds')
    oof={};fitted={};final={};baseline=problem['X'].mean(axis=1)
    for policy in FIT_VIEWS:
        P=np.tile(baseline,(len(LAMBDAS),1));byfold={}
        for f in active:
            own=train_rows[folds[train_rows]!=f];grid=fit_grid(problem,own,policy);byfold[f]=grid
            held=np.isin(problem['row'],train_rows[folds[train_rows]==f])
            rg,_=route_groups(problem)
            P[:,held]=np.einsum('nh,lnh->ln',problem['X'][held],grid['weights'][:,rg[held],:])
        oof[policy]=P;fitted[policy]=byfold;final[policy]=fit_grid(problem,train_rows,policy)
    baseline_actual,receipt=actual_prediction(problem,{0:uniform_route(problem)},np.zeros(problem['n_rows'],int))
    return {'training_rows':train_rows,'active_folds':active,'oof':oof,'byfold':fitted,'final':final,
        'baseline_actual':baseline_actual,'baseline_receipt':receipt}

def select_route(problem,workspace,fit_policy='auto',cold_policy='global'):
    """Nested-CV selection plus OOF and fitted unpenalized risk guards."""
    need(fit_policy in ('both','auto') and cold_policy in ('uniform','global'),'Registered policy')
    rg,G=route_groups(problem);H=problem['X'].shape[1];groups=list(problem['groups'])+['response_free_global']
    train=np.isin(problem['row'],workspace['training_rows']);y=problem['y'];folds=np.asarray(problem['folds'],int)
    policies=FIT_VIEWS if fit_policy=='auto' else ('both',)
    selected=[None]*G;records=[]
    for g in range(G):
        m=train&(rg==g);base=safe_risk(y[m],workspace['baseline_actual'][m]);best=None
        if m.sum()>=MIN_EVENTS and len(np.unique(problem['row'][m]))>=MIN_ROWS and not(g==G-1 and cold_policy=='uniform'):
            for vp in policies:
                for li,lam in enumerate(LAMBDAS):
                    val=risk(y[m],workspace['oof'][vp][li,m]);ok=joint_ok(val,base);score=balanced(val,base)
                    records.append({'group':g,'view':vp,'lambda':lam,'OOF_risk':val,'baseline':base,'joint_pass':ok,'score':score})
                    base_score=balanced(base,base)
                    if not ok or score>=base_score-MIN_RELATIVE_GAIN*max(1.,abs(base_score)):continue
                    # Deterministic ties prefer fewer fitted-view sources and stronger shrinkage.
                    key=(score,2 if vp=='both' else 1,-lam,FIT_VIEWS.index(vp))
                    if best is None or key<best[0]:best=(key,vp,li)
            if best is not None:selected[g]=(best[1],best[2])
    oof_routes={f:uniform_route(problem) for f in workspace['active_folds']}
    # Held outer rows are present only as uniform predictions; they are never scored here.
    for f in set(folds.tolist())-set(oof_routes):oof_routes[f]=uniform_route(problem)
    final=uniform_route(problem)
    for g,choice in enumerate(selected):
        if choice is None:continue
        vp,li=choice;final['weights'][g]=workspace['final'][vp]['weights'][li,g]
        for f in workspace['active_folds']:oof_routes[f]['weights'][g]=workspace['byfold'][vp][f]['weights'][li,g]
    actual_oof,op=actual_prediction(problem,oof_routes,folds);oof_rejected=[]
    for g,choice in enumerate(selected):
        if choice is None:continue
        m=train&(rg==g)
        if not joint_ok(safe_risk(y[m],actual_oof[m]),safe_risk(y[m],workspace['baseline_actual'][m])):
            selected[g]=None;final['weights'][g]=1/H;oof_rejected.append(g)
    final_pred,fp=actual_prediction(problem,{0:final},np.zeros(problem['n_rows'],int));fit_rejected=[]
    for g,choice in enumerate(selected):
        if choice is None:continue
        m=train&(rg==g)
        if not joint_ok(safe_risk(y[m],final_pred[m]),safe_risk(y[m],workspace['baseline_actual'][m])):
            selected[g]=None;final['weights'][g]=1/H;fit_rejected.append(g)
    if fit_rejected or oof_rejected:
        final_pred,last=actual_prediction(problem,{0:final},np.zeros(problem['n_rows'],int));fp['native_calls']+=last['native_calls']
    # The registered City groups and row regimes do not overlap. Check actual final risk again.
    for g in range(G):
        m=train&(rg==g)
        if m.any():need(joint_ok(risk(y[m],final_pred[m]),risk(y[m],workspace['baseline_actual'][m])),'Final actual dual-risk guard')
    choices=[{'group':g,'name':groups[g],'view':c[0] if c else None,'lambda':LAMBDAS[c[1]] if c else None,
        'fallback_uniform':c is None,'training_events':int(np.sum(train&(rg==g)))} for g,c in enumerate(selected)]
    final.update({'choices':choices,'candidate_risks':records,'fit_view_policy':fit_policy,'cold_policy':cold_policy,
        'OOF_actual_guard_rejected':oof_rejected,'fitted_actual_guard_rejected':fit_rejected,
        'OOF_native':op,'final_native':fp,'training_rows':workspace['training_rows'].copy()})
    return final

def evaluate_nested(problem):
    """Five held-row folds evaluate the complete selection-and-guard operator."""
    folds=np.asarray(problem['folds'],int);routings={}
    configs=[(vp,cp) for vp in ('both','auto') for cp in ('uniform','global')]
    for vp,cp in configs:routings[(vp,cp)]={}
    for f in sorted(set(folds.tolist())):
        train=np.flatnonzero(folds!=f);ws=inner_workspace(problem,train)
        for vp,cp in configs:routings[(vp,cp)][f]=select_route(problem,ws,vp,cp)
        print('NESTED_FOLD_DONE',f,flush=True)
    output={}
    for config,routes in routings.items():
        pred,receipt=actual_prediction(problem,routes,folds)
        output[config]={'risk':risk(problem['y'],pred),'prediction':pred,'routes':routes,'projection':receipt}
    # Uniform and the previous operator use the identical event pool and coordinates.
    uniform,ur=actual_prediction(problem,{0:uniform_route(problem)},np.zeros(problem['n_rows'],int))
    return output,{'risk':risk(problem['y'],uniform),'prediction':uniform,'projection':ur}

def legacy_prediction(problem,routes,row_folds):
    """Previous Full applies each field route even to cold meta rows."""
    model,safe=problem['model'],problem['safe'];prediction=[];maximum=0.
    for context in problem['contexts']:
        v=context['view'];states=context['common_states'];raw=states[0].copy()
        for g,cols in enumerate(problem['columns']):
            w=np.stack([routes[int(f)]['weights'][g] for f in row_folds])
            raw[:,cols]=np.einsum('rh,hrc->rc',w,states[:,:,cols])
        own=model.common.to_normalized(v['safe'],model.common.to_physical(safe,raw))
        own[v['safe'].fixed_mask]=v['safe'].data.model_values[v['safe'].fixed_mask]
        z=model._call(model.common.fixed_projection,v['safe'],own)
        z[v['safe'].fixed_mask]=v['safe'].data.model_values[v['safe'].fixed_mask]
        common=model.common.to_normalized(safe,model.common.to_physical(v['safe'],z))
        rr,cc=context['rows'],context['fields'];p=common[rr,cc]
        need(np.isfinite(p).all(),'Previous Full finite')
        maximum=max(maximum,float(np.max(abs(p-raw[rr,cc]),initial=0.)));prediction.append(p)
    return np.concatenate(prediction),{'native_calls':len(problem['contexts']),'max_projection_change':maximum}

def evaluate_legacy(problem):
    """Evaluate the prior operator's actual branch and penalized guard in CV."""
    core=problem['core_module'];folds=np.asarray(problem['folds'],int);all_rows=np.arange(problem['n_rows'])
    empty=bool(np.any(~np.asarray(problem['parent_row_warm'],bool)));routes={};logs=[]
    for f in sorted(set(folds.tolist())):
        tr=all_rows[folds!=f];mask=np.isin(problem['row'],tr)
        route=core.fit_route(problem,'uniform' if empty else 'block',0. if empty else 10.,tr,'reference_consensus')
        base=core.fit_route(problem,'uniform',0. if empty else 10.,tr,'reference_consensus')
        rp,_=legacy_prediction(problem,{0:route},np.zeros(problem['n_rows'],int))
        bp,_=legacy_prediction(problem,{0:base},np.zeros(problem['n_rows'],int))
        def penalty(r):
            counts=r['supports'].sum(axis=1);d=r['disagreement_scaled']*r['numeric_scale']**2
            return float(r['ridge_lambda']*np.sum(counts/max(1,int(mask.sum()))*d*np.sum((r['weights']-r['prior_vector'][None,:])**2,axis=1)))
        rj=risk(problem['y'][mask],rp[mask])['MSE']+penalty(route)
        bj=risk(problem['y'][mask],bp[mask])['MSE']+penalty(base)
        accepted=rj<=bj+TOL*max(1.,abs(bj));routes[f]=route if accepted else base
        logs.append({'fold':f,'parent_any_empty_backoff':empty,'accepted':accepted,'proposed_J':rj,'uniform_J':bj})
    pred,receipt=legacy_prediction(problem,routes,folds)
    return {'risk':risk(problem['y'],pred),'prediction':pred,'routes':routes,'projection':receipt,'logs':logs}
