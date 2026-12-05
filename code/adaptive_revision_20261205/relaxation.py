"""Risk-protected relaxation of a stable reference route; City only.

Closed-form endpoint calculations propose alpha. Only full-state native MAE
and MSE admit an update. No post-native global/convex optimum is claimed.
"""
import numpy as np
import router as base
LAMBDAS=(0.,1.)
VIEWS=('both','source_only','pattern_only')
MIN_ROWS=3

def reference(problem,training_rows):
    core=problem['core_module'];rows=np.asarray(training_rows,int);m=np.isin(problem['row'],rows)
    cold=bool(np.any(~problem['parent_row_warm']))
    route=core.fit_route(problem,'uniform' if cold else 'block',0. if cold else 10.,rows,'reference_consensus')
    u=core.fit_route(problem,'uniform',0. if cold else 10.,rows,'reference_consensus')
    p,_=base.legacy_prediction(problem,{0:route},np.zeros(problem['n_rows'],int))
    b,_=base.legacy_prediction(problem,{0:u},np.zeros(problem['n_rows'],int))
    def penalty(r):
        n=r['supports'].sum(axis=1);d=r['disagreement_scaled']*r['numeric_scale']**2
        return float(r['ridge_lambda']*np.sum(n/max(1,int(m.sum()))*d*np.sum((r['weights']-r['prior_vector'][None,:])**2,axis=1)))
    rj=base.risk(problem['y'][m],p[m])['MSE']+penalty(route)
    uj=base.risk(problem['y'][m],b[m])['MSE']+penalty(u)
    accepted=rj<=uj+base.TOL*max(1.,abs(uj))
    chosen=route if accepted else u
    return {'weights':chosen['weights'].copy(),'reference_J_accepted':accepted,'reference_J':rj,'uniform_J':uj,'reference_batch_backoff':cold}

def proposal(problem,training_rows,lam,view):
    base.need(lam in LAMBDAS and view in VIEWS,'Registered relaxation proposal')
    mask=np.asarray(problem['event_warm'],bool).copy()
    if view!='both':mask&=problem['view']==problem['views'].index('source_family' if view=='source_only' else 'pattern_matched')
    p=dict(problem)
    for k in ('X','y','row','field','group','view','own_X','own_y'):
        if k in p:p[k]=np.asarray(p[k])[mask].copy()
    if view!='both':
        p['view'][:]=0;p['views']=['source_family' if view=='source_only' else 'pattern_matched']
    r=problem['core_module'].fit_route(p,'block',lam,np.asarray(training_rows,int),'reference_consensus')
    return {'weights':r['weights'].copy(),'eligible':r['eligible'].copy()}

def predict(problem,refs,props,alphas,folds):
    model,safe=problem['model'],problem['safe'];pred=[];maximum=0.
    for context in problem['contexts']:
        v=context['view'];states=context['common_states'];raw=states[0].copy();warm=v['safe'].fixed_mask.any(axis=1)
        for g,cols in enumerate(problem['columns']):
            ww=[]
            for row,f in enumerate(folds):
                w=refs[int(f)]['weights'][g];a=float(alphas[int(f)][g])
                if warm[row] and a>0:w=w+a*(props[int(f)]['weights'][g]-w)
                ww.append(w)
            raw[:,cols]=np.einsum('rh,hrc->rc',np.asarray(ww),states[:,:,cols])
        own=model.common.to_normalized(v['safe'],model.common.to_physical(safe,raw))
        own[v['safe'].fixed_mask]=v['safe'].data.model_values[v['safe'].fixed_mask]
        z=model._call(model.common.fixed_projection,v['safe'],own)
        z[v['safe'].fixed_mask]=v['safe'].data.model_values[v['safe'].fixed_mask]
        common=model.common.to_normalized(safe,model.common.to_physical(v['safe'],z));rr,cc=context['rows'],context['fields']
        value=common[rr,cc];base.need(np.isfinite(value).all(),'Finite native relaxation')
        maximum=max(maximum,float(np.max(abs(value-raw[rr,cc]),initial=0.)));pred.append(value)
    return np.concatenate(pred),{'native_calls':len(problem['contexts']),'max_projection_change':maximum}

def alpha_proposal(y,ref,prop,upper=1.):
    """Linearized proposal only. The caller must test actual native risk."""
    base.need(len(y)>0 and 0<=upper<=1,'Supported alpha interval')
    e=ref-y;d=prop-ref;den=float(d@d)
    if den==0:return 0.
    a=float(np.clip(-float(e@d)/den,0.,upper));before=base.risk(y,ref)
    if a==0:return 0.
    if base.risk(y,ref+a*d)['MAE']>before['MAE']+base.TOL*max(1.,before['MAE']):
        lo,hi=0.,a
        for _ in range(48):
            mid=(lo+hi)/2
            if base.risk(y,ref+mid*d)['MAE']<=before['MAE']+base.TOL*max(1.,before['MAE']):lo=mid
            else:hi=mid
        a=lo
    value=base.risk(y,ref+a*d)
    if not base.joint_ok(value,before):return 0.
    if base.balanced(value,before)>=base.balanced(before,before)-base.MIN_RELATIVE_GAIN:return 0.
    return a

def inner(problem,training_rows):
    rows=np.asarray(training_rows,int);folds=problem['folds'];active=sorted(set(folds[rows].tolist()));G=len(problem['groups'])
    refs={f:reference(problem,rows[folds[rows]!=f]) for f in active}
    # Held outer rows are filled only with a reference trained on outer-train.
    final_ref=reference(problem,rows)
    for f in set(folds.tolist())-set(refs):refs[f]=final_ref
    zeros={f:np.zeros(G) for f in refs};rpred,receipt=predict(problem,refs,refs,zeros,folds)
    props={};preds={};final_props={}
    for lam in LAMBDAS:
        for view in VIEWS:
            key=(lam,view);byfold={f:proposal(problem,rows[folds[rows]!=f],lam,view) for f in active}
            final_props[key]=proposal(problem,rows,lam,view)
            for f in set(folds.tolist())-set(byfold):byfold[f]=final_props[key]
            props[key]=byfold;preds[key]=predict(problem,refs,byfold,{f:np.ones(G) for f in refs},folds)[0]
    return {'training_rows':rows,'refs':refs,'reference_OOF':rpred,'reference_projection':receipt,'props':props,
        'predictions':preds,'final_reference':final_ref,'final_proposals':final_props}

def select(problem,workspace,lam,view_policy):
    base.need(lam in LAMBDAS and view_policy in ('both','auto'),'Locked four-candidate menu')
    G=len(problem['groups']);rows=workspace['training_rows'];train=np.isin(problem['row'],rows);warm=problem['event_warm'];y=problem['y']
    candidates=('both',) if view_policy=='both' else VIEWS
    chosen=[None]*G;alpha=np.zeros(G);logs=[]
    for g in range(G):
        m=train&warm&(problem['group']==g)
        if len(np.unique(problem['row'][m]))<MIN_ROWS:continue
        ref=workspace['reference_OOF'][m];before=base.risk(y[m],ref);best=None
        for view in candidates:
            p=workspace['predictions'][(lam,view)][m];a=alpha_proposal(y[m],ref,p)
            value=base.risk(y[m],ref+a*(p-ref));score=base.balanced(value,before)
            logs.append({'group':g,'view':view,'alpha_proposed':a,'linearized_risk':value,'reference_risk':before,'score':score})
            key=(score,2 if view=='both' else 1,VIEWS.index(view))
            if a>0 and (best is None or key<best[0]):best=(key,view,a)
        if best:chosen[g]=best[1];alpha[g]=best[2]
    folds=problem['folds'];props={f:{'weights':workspace['refs'][f]['weights'].copy()} for f in workspace['refs']}
    for g,view in enumerate(chosen):
        if view:
            for f in props:props[f]['weights'][g]=workspace['props'][(lam,view)][f]['weights'][g]
    amap={f:alpha.copy() for f in props};actual,op=predict(problem,workspace['refs'],props,amap,folds);oof_bad=[]
    linear=np.asarray(workspace['reference_OOF']).copy()
    for g,view in enumerate(chosen):
        m=train&warm&(problem['group']==g)
        if view:
            linear[m]+=alpha[g]*(workspace['predictions'][(lam,view)][m]-linear[m])
            if not base.joint_ok(base.risk(y[m],actual[m]),base.risk(y[m],workspace['reference_OOF'][m])):
                alpha[g]=0.;chosen[g]=None;oof_bad.append(g)
    # Refit the same reference/proposals on all outer-training rows.
    ref=workspace['final_reference'];prop={'weights':ref['weights'].copy()}
    for g,view in enumerate(chosen):
        if view:prop['weights'][g]=workspace['final_proposals'][(lam,view)]['weights'][g]
    zero=np.zeros(problem['n_rows'],int);zeros=np.zeros(G)
    fitted_ref,rp=predict(problem,{0:ref},{0:ref},{0:zeros},zero)
    fitted_prop,pp=predict(problem,{0:ref},{0:prop},{0:np.ones(G)},zero)
    for g,view in enumerate(chosen):
        if view:
            m=train&warm&(problem['group']==g)
            alpha[g]=alpha_proposal(y[m],fitted_ref[m],fitted_prop[m],upper=float(alpha[g]))
            if alpha[g]==0:chosen[g]=None
    actual_fit,fp=predict(problem,{0:ref},{0:prop},{0:alpha},zero);fit_bad=[]
    for g,view in enumerate(chosen):
        if view:
            m=train&warm&(problem['group']==g)
            if not base.joint_ok(base.risk(y[m],actual_fit[m]),base.risk(y[m],fitted_ref[m])):
                alpha[g]=0.;chosen[g]=None;fit_bad.append(g)
    if oof_bad or fit_bad:actual_fit,fp=predict(problem,{0:ref},{0:prop},{0:alpha},zero)
    all_ok=True
    for g in range(G):
        m=train&(problem['group']==g)
        if m.any():all_ok&=base.joint_ok(base.risk(y[m],actual_fit[m]),base.risk(y[m],fitted_ref[m]))
    global_fallback=not all_ok
    if global_fallback:alpha[:]=0.;chosen=[None]*G;prop={'weights':ref['weights'].copy()}
    return {'reference':ref,'proposal':prop,'alpha':alpha,'chosen_views':chosen,'lambda_proposal':lam,'view_policy':view_policy,
        'candidate_logs':logs,'OOF_actual_rejected':oof_bad,'fitted_actual_rejected':fit_bad,'global_reference_fallback':global_fallback,
        'linearized_vs_actual_OOF_max_difference':float(np.max(abs(linear[train]-actual[train]),initial=0.)),
        'OOF_projection':op,'fitted_projection':fp,'training_rows':rows.copy()}

def evaluate(problem):
    folds=problem['folds'];configs=[(lam,vp) for lam in LAMBDAS for vp in ('both','auto')];routes={x:{} for x in configs}
    for f in sorted(set(folds.tolist())):
        ws=inner(problem,np.flatnonzero(folds!=f))
        for lam,vp in configs:routes[(lam,vp)][f]=select(problem,ws,lam,vp)
        print('RELAX_FOLD_DONE',f,flush=True)
    output={}
    for cfg,rr in routes.items():
        refs={f:v['reference'] for f,v in rr.items()};props={f:v['proposal'] for f,v in rr.items()};aa={f:v['alpha'] for f,v in rr.items()}
        p,receipt=predict(problem,refs,props,aa,folds);output[cfg]={'prediction':p,'risk':base.risk(problem['y'],p),'routes':rr,'projection':receipt}
    return output
