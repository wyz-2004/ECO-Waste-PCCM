"""Prepared whole-matrix external version of reference-protected relaxation.

Reference is the old global external policy. The City-selected proposal lambda
is fixed; only both/auto view choice and scalar alpha use permitted meta rows.
Every endpoint and mixed trial actually projects the complete own-fit matrix.
"""
import numpy as np
import external_adapter as adapter
import relaxation as city
import router as risklib
LAMBDAS=(0.,1.)
VIEWS=('both','source_only','pattern_only')
def contract():
    return {'status':'prepared_external_reference_relaxation_not_formal_authority','reference':'oldglobal lambda10/reference prior + parent-anyempty uniform and oldJguard',
      'proposal_lambda':'exact City-selected0or1; no external outer-performance tuning','proposal_fitviews':'both or auto fixed byCityselection',
      'sharing':'one global simplex vector and one scalaralpha for each wholematrix/view/fold','rowwise_or_warmcold_weight_splicing':False,
      'alpha':'linear endpoint proposal only; actual whole-native MAE/MSE guard, otherwisealpha0; refit and checkagain',
      'known_values':'original callback preserves known normalized bytes; coupled diagnostics from certifiedbridge remain hard',
      'new_expert_fits':0,'native_global_optimum_claim':False}
def _predict(problem,routes,folds):return adapter.predict_routes(problem,routes,folds)
def _pure(problem,route):return _predict(problem,{0:route},np.zeros(problem['n_rows'],int))
def _penalty(problem,route):
    counts=route['supports'].sum(axis=1);d=route['disagreement_scaled']*route['numeric_scale']**2
    return float(route['ridge_lambda']*np.sum(counts/max(1,int(route['training_target_events']))*d*np.sum((route['weights']-route['prior_vector'][None,:])**2,axis=1)))
def reference(problem,training_rows):
    core=problem['core_module'];rows=np.asarray(training_rows,int);m=np.isin(problem['row'],rows)
    risklib.need(m.any(),'Supported external reference pool')
    cold=bool(np.any(~problem['safe'].fixed_mask.any(axis=1)))
    sharing='uniform' if cold else 'global';lam=0. if cold else 10.
    route=core.fit_route(problem,sharing,lam,rows,'reference_consensus');uniform=core.fit_route(problem,'uniform',lam,rows,'reference_consensus')
    pred,rp=_pure(problem,route);base,bp=_pure(problem,uniform)
    rj=risklib.risk(problem['y'][m],pred[m])['MSE']+_penalty(problem,route)
    uj=risklib.risk(problem['y'][m],base[m])['MSE']+_penalty(problem,uniform)
    ok=rj<=uj+risklib.TOL*max(1.,abs(uj));chosen=route if ok else uniform
    return {'weights':chosen['weights'].copy(),'reference_J_accepted':ok,'reference_J':rj,'uniform_J':uj,
      'reference_batch_backoff':cold,'reference_native':rp,'uniform_native':bp}
def proposal(problem,training_rows,lam,view):
    risklib.need(lam in LAMBDAS and view in VIEWS,'Selected external relaxation configuration')
    p=dict(problem)
    if view!='both':
        name='source_family' if view=='source_only' else 'pattern_matched';vi=problem['views'].index(name);mask=problem['view']==vi
        for k in ('X','y','row','field','group','view'):
            p[k]=problem[k][mask].copy()
        p['view'][:]=0;p['views']=[name]
    route=problem['core_module'].fit_route(p,'global',lam,np.asarray(training_rows,int),'reference_consensus')
    return {'weights':route['weights'].copy(),'eligible':route['eligible'].copy()}
def _mixed(ref,prop,alpha):
    risklib.need(np.isfinite(alpha) and 0<=alpha<=1,'Scalar external alpha interval')
    return {'weights':ref['weights']+float(alpha)*(prop['weights']-ref['weights'])}
def inner(problem,training_rows,lam):
    risklib.need(lam in LAMBDAS,'City-selected lambda0or1 only')
    rows=np.asarray(training_rows,int);folds=np.asarray(problem['folds']);active=sorted(set(folds[rows].tolist()))
    risklib.need(len(active)>=2,'At least two external routing folds')
    refs={int(f):reference(problem,rows[folds[rows]!=f]) for f in active};final_ref=reference(problem,rows)
    for f in set(folds.tolist())-set(refs):refs[int(f)]=final_ref
    rpred,rp=_predict(problem,refs,folds);props={};predictions={};final_props={}
    for view in VIEWS:
        byfold={int(f):proposal(problem,rows[folds[rows]!=f],lam,view) for f in active};final_props[view]=proposal(problem,rows,lam,view)
        for f in set(folds.tolist())-set(byfold):byfold[int(f)]=final_props[view]
        props[view]=byfold;predictions[view]=_predict(problem,byfold,folds)[0]
    return {'training_rows':rows,'refs':refs,'reference_OOF':rpred,'reference_projection':rp,'props':props,
      'predictions':predictions,'final_reference':final_ref,'final_proposals':final_props,'lambda':lam}
def select(problem,workspace,lam,view_policy):
    risklib.need(lam==workspace['lambda'] and view_policy in ('both','auto'),'Locked external choice')
    rows=workspace['training_rows'];mask=np.isin(problem['row'],rows);y=problem['y'];before=risklib.risk(y[mask],workspace['reference_OOF'][mask]);logs=[];best=None
    for view in (('both',) if view_policy=='both' else VIEWS):
        endpoint=workspace['predictions'][view][mask];alpha=city.alpha_proposal(y[mask],workspace['reference_OOF'][mask],endpoint)
        value=risklib.risk(y[mask],workspace['reference_OOF'][mask]+alpha*(endpoint-workspace['reference_OOF'][mask]));score=risklib.balanced(value,before)
        logs.append({'view':view,'linear_alpha':alpha,'linear_risk':value,'reference_risk':before,'score':score})
        key=(score,2 if view=='both' else 1,VIEWS.index(view))
        if alpha>0 and (best is None or key<best[0]):best=(key,view,alpha)
    alpha=0. if best is None else best[2];view=None if best is None else best[1];bad_oof=False;bad_fit=False
    if view is not None:
        mixed={f:_mixed(workspace['refs'][f],workspace['props'][view][f],alpha) for f in workspace['refs']}
        actual,op=_predict(problem,mixed,problem['folds'])
        if not risklib.joint_ok(risklib.risk(y[mask],actual[mask]),before):alpha=0.;view=None;bad_oof=True
    else:actual=workspace['reference_OOF'];op=workspace['reference_projection']
    ref=workspace['final_reference'];prop=ref if view is None else workspace['final_proposals'][view]
    fitted_ref,rp=_pure(problem,ref);fitted_prop,pp=_pure(problem,prop)
    if view is not None:
        alpha=city.alpha_proposal(y[mask],fitted_ref[mask],fitted_prop[mask],upper=float(alpha))
        if alpha==0:view=None
    final=_mixed(ref,prop,alpha);fitted,fp=_pure(problem,final)
    if not risklib.joint_ok(risklib.risk(y[mask],fitted[mask]),risklib.risk(y[mask],fitted_ref[mask])):
        alpha=0.;view=None;final={'weights':ref['weights'].copy()};bad_fit=True;fitted=fitted_ref;fp=rp
    risklib.need(risklib.joint_ok(risklib.risk(y[mask],fitted[mask]),risklib.risk(y[mask],fitted_ref[mask])),'Final actual external relaxation risk')
    return {'weights':final['weights'],'reference':ref,'proposal':prop,'alpha':float(alpha),'chosen_view':view,
      'lambda_proposal':lam,'view_policy':view_policy,'candidate_logs':logs,'OOF_actual_rejected':bad_oof,
      'fitted_actual_rejected':bad_fit,'global_reference_fallback':alpha==0.,'OOF_projection':op,'fitted_projection':fp,
      'training_rows':rows.copy(),'one_global_vector':True,'one_global_alpha':True,'row_weight_splicing':False}
def fit(problem,lam,view_policy):return select(problem,inner(problem,np.arange(problem['n_rows']),lam),lam,view_policy)
def evaluate(problem,lam,view_policy):
    folds=problem['folds'];routes={}
    for f in sorted(set(folds.tolist())):
        ws=inner(problem,np.flatnonzero(folds!=f),lam);routes[int(f)]=select(problem,ws,lam,view_policy)
    pred,receipt=_predict(problem,routes,folds)
    return {'routes':routes,'prediction':pred,'risk':risklib.risk(problem['y'],pred),'projection':receipt}
