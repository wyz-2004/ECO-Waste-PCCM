"""Prepared global external routing; no source loader or expert fitting.

Every view/fold uses ONE weight vector on the complete own-fit matrix before
held-row risk is read. City rowwise/warm-cold state splicing is not supported.
No formal authority or external-result-driven architecture selection is supplied.
"""
from pathlib import Path
import hashlib,importlib.util,os,sys
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
TMP=ROOT/'outputs/adaptive_revision_20261205/external_adapter/tmp'
def configure():
    TMP.mkdir(parents=True,exist_ok=True)
    for k in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER'):os.environ[k]=str(TMP)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    sys.dont_write_bytecode=True
configure()
for p in (HERE,ROOT/'code/nrmse_revision_20261205',ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps'):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import numpy as np
LAMBDAS=(0.,.1,1.,10.)
HEADS9=('reference_consensus','l2','missforest','extratrees','extratrees_asinh','source_balanced_extratrees','knn','median','overlap_knn')
HEADS11=HEADS9+('Reference-SoftImpute-r18','Reference-SoftImpute-r30')
_HELPER=None
def need(v,message):
    if not bool(v):raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _helper():
    global _HELPER
    if _HELPER is None:
        path=ROOT/'code/nrmse_revision_20261205/external_routing.py'
        spec=importlib.util.spec_from_file_location('_adaptive_existing_external_bridge',path)
        m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);_HELPER=m
        interface=sys.modules.get('external_interface')
        need(interface is not None and Path(interface.__file__).resolve()==ROOT/'code/nrmse_revision_20261205/external_interface.py','Exact original external interface required')
    configure();return _HELPER
def _router(module=None):
    if module is None:
        path=HERE/'router.py';spec=importlib.util.spec_from_file_location('_adaptive_shared_proposal_router',path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    need(tuple(module.LAMBDAS)==LAMBDAS and module.STEPS==512,'Same registered four-penalty512-step proposal required')
    return module
def contract():
    paths=[Path(__file__),HERE/'router.py',ROOT/'code/nrmse_revision_20261205/external_routing.py',ROOT/'code/nrmse_revision_20261205/external_interface.py']
    return {'status':'prepared_interface_not_formal_model_or_reuse_authority','domains':['defra','ceads'],'heads_menu':[9,11],
        'sharing':'one global all-continuous vector per complete own-view matrix and routing fold',
        'row_availability_used_for_weight_splicing':False,'lambda_menu':list(LAMBDAS),'fit_view_menu':['both','auto'],
        'auto_proposal_views':['both','pattern_only','source_only'],'risk_pool':'both existing views, common outer-permitted coordinates',
        'risk_guard':'actual whole-native unpenalized MAE and MSE, each <= uniform within shared1e-12 relative tolerance; OOF and fitted guards recorded separately',
        'no_end_to_end_nested_claim':True,'no_postprojection_global_optimum_claim':True,
        'native_call_cost':'baseline2 + up to12candidate*(2*active_inner_folds) + selected_final2 calls per selection; nested outer folds multiply this. No speed claim.',
        'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths}}

def make_problem(safe,cache,*,domain,model_module,projection,fold_factory,sanitizer,signature_fn,head_names=None,folds=None):
    names=tuple(head_names or cache.get('candidate_head_names',HEADS9))
    need(names in (HEADS9,HEADS11),'Only registered ordered9/11 libraries allowed')
    p=_helper().make_external_training_problem(safe,cache,domain=domain,model_module=model_module,
        projection=projection,fold_factory=fold_factory,sanitizer=sanitizer,signature_fn=signature_fn,head_names=names)
    if folds is not None:
        p['folds']=_row_folds(p,folds)
    p['external_adapter_scope']='global whole matrix; original callbacks and unit mappings; no automatic cache reuse authorization'
    p['row_warm_by_view']=np.stack([c['view']['safe'].fixed_mask.any(axis=1) for c in p['contexts']])
    p['event_warm']=p['row_warm_by_view'][p['view'],p['row']]
    p['parent_row_warm']=safe.fixed_mask.any(axis=1)
    return p

def _row_folds(problem,folds):
    f=np.asarray(folds)
    need(f.shape==(problem['n_rows'],) and f.dtype.kind in 'iu' and np.all(f>=0),'Integer fold for every row required')
    return f
def _weight(problem,route):
    w=np.asarray(route['weights'],float)
    need(w.shape==(1,len(problem['head_names'])) and np.isfinite(w).all() and (w>=0).all() and abs(float(w.sum())-1)<=1e-12,
         'External route must be ONE global simplex; no field/row/warm-cold vectors')
    return w[0]
def uniform_route(problem):return {'weights':np.full((1,len(problem['head_names'])),1/len(problem['head_names']))}

def predict_routes(problem,routes,row_folds):
    """Predict events, without subtracting labels or fitting any weights.

    The assembled held-event vector is an OOF ledger, not a single feasible
    delivered matrix. Each underlying view/fold full matrix is separately native.
    """
    helper=_helper();folds=_row_folds(problem,row_folds);bridge=problem['bridge'];start=bridge.calls
    predictions=[];checks=[];events=[]
    for context in problem['contexts']:
        view=context['view'];rows=context['rows'];cols=context['fields'];states=context['common_states']
        out=np.full(len(rows),np.nan)
        for f in sorted(set(folds[rows].tolist())):
            need(f in routes,'Missing external routing fold')
            w=_weight(problem,routes[f]);raw=np.tensordot(w,states,axes=(0,0))
            source=helper.normalized_to_source(raw,helper._records(problem['safe']))
            own=helper.source_to_normalized(source,helper._records(view['safe']))
            fixed=view['safe'].fixed_mask;own[fixed]=view['safe'].data.model_values[fixed]
            corrected,diag=bridge.project(view['safe'],own)
            common,ev,_=helper.transport_to_common(problem['safe'],view['safe'],corrected,problem['domain'])
            held=folds[rows]==f;out[held]=common[rows[held],cols[held]]
            checks.append({'view':view['cache']['name'],'fold':int(f),'matrix_shape':list(own.shape),'held_events':int(held.sum()),'one_global_vector':True,'native_diagnostics':diag})
            events.extend([{'view':view['cache']['name'],'fold':int(f),**x} for x in ev])
        need(np.isfinite(out).all(),'Every external held event must have finite whole-native prediction')
        predictions.append(out)
    return np.concatenate(predictions),{'native_calls':bridge.calls-start,'whole_matrix_calls':checks,'common_domain_events':events,
        'row_weight_splicing_before_native':False,'OOF_ledger_claimed_feasible_as_one_matrix':False}

def fit_global_grid(problem,training_rows,view_policy='both',router_module=None):
    """Same proposal algebra, with an explicit single global optimization group."""
    router=_router(router_module)
    # The City solver appends a cold group. This projection-only fit design
    # assigns every training event to global group0; the empty extra group is
    # discarded. Original row availability remains untouched in problem.
    q=dict(problem);q['groups']=['all_continuous'];q['group']=np.zeros(len(problem['y']),int);q['event_warm']=np.ones(len(problem['y']),bool)
    grid=router.fit_grid(q,training_rows,view_policy)
    need(grid['weights'].shape==(4,2,len(problem['head_names'])),'Shared optimizer global design mismatch')
    return {'weights':grid['weights'][:,0:1,:].copy(),'eligible':bool(grid['eligible'][0]),
        'training_events':int(grid['counts'][0]),'distinct_training_rows':int(grid['distinct_rows'][0]),'fit_view':view_policy,
        'row_availability_used_for_weights':False}

def select_global(problem,training_rows,fitviews='auto',router_module=None):
    """Train-side global lambda/view selection using actual complete native risk.

    No external outer score is accepted. Every inner-fold proposal excludes its
    held rows from weight fitting. Only training_rows labels select/final-guard
    the route. Existing expert banks and common scales remain fixed/conditional.
    """
    router=_router(router_module);need(fitviews in ('both','auto'),'Registered both/auto view policy')
    folds=_row_folds(problem,problem['folds']);training_rows=np.asarray(training_rows,int)
    need(training_rows.ndim==1 and len(np.unique(training_rows))==len(training_rows) and np.all((training_rows>=0)&(training_rows<problem['n_rows'])),'Unique permitted routing-training row indices')
    active=sorted(set(folds[training_rows].tolist()));need(len(active)>=2,'At least two routing folds required')
    mask=np.isin(problem['row'],training_rows);need(mask.any(),'No routing targets in permitted training rows')
    policies=router.FIT_VIEWS if fitviews=='auto' else ('both',)
    baseline,base_receipt=predict_routes(problem,{0:uniform_route(problem)},np.zeros(problem['n_rows'],int))
    base=router.risk(problem['y'][mask],baseline[mask]);records=[];best=None;final_grids={}
    for vp in policies:
        byfold={f:fit_global_grid(problem,training_rows[folds[training_rows]!=f],vp,router) for f in active}
        final_grids[vp]=fit_global_grid(problem,training_rows,vp,router)
        for li,lam in enumerate(LAMBDAS):
            routes={int(f):uniform_route(problem) for f in np.unique(folds)}
            for f in active:routes[f]={'weights':byfold[f]['weights'][li]}
            pred,receipt=predict_routes(problem,routes,folds)
            value=router.risk(problem['y'][mask],pred[mask]);ok=router.joint_ok(value,base);score=router.balanced(value,base)
            records.append({'view':vp,'lambda':lam,'actual_OOF_risk':value,'uniform_risk':base,'dual_guard_pass':ok,'balanced_score':score,'projection':receipt})
            base_score=router.balanced(base,base)
            if ok and score<base_score-router.MIN_RELATIVE_GAIN*max(1.,abs(base_score)):
                key=(score,2 if vp=='both' else 1,-lam,router.FIT_VIEWS.index(vp))
                if best is None or key<best[0]:best=(key,vp,li,value)
    route=uniform_route(problem);choice=None;fitted_rejected=False;fitted_risk=base;final_receipt=base_receipt
    if best is not None:
        _,vp,li,oof=best;proposal={'weights':final_grids[vp]['weights'][li]}
        pred,final_receipt=predict_routes(problem,{0:proposal},np.zeros(problem['n_rows'],int))
        fitted_risk=router.risk(problem['y'][mask],pred[mask]);fitted_rejected=not router.joint_ok(fitted_risk,base)
        if not fitted_rejected:route=proposal;choice={'view':vp,'lambda':LAMBDAS[li],'actual_OOF_risk':oof}
    # No assembly of separately selected row states or per-field coefficients.
    _weight(problem,route)
    route.update(choice=choice,fallback_uniform=choice is None,fit_view_policy=fitviews,training_rows=training_rows.copy(),
        candidate_risks=records,uniform_actual_risk=base,fitted_proposal_actual_risk=fitted_risk,
        fitted_actual_guard_rejected=fitted_rejected,fitted_proposal_projection_receipt=final_receipt,
        selected_final_projection_receipt=base_receipt if choice is None else final_receipt,
        selection_scope='conditional held-row route CV on fixed experts/common scale; no external-outer labels used',
        external_global_only=True)
    return route

def apply_route(problem,route,full_projected):
    """Apply one accepted vector to a complete full-bank matrix, then native."""
    helper=_helper();w=_weight(problem,route);names=tuple(problem['head_names'])
    need(set(full_projected)==set(names),'Complete same-library full candidate arrays required')
    states=[]
    for name in names:
        state,_,_=helper.transport_to_common(problem['safe'],problem['safe'],full_projected[name],problem['domain']);states.append(state)
    raw=np.tensordot(w,np.stack(states),axes=(0,0));fixed=problem['safe'].fixed_mask
    raw[fixed]=problem['safe'].data.model_values[fixed]
    return problem['bridge'].project(problem['safe'],raw)
