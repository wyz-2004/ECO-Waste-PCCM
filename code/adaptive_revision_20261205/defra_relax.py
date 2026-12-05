"""Deterministic Defra topology adapter for reference-protected relaxation.

Only the certified staged Defra native is admitted. Its frozen correction is
row-local over two disjoint share groups and independent remaining columns.
R0 stays the original global external reference. Proposals/alphas are local;
every trial still uses the original complete-matrix source-unit native bridge.
"""
from pathlib import Path
import hashlib,inspect,types
import numpy as np
import external_adapter,external_relax,relaxation,relaxation_controls
ROOT=Path(__file__).resolve().parents[2]
COMMON=ROOT/'code/supplemental_20261030/common.py'
STAGING=ROOT/'code/model_revision_20261203/domain_adapters/staging.py'
DEFINITION=ROOT/'code/rerun_20261202/defra.py'
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def contract():
    return {'status':'metadata_topology_only_no_external_performance_selection',
      'reference':'original global external lambda10/reference-prior J-guard and parent-anyempty backoff; broadcast coefficients only',
      'proposal_groups':'two native disjoint composition/treatment groups plus one singleton per remaining continuous field',
      'relaxation':'unchanged selected City inner/select function codeobjects; warm-only local alpha, cold exact reference',
      'native':'all matrices converted through original external percent_divisor-aware source bridge, then actually projected whole; never City coordinate conversion',
      'not_applicable_to_CEADs':True,'no_postnative_global_optimum_claim':True,
      'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [Path(__file__),COMMON,STAGING,DEFINITION]}}

def topology(problem):
    safe=problem['safe'];model=problem['model'];callback=problem['bridge'].callbacks.projection
    fn=getattr(callback,'__func__',None);owner=getattr(callback,'__self__',None)
    need(problem.get('domain')=='defra' and owner is not None and getattr(owner,'domain',None)=='defra' and fn is not None,
         'Only the exact registered bound staged Defra projection has certified row-local topology')
    need(fn.__name__=='projection' and Path(inspect.getsourcefile(fn)).resolve()==STAGING,'Arbitrary custom/cross-row hook cannot claim Defra topology')
    native=fn.__globals__.get('_CITY_PROJECTION')
    need(callable(native) and native.__name__=='fixed_projection' and Path(inspect.getsourcefile(native)).resolve()==COMMON,'Staged Defra callback no longer delegates the original row-local native')
    names=list(safe.data.features);cont=np.asarray(problem['cont'],bool)
    need(cont.shape==(len(names),) and cont.all(),'Current Defra schema must be explicitly all-continuous')
    groups=model.common.closure_groups(names)
    need(set(groups)=={'composition','treatment'},'Expected exactly the two declared Defra native groups, with no third/overlapping coupling')
    columns=[];labels=[];seen=set()
    for name in ('composition','treatment'):
        js=np.asarray(groups[name],int)
        need(js.ndim==1 and len(js)>=3 and len(set(js.tolist()))==len(js) and np.all((js>=0)&(js<len(names))) and not (seen&set(js.tolist())),'Native accounting groups must be valid and pairwise disjoint')
        if name=='composition':need(all(names[j].startswith('composition_msw_') and names[j].endswith('_percent') for j in js),'Composition feature membership differs from native definition')
        else:need(all((names[j].startswith('waste_treatment_') and names[j].endswith('_percent')) or names[j]=='waste_uncollected_percent' for j in js),'Treatment feature membership differs from native definition')
        seen.update(js.tolist());columns.append(js);labels.append('account:'+name)
    for j,name in enumerate(names):
        if j not in seen:columns.append(np.array([j]));labels.append('field:'+name)
    need(len(seen)==sum(len(x) for x in columns[:2]) and sum(len(x) for x in columns)==len(names),'Complete disjoint native topology required')
    return labels,columns,{'native_rows_independent':True,'native_groups_disjoint':True,'shared_column_training_transforms_retained':True,
      'groups':[{'name':n,'columns':c.tolist(),'features':[names[j] for j in c]} for n,c in zip(labels,columns)],
      'callback_source':str(STAGING.relative_to(ROOT)).replace('\\','/'),'source_sha256':contract()['source_sha256']}

def make_problem(problem):
    labels,columns,certificate=topology(problem);p=dict(problem);group_of=np.full(len(problem['cont']),-1,int)
    for g,js in enumerate(columns):group_of[js]=g
    p.update(groups=labels,columns=columns,group=group_of[problem['field']],defra_topology=certificate)
    return p

def reference(problem,training_rows):
    # No redefinition of R0 as independent field fits: merge only for its fit,
    # use the certified old external one-vector reference, then broadcast it.
    p=dict(problem,groups=['all_continuous'],columns=[np.flatnonzero(problem['cont'])],group=np.zeros(len(problem['y']),int))
    ref=external_relax.reference(p,training_rows)
    out=dict(ref);out['weights']=np.repeat(ref['weights'],len(problem['groups']),axis=0)
    out['reference_global_weights']=ref['weights'].copy();return out

def predict(problem,refs,props,alphas,folds):
    helper=external_adapter._helper();bridge=problem['bridge'];start=bridge.calls;pred=[];records=[]
    for context in problem['contexts']:
        v=context['view'];states=context['common_states'];raw=states[0].copy();warm=v['safe'].fixed_mask.any(axis=1)
        if problem.get('disable_availability',False):warm=np.ones(len(warm),bool)
        for g,cols in enumerate(problem['columns']):
            ww=[]
            for row,f in enumerate(folds):
                w=refs[int(f)]['weights'][g];a=float(alphas[int(f)][g])
                if warm[row] and a>0:w=w+a*(props[int(f)]['weights'][g]-w)
                ww.append(w)
            raw[:,cols]=np.einsum('rh,hrc->rc',np.asarray(ww),states[:,:,cols])
        source=helper.normalized_to_source(raw,helper._records(problem['safe']))
        own=helper.source_to_normalized(source,helper._records(v['safe']))
        own[v['safe'].fixed_mask]=v['safe'].data.model_values[v['safe'].fixed_mask]
        out,diag=bridge.project(v['safe'],own)
        common,events,_=helper.transport_to_common(problem['safe'],v['safe'],out,'defra')
        rr,cc=context['rows'],context['fields'];pred.append(common[rr,cc])
        records.append({'view':v['cache']['name'],'actual_fullmatrix':True,'native_diagnostics':diag,'common_domain_events':events})
    return np.concatenate(pred),{'native_calls':bridge.calls-start,'row_local_topology_certified':True,'whole_matrix_calls':records}

def module_for(variant):
    # All untouched functions (inner/select/proposal/alpha) retain their exact
    # selected City codeobjects; only R0 and the source-aware native evaluator
    # are substituted in their private globals.
    module=relaxation_controls._clone(relaxation,{'reference':reference,'predict':predict})
    if variant=='no_regularization':
        ext=relaxation_controls.module_for(external_relax,variant,external=True)
        def unregularized(problem,rows):
            p=dict(problem,groups=['all_continuous'],columns=[np.flatnonzero(problem['cont'])],group=np.zeros(len(problem['y']),int))
            ref=ext.reference(p,rows);out=dict(ref);out['weights']=np.repeat(ref['weights'],len(problem['groups']),axis=0);out['reference_global_weights']=ref['weights'].copy();return out
        return relaxation_controls._clone(relaxation,{'reference':unregularized,'predict':predict})
    if variant=='no_availability_backoff':
        ext=relaxation_controls.module_for(external_relax,variant,external=True)
        def available(problem,rows):
            p=dict(problem,groups=['all_continuous'],columns=[np.flatnonzero(problem['cont'])],group=np.zeros(len(problem['y']),int))
            ref=ext.reference(p,rows);out=dict(ref);out['weights']=np.repeat(ref['weights'],len(problem['groups']),axis=0);out['reference_global_weights']=ref['weights'].copy();return out
        return relaxation_controls._clone(relaxation,{'reference':available,'predict':predict})
    return relaxation_controls.module_for(module,variant)

def fit(problem,lam,view_policy,variant='Full'):
    p=make_problem(problem);p=relaxation_controls.problem_for(p,variant)
    if variant=='no_availability_backoff':p['disable_availability']=True
    module=module_for(variant)
    if variant in ('uniform_weights','no_relaxation'):
        ref=({'weights':np.full((len(p['groups']),len(p['head_names'])),1/len(p['head_names']))} if variant=='uniform_weights' else module.reference(p,np.arange(p['n_rows'])))
        choice={'reference':ref,'proposal':ref,'alpha':np.zeros(len(p['groups'])),'chosen_views':[None]*len(p['groups']),'forced_'+variant:True}
    else:choice=module.select(p,module.inner(p,np.arange(p['n_rows'])),lam,view_policy)
    return p,choice
