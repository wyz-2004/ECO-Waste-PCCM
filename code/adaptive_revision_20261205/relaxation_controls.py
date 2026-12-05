"""Predeclared counterfactuals; the selected Full source is never modified.

Private function namespaces preserve the original operation bodies except the
explicit, mechanically checked single-control substitutions below.
"""
import inspect,types
import numpy as np
IDS=('Full','global_weights','uniform_weights','no_matched_view','no_regularization','no_availability_backoff','no_conditional_head','no_Pcat','no_relaxation','mse_only_relaxation')

def contract():
    return {
      'Full':'literal selected reference-relax functions, original field/account groups',
      'global_weights':'merge all continuous columns/events into one group; same reference/proposal/alpha procedure',
      'uniform_weights':'uniform eleven-head continuous coefficients; unchanged old encoded selector',
      'no_matched_view':'proposal fit uses source_family only; both-view scoring, reference and encoded selector unchanged',
      'no_regularization':'reference-generation ridge10 becomes0; selected proposal lambda and risk guards unchanged',
      'no_availability_backoff':'remove reference parent-empty backoff, proposal warm-only fit filter and row-level cold application gate; all events/rows treated warm, metadata masks unchanged',
      'no_conditional_head':'correctedBase encoded coefficients exactly(1,0,0); continuous Full unchanged',
      'no_Pcat':'remove categorical projection in encoded candidate selection and final application; scalar native bounds/known preservation remain',
      'no_relaxation':'alpha exactly0; original stable reference, encoded selector unchanged',
      'mse_only_relaxation':'remove MAE alpha cap and MAE acceptance only; MSE/OOF/refit guards and balanced view ranking retained',
      'shared':'same fitted eleven-head three-bank cache; no expert refit in any apply; encoded always both views'}

def _clone(module,replacements=None,source_replacements=None):
    ns=dict(module.__dict__)
    for name,value in module.__dict__.items():
        if isinstance(value,types.FunctionType) and value.__module__==module.__name__:
            ns[name]=types.FunctionType(value.__code__,ns,name,value.__defaults__,value.__closure__)
            ns[name].__kwdefaults__=value.__kwdefaults__
    ns.update(replacements or {})
    for name,pairs in (source_replacements or {}).items():
        source=inspect.getsource(getattr(module,name))
        for old,new in pairs:
            if source.count(old)!=1:raise RuntimeError('Counterfactual source anchor changed: '+name)
            source=source.replace(old,new)
        exec(compile(source,module.__file__+'::declared_counterfactual_'+name,'exec'),ns)
    return types.SimpleNamespace(**ns)

def mse_alpha(base):
    def alpha(y,ref,prop,upper=1.):
        base.need(len(y)>0 and 0<=upper<=1,'Supported alpha interval')
        e=ref-y;d=prop-ref;den=float(d@d)
        if den==0:return 0.
        a=float(np.clip(-float(e@d)/den,0.,upper))
        before=base.risk(y,ref);value=base.risk(y,ref+a*d)
        if value['MSE']>before['MSE']+base.TOL*max(1.,abs(before['MSE'])):return 0.
        if base.balanced(value,before)>=base.balanced(before,before)-base.MIN_RELATIVE_GAIN:return 0.
        return a
    return alpha

def module_for(module,variant,external=False):
    if variant not in IDS:raise ValueError('Unregistered ablation')
    if variant in ('Full','global_weights','uniform_weights','no_conditional_head','no_Pcat','no_relaxation'):return module
    changes={};sources={}
    if variant=='no_matched_view':
        old="for view in (('both',) if view_policy=='both' else VIEWS):" if external else "candidates=('both',) if view_policy=='both' else VIEWS"
        new="for view in ('source_only',):" if external else "candidates=('source_only',)"
        sources['select']=[(old,new)]
    if variant=='no_regularization':
        anchor="lam=0. if cold else 10." if external else "0. if cold else 10."
        if external:sources['reference']=[(anchor,"lam=0.")]
        else:
            # Two original fit calls use the same registered reference penalty.
            source=inspect.getsource(module.reference)
            if source.count(anchor)!=2:raise RuntimeError('Reference ridge anchors changed')
            changed=source.replace(anchor,'0.')
            ns=_clone(module).__dict__;exec(compile(changed,module.__file__+'::no_reference_ridge','exec'),ns)
            changes['reference']=ns['reference']
    if variant=='no_availability_backoff':
        if external:sources['reference']=[(("cold=bool(np.any(~problem['safe'].fixed_mask.any(axis=1)))"),'cold=False')]
        else:sources['predict']=[("warm=v['safe'].fixed_mask.any(axis=1)","warm=np.ones(len(v['safe'].fixed_mask),bool)")]
    if variant=='mse_only_relaxation':
        risk=module.risklib if external else module.base
        b=types.SimpleNamespace(**risk.__dict__)
        b.joint_ok=lambda v,r:v is not None and r is not None and v['MSE']<=r['MSE']+b.TOL*max(1.,abs(r['MSE']))
        if external:changes.update(risklib=b,city=types.SimpleNamespace(alpha_proposal=mse_alpha(b)))
        else:changes.update(base=b,alpha_proposal=mse_alpha(b))
    cloned=_clone(module,changes,sources)
    if variant=='no_regularization' and not external:
        # Rebind the replacement reference body into the SAME private globals
        # used by inner/select, rather than the temporary clone namespace.
        ns=cloned.inner.__globals__;fn=changes['reference']
        ns['reference']=types.FunctionType(fn.__code__,ns,'reference',fn.__defaults__,fn.__closure__);cloned.reference=ns['reference']
    return cloned

def problem_for(problem,variant):
    if variant not in IDS:raise ValueError('Unregistered ablation')
    p=dict(problem)
    if variant=='global_weights':
        p['groups']=['all_continuous'];p['columns']=[np.flatnonzero(problem['cont'])];p['group']=np.zeros(len(problem['y']),int)
    if variant=='no_availability_backoff':
        p['parent_row_warm']=np.ones(problem['n_rows'],bool);p['event_warm']=np.ones(len(problem['y']),bool)
    return p

def city_route(module,problem,lam,views,variant):
    p=problem_for(problem,variant);m=module_for(module,variant)
    if variant=='uniform_weights':
        weights=np.full((len(p['groups']),len(p['head_names'])),1/len(p['head_names']))
        r={'weights':weights,'forced_uniform':True}
        choice={'reference':r,'proposal':r,'alpha':np.zeros(len(p['groups'])),'chosen_views':[None]*len(p['groups']),'forced_uniform':True}
    elif variant=='no_relaxation':
        ref=m.reference(p,np.arange(p['n_rows']))
        choice={'reference':ref,'proposal':ref,'alpha':np.zeros(len(p['groups'])),'chosen_views':[None]*len(p['groups']),'forced_no_relaxation':True}
    else:choice=m.select(p,m.inner(p,np.arange(p['n_rows'])),lam,views)
    return p,choice
