"""Common-training-coordinate pooled-MSE routing with one fixed ridge term.

Candidate algorithms and the three-bank budget are unchanged; a metadata-only
availability policy sets the first validation mask. City constraints factor over registered groups;
external trials use the actual complete native callback and a single continuous
weight vector. A quadratic proposal is not claimed to solve a nonlinear native
postprojection objective globally. Actual corrected risk guards every proposal.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
import routing_core as core
from routing_core import np
import external_routing as external
import availability_cache

PARENT=ROOT/'code/model_revision_20261203_round2/model.py'
PARENT_SHA='370a9baf4b6ac22c2b423c3c2a6b66442a860dddf9d45678b8265b649fe18893'
IDS=('Full','global_weights','uniform_weights','no_matched_view','no_conditional_head','no_Pcat','no_regularization','no_availability_backoff')
BASE_HEADS=core.HEADS
EXTRA_HEADS=('Reference-SoftImpute-r18','Reference-SoftImpute-r30')
# Replaced only by the completed, training-only menu decision before source
# freeze; callers cannot select a different library per test outcome.
SELECTED_HEADS=BASE_HEADS+EXTRA_HEADS
HEADS=SELECTED_HEADS
ENCODED_HEADS=('base','soft','hard')
FULL_LAMBDA=10.
GLOBAL_LAMBDA=10.
FULL_PRIOR='reference_consensus'
GLOBAL_PRIOR='reference_consensus'
TRAINING_SELECTION=ROOT/'outputs/nrmse_revision_20261205/dev_v4/selection.json'
POLICY_SELECTION=ROOT/'outputs/nrmse_revision_20261205/POLICY_SELECTION_V5.json'
REL_TOL=1e-12
_PARENT=None


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parent():
    global _PARENT
    if sha(PARENT)!=PARENT_SHA:raise RuntimeError('Frozen candidate provider changed')
    if _PARENT is None:
        spec=importlib.util.spec_from_file_location('_nrmse_frozen_candidate_provider',PARENT)
        _PARENT=importlib.util.module_from_spec(spec);sys.modules[spec.name]=_PARENT;spec.loader.exec_module(_PARENT)
    return _PARENT


def _validate_selection():
    selected=json.loads(TRAINING_SELECTION.read_text('utf-8-sig'))
    if selected['status']!='complete_training_menu_selection_not_outer_confirmation' or selected['new_outer_score_calls']!=0:
        raise RuntimeError('Complete training-only menu decision required')
    for role,lam,prior in (('Full',FULL_LAMBDA,FULL_PRIOR),('global_same_selected_library',GLOBAL_LAMBDA,GLOBAL_PRIOR)):
        value=selected[role]
        if value['library_size']!=len(SELECTED_HEADS) or value['selected_lambda']!=lam or value['prior']!=prior:
            raise RuntimeError('Source constants differ from the unique training-side decision')
    policy=json.loads(POLICY_SELECTION.read_text('utf-8-sig'))
    if policy['status']!='fixed_discrete_availability_policy_before_new_confirmation' or tuple(policy['variants'])!=IDS or policy['basis']['training_selection_sha256']!=sha(TRAINING_SELECTION) or not policy['no_alpha_module']:
        raise RuntimeError('Source-fixed finite availability policy required')
    for evidence in ('training_selection','reliability_diagnostic'):
        if sha(ROOT/policy['basis'][evidence+'_path'])!=policy['basis'][evidence+'_sha256']:
            raise RuntimeError('Predeclared policy evidence changed')


def contract():
    _validate_selection()
    import library_extension
    extension_sources=library_extension.source_hashes()
    return {'architecture':'common_coordinate_pooled_simplex_ridge','variants':list(IDS),
        'candidate_heads':list(SELECTED_HEADS),'candidate_library_size':len(SELECTED_HEADS),'candidate_provider_sha256':PARENT_SHA,
        'Full_lambda':FULL_LAMBDA,'global_independently_tuned_lambda':GLOBAL_LAMBDA,
        'Full_prior':FULL_PRIOR,'global_independently_tuned_prior':GLOBAL_PRIOR,
        'no_regularization_lambda':0.,'no_regularization_active':FULL_LAMBDA!=0,
        'development_selection':'15 historical City tasks with availability-matched meta banks, conditional row-routing CV; all libraries/priors/four lambdas retained, independent one-SE choice for block/global. No outer score used.',
        'objective':'Pool meta target events in common coordinates fitted only on outer-permitted training responses; add a single disagreement-scaled squared distance from the source-fixed selected prior vector.',
        'proposal':'512 fixed projected-gradient steps; no MAE selection gate or lambda trial grid at prediction time.',
        'actual_acceptance':'Actual complete post-native pooled MSE plus the same ridge penalty must not exceed the fixed-uniform baseline objective, including that baseline\'s penalty under the selected prior, up to fixed 1e-12*max(1,abs(baseline)). Otherwise uniform fallback.',
        'training_selection_path':str(TRAINING_SELECTION.relative_to(ROOT)).replace('\\','/'),
        'training_selection_sha256':sha(TRAINING_SELECTION),
        'availability_backoff_policy_path':str(POLICY_SELECTION.relative_to(ROOT)).replace('\\','/'),
        'availability_backoff_policy_sha256':sha(POLICY_SELECTION),
        'availability_backoff':'If any parent permitted-response row is empty, all continuous groups use fixed uniform weights over the selected library. No protocol/country name or error value is used. Global shares this backoff, uniform is always fixed, and no_availability_backoff only disables this Boolean rule.',
        'regularization_activity':'The regularization intervention is inactive when availability backoff fixes the weights. Cold strict superiority to uniform is not claimed; continuous equality is required.',
        'OOF_alpha_calibrator_added':False,
        'external_scope':'Explicit Defra/CEADs actual native hook on the entire matrix, with one continuous group; no City convexity shortcut or postprojection global-optimum claim.',
        'transport':'Own fit inverse -> canonical/source values -> common outer-training coordinate map. Meta-free outer-log negative predictions receive explicit nonnegative-domain Phi; known/truth/cache arrays never modified. External percent divisors are mapped through source units.',
        'encoded_policy':'Actual base/soft/hard reconstruction and equal-view own-fit encoded MSE selection retained from the independently evaluated ea93 typed branch; no old final encoded outputs copied.',
        'validation_availability_policy':'If any permitted-response row is empty, replace the first validation mask by seeded whole-response hiding of known rows at rate .16; keep the source-family view. Exactly three bank batches, with no per-column18 cap in the whole-response view.',
        'cost_scope':'Same candidate-provider internal fitting policies; routing regularization is not a claim of fewer expert fits.',
        'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in (Path(__file__),HERE/'routing_core.py',HERE/'external_routing.py',HERE/'external_interface.py',HERE/'library_extension.py',HERE/'availability_cache.py',HERE/'availability_masks.py',PARENT,TRAINING_SELECTION,POLICY_SELECTION)}|extension_sources}


def _restrict_views(problem,names):
    if problem['views']==list(names):return problem
    selected=[i for i,name in enumerate(problem['views']) if name in names]
    if not selected:raise ValueError('No registered selector view')
    mask=np.isin(problem['view'],selected);out=dict(problem)
    for key in ('X','y','row','field','group','view','own_X','own_y'):
        if key in problem:out[key]=problem[key][mask].copy()
    remap={old:new for new,old in enumerate(selected)}
    out['view']=np.array([remap[int(i)] for i in out['view']],int)
    out['views']=[problem['views'][i] for i in selected]
    out['contexts']=[problem['contexts'][i] for i in selected]
    return out


def _encoded_risk(states,views,cols):
    losses=[]
    for state,view in zip(states,views):
        mask=view['validation']&cols[None,:]
        if not mask.any():return None
        residual=state[mask]-view['evaluation'].truth_norm[mask]
        if not np.isfinite(residual**2).all():raise ArithmeticError('Nonfinite encoded meta risk')
        losses.append(float(np.mean(residual**2)))
    return float(np.mean(losses))


def _accept(value,baseline):
    return value is not None and baseline is not None and value<=baseline+REL_TOL*max(1.,abs(baseline))


def _penalty(problem,route):
    count=route['supports'].sum(axis=1)
    exposure=count/len(problem['y'])
    d=route['disagreement_scaled']*route['numeric_scale']**2
    return float(route['ridge_lambda']*np.sum(exposure*d*np.sum((route['weights']-route['prior_vector'][None,:])**2,axis=1)))


def _infer_domain(bundle,domain):
    if domain in ('defra','ceads'):return domain
    if domain is not None:raise ValueError('Unregistered external domain')
    fields=bundle.data.features
    if 'carbon_total' in fields and any(f.startswith('carbon__') for f in fields):return 'ceads'
    if any(f.startswith('composition_msw_') for f in fields) and any(f.startswith('waste_treatment_') for f in fields):return 'defra'
    raise ValueError('Custom hook requires explicit validated external domain')


def _require_custom_callbacks(projection,fold_factory,sanitizer,signature_fn):
    if projection is not None and not all(callable(x) for x in (projection,fold_factory,sanitizer,signature_fn)):
        raise ValueError('Every custom-domain callback must be supplied explicitly; no City defaults')


def _validate_input(bundle,model,projection,sanitizer,signature_fn):
    if projection is None:
        model.guard.assert_sanitized(bundle)
    else:
        # Retain strict numeric-alias isolation while allowing the exact public
        # fields restored by the registered domain sanitizer. Re-sanitization
        # must reproduce the supplied input, including its public metadata.
        external._assert_safe(bundle)
        rebuilt=sanitizer(bundle)
        external._assert_safe(rebuilt)
        if signature_fn(rebuilt)!=signature_fn(bundle):
            raise ValueError('Custom input differs from the registered domain-safe public view')


def apply_cached(bundle,cache,variant='Full',projection=None,fold_factory=None,
                 sanitizer=None,signature_fn=None,model_module=None,domain=None,
                 head_names=None):
    _require_custom_callbacks(projection,fold_factory,sanitizer,signature_fn)
    _validate_selection()
    if variant not in IDS:raise ValueError(variant)
    heads=tuple(head_names or cache.get('candidate_head_names',HEADS))
    if heads!=SELECTED_HEADS:
        raise ValueError('Input candidate library differs from the source-fixed selected library')
    model=model_module or parent()
    if sha(PARENT)!=PARENT_SHA:raise RuntimeError('Candidate source changed')
    _validate_input(bundle,model,projection,sanitizer,signature_fn)
    factory=fold_factory or model.common.split_data
    sanitize=sanitizer or model.guard.sanitize_bundle
    signature=signature_fn or model.guard.view_signature
    before=signature(bundle);began=time.perf_counter()
    callbacks={'fold_factory':factory,'sanitizer':sanitize,'signature_fn':signature}
    expected,policy=availability_cache.masks_for(bundle,cache['seed'],model)
    if [v['name'] for v in cache['metas']]!=[name for name,_ in expected] or any(
            not np.array_equal(v['validation'],mask) or not np.array_equal(v['fit_mask'],bundle.fixed_mask&~mask)
            for v,(_,mask) in zip(cache['metas'],expected)):
        raise ValueError('Cached validation views do not follow the source-fixed availability policy')
    custom=projection is not None
    if custom:
        domain=_infer_domain(bundle,domain)
        problem=external.make_external_training_problem(bundle,cache,domain=domain,model_module=model,projection=projection,head_names=heads,**callbacks)
    else:
        problem=core.make_training_problem(bundle,cache,model_module=model,head_names=heads,**callbacks)
    if variant=='no_matched_view':problem=_restrict_views(problem,['source_family'])
    cont=problem['cont'];binary=~cont;full=cache['full']
    if any(set(full[k])!=set(heads) for k in ('raw','projected','uncertainty')):
        raise ValueError('Complete registered full candidate bank required')
    logs=[];native_calls=0;pcat_calls=0

    def native(safe,raw):
        nonlocal native_calls
        native_calls+=1
        if custom:
            out,_=problem['bridge'].project(safe,raw)
        else:out=model._call(model.common.fixed_projection,safe,raw)
        out[safe.fixed_mask]=safe.data.model_values[safe.fixed_mask]
        return out

    def typed(safe,raw):
        nonlocal pcat_calls
        out=native(safe,raw)
        if variant!='no_Pcat' and binary.any():
            out=model.encoded_projection.project(safe,out)[0];pcat_calls+=1
        return out

    requested_sharing='global' if variant=='global_weights' else ('uniform' if variant=='uniform_weights' else 'block')
    empty_rows=int(np.sum(~bundle.fixed_mask.any(axis=1)))
    backoff=empty_rows>0 and variant not in ('no_availability_backoff','uniform_weights')
    sharing='uniform' if backoff else requested_sharing
    lam=GLOBAL_LAMBDA if variant=='global_weights' else FULL_LAMBDA
    prior=GLOBAL_PRIOR if variant=='global_weights' else FULL_PRIOR
    if variant=='no_regularization':lam=0.
    all_rows=np.arange(problem['n_rows'])
    fit_lambda=0. if sharing=='uniform' else lam
    route=core.fit_route(problem,sharing,fit_lambda,all_rows,prior)
    uniform=core.fit_route(problem,'uniform',fit_lambda,all_rows,prior)
    folds=np.zeros(problem['n_rows'],int)
    if custom:
        baseline=external.evaluate_external_route(problem,{0:uniform},folds)
        proposed=baseline if sharing=='uniform' else external.evaluate_external_route(problem,{0:route},folds)
    else:
        baseline=core.evaluate_route(problem,[uniform],folds)
        proposed=baseline if sharing=='uniform' else core.evaluate_route(problem,[route],folds)
    penalty=_penalty(problem,route)
    proposed_penalty=penalty
    objective=proposed['MSE']+penalty
    baseline_penalty=_penalty(problem,uniform)
    baseline_objective=baseline['MSE']+baseline_penalty
    accepted=_accept(objective,baseline_objective)
    if not accepted:route=uniform;penalty=baseline_penalty
    weights=route['weights']
    logs.append({'stage':'continuous_pooled_ridge','sharing':sharing,'requested_sharing':requested_sharing,'lambda':lam,'prior':prior,
        'parent_empty_response_rows':empty_rows,'availability_backoff_applied':backoff,
        'continuous_learning_active':sharing!='uniform',
        'regularization_applied':sharing!='uniform' and lam>0 and accepted,
        'regularization_intervention_active':variant=='no_regularization' and not backoff,
        'accepted':accepted,'baseline_actual_pooled_MSE':baseline['MSE'],
        'baseline_ridge_penalty':baseline_penalty,'baseline_actual_objective':baseline_objective,
        'proposed_actual_pooled_MSE':proposed['MSE'],'proposed_ridge_penalty':proposed_penalty,
        'proposed_objective':objective,'used_objective':objective if accepted else baseline_objective,
        'fallback':None if accepted else 'uniform_actual_objective_guard',
        'eligible_groups':int(route['eligible'].sum()),'total_groups':len(problem['groups']),
        'meta_target_events':len(problem['y']),'weights':weights.copy()})
    # Use the actual corrected selected states for categorical base construction.
    # An external schema is all-continuous, so no typed branch can be invented.
    views=[c['view'] for c in problem['contexts']]
    meta_states=[]
    for context in problem['contexts']:
        view=context['view'];states=context['common_states'];common=states[0].copy()
        for g,cols in enumerate(problem['columns']):
            common[:,cols]=np.tensordot(weights[g],states[:,:,cols],axes=(0,0))
        if custom:
            source=external.normalized_to_source(common,bundle.transforms.to_dict('records'))
            own=external.source_to_normalized(source,view['safe'].transforms.to_dict('records'))
        else:own=model.common.to_normalized(view['safe'],model.common.to_physical(bundle,common))
        own[view['safe'].fixed_mask]=view['safe'].data.model_values[view['safe'].fixed_mask]
        meta_states.append(native(view['safe'],own))
    full_common=[];full_events=[]
    for head in heads:
        if custom:state,events,_=external.transport_to_common(bundle,bundle,full['projected'][head],domain)
        else:state,events,_=core.transport_to_common(bundle,bundle,full['projected'][head],model)
        full_common.append(state);full_events.extend([{'head':head,**event} for event in events])
    full_common=np.stack(full_common);raw=full_common[0].copy()
    unc=full['uncertainty']['reference_consensus'].copy()
    for g,cols in enumerate(problem['columns']):
        w=weights[g];mixed=np.tensordot(w,full_common[:,:,cols],axes=(0,0))
        raw[:,cols]=mixed
        U=np.stack([full['uncertainty'][h][:,cols] for h in heads])
        spread=np.tensordot(w,(full_common[:,:,cols]-mixed[None,:,:])**2,axes=(0,0))
        unc[:,cols]=np.tensordot(w,U,axes=(0,0))+.5*np.sqrt(np.maximum(spread,0))
    raw[bundle.fixed_mask]=bundle.data.model_values[bundle.fixed_mask]
    base_full=typed(bundle,raw)
    out=base_full
    if binary.any():
        if custom:raise ValueError('Current external schemas must be entirely continuous')
        groups=model._binary_groups(bundle)
        if not np.array_equal(np.logical_or.reduce([cols for _,cols in groups]),binary):
            raise ValueError('Incomplete typed encoded groups')
        base_meta=[typed(view['safe'],state) for view,state in zip(views,meta_states)]
        encoded_banks=[]
        for view,base in zip(views,base_meta):
            options={'base':base}
            for head in ('soft','hard'):
                value=base.copy();value[:,binary]=view['cache']['encoded']['raw'][head][:,binary]
                options[head]=typed(view['safe'],value)
            encoded_banks.append(options)
        full_encoded={'base':base_full}
        for head in ('soft','hard'):
            value=base_full.copy();value[:,binary]=full['encoded']['raw'][head][:,binary]
            full_encoded[head]=typed(bundle,value)
        selected={};details={}
        for name,cols in groups:
            coverage=[];samples=[]
            for view,options in zip(views,encoded_banks):
                target=view['validation']&cols[None,:];y=view['evaluation'].original_values[target]
                coverage.append({'targets':len(y),'positive':int(np.sum(y==1)),'negative':int(np.sum(y==0)),'binary_labels':bool(np.isin(y,[0,1]).all())})
                if len(y):samples.append((np.column_stack([options[h][target] for h in ENCODED_HEADS]),view['evaluation'].truth_norm[target]))
            eligible=all(c['targets'] and c['positive'] and c['negative'] and c['binary_labels'] for c in coverage)
            ew=np.array([1.,0.,0.])
            if variant!='no_conditional_head' and eligible:
                # The unchanged ea93 three-simplex solver is loaded literally.
                ew=_encoded_fit(samples)
            selected[name]=ew;details[name]=(eligible,coverage)
        def encoded_states():
            states=[x.copy() for x in base_meta]
            for name,cols in groups:
                for i,bank in enumerate(encoded_banks):states[i][:,cols]=sum(w*bank[h][:,cols] for h,w in zip(ENCODED_HEADS,selected[name]))
            return [typed(v['safe'],x) for v,x in zip(views,states)]
        proposed_encoded=encoded_states()
        for name,cols in groups:
            eligible,coverage=details[name]
            baseline_risk=_encoded_risk(base_meta,views,cols);risk=_encoded_risk(proposed_encoded,views,cols)
            keep=variant!='no_conditional_head' and eligible and _accept(risk,baseline_risk)
            if not keep:selected[name]=np.array([1.,0.,0.])
            logs.append({'stage':'encoded_simplex','source':name,'weights':selected[name].tolist(),
                'eligible':eligible,'coverage':coverage,'accepted':keep,
                'baseline_postprojection_MSE':baseline_risk,'candidate_postprojection_MSE':risk})
        out=base_full.copy()
        for name,cols in groups:
            ew=selected[name];out[:,cols]=sum(w*full_encoded[h][:,cols] for h,w in zip(ENCODED_HEADS,ew))
            u={'base':full['uncertainty']['reference_consensus'],**full['encoded']['uncertainty']}
            unc[:,cols]=sum(w*u[h][:,cols] for h,w in zip(ENCODED_HEADS,ew))
        checked=encoded_states()
        for name,cols in groups:
            baseline_risk=_encoded_risk(base_meta,views,cols)
            if baseline_risk is not None and not _accept(_encoded_risk(checked,views,cols),baseline_risk):
                raise ArithmeticError('Combined encoded state violated its unchanged MSE gate')
        out=typed(bundle,out)
    out[bundle.fixed_mask]=bundle.data.model_values[bundle.fixed_mask]
    if not np.isfinite(out).all() or not np.isfinite(unc).all() or np.any(unc<0):raise ArithmeticError('Invalid final predictor output')
    if signature(bundle)!=before:raise AssertionError('Router mutated sanitized input')
    trace={'architecture':'common_coordinate_pooled_simplex_ridge','variant':variant,'continuous_candidate_heads':list(heads),
        'continuous_weights':weights,'continuous_groups':problem['groups'],'continuous_lambda':lam,
        'continuous_prior':prior,'global_tuned_lambda':GLOBAL_LAMBDA,'no_regularization_active':FULL_LAMBDA!=0,
        'selector_views':problem['views'],'actual_encoded_reconstructed':bool(binary.any()),
        'old_final_predictions_copied':False,'new_fits':0,'fitted_cache_batches_consumed':3,
        'native_calls':native_calls+baseline['native_calls']+(0 if proposed is baseline else proposed['native_calls']),'Pcat_calls':pcat_calls,
        'full_common_domain_events':full_events,'native_domain':domain if custom else 'city',
        'availability_policy':policy,'availability_fit_ledger':cache.get('availability_fit_ledger'),
        'parent_empty_response_rows':empty_rows,'availability_backoff_applied':backoff,
        'continuous_sharing_requested':requested_sharing,'continuous_sharing_used':sharing,
        'regularization_intervention_active':variant=='no_regularization' and not backoff,
        'availability_backoff_intervention_active':variant=='no_availability_backoff' and empty_rows>0,
        'OOF_alpha_calibrator_added':False,
        'custom_postprojection_global_optimum_claimed':False,'uncertainty_calibrated':False,
        'operator_elapsed_seconds':time.perf_counter()-began,'final_native_projection_required':True}
    return out,np.maximum(unc,1e-4),logs,trace


def _encoded_fit(samples):
    # Identical fixed-512 PGD algebra to ea93._fit, no new tuning dimension.
    w=np.full(3,1/3)
    scale=max([1.]+[float(np.max(np.abs(a),initial=0)) for x,y in samples for a in (x,y)])
    gram=np.zeros((3,3));cross=np.zeros(3)
    for x,y in samples:
        x=x/scale;y=y/scale;gram+=(x.T@x)/len(y);cross+=(x.T@y)/len(y)
    gram/=len(samples);cross/=len(samples)
    largest=float(np.linalg.eigvalsh(gram)[-1])
    if largest>0:
        for _ in range(512):w=core.simplex_rows((w-(gram@w-cross)/largest)[None,:])[0]
    return w


def fit_cache(bundle,seed,projection=None,fold_factory=None,sanitizer=None,signature_fn=None,extension_workdir=None):
    _require_custom_callbacks(projection,fold_factory,sanitizer,signature_fn)
    _validate_selection()
    if len(SELECTED_HEADS)==11 and extension_workdir is None:
        raise ValueError('An explicit unique extension_workdir is required before fitting an eleven-head library')
    model=parent()
    _validate_input(bundle,model,projection,sanitizer,signature_fn)
    callbacks={'projection':projection,'fold_factory':fold_factory or model.common.split_data,
        'sanitizer':sanitizer or model.guard.sanitize_bundle,'signature_fn':signature_fn or model.guard.view_signature}
    cache=availability_cache.fit_cache(bundle,seed,model=model,callbacks=callbacks,
        validate=lambda own:_validate_input(own,model,projection,callbacks['sanitizer'],callbacks['signature_fn']))
    if len(SELECTED_HEADS)==11:
        import library_extension
        cache,receipt=library_extension.extend_cache(bundle,cache,seed,model_module=model,callbacks=callbacks,
            include_full=True,workdir=extension_workdir)
    return cache


def predict(bundle,seed,variant='Full',projection=None,fold_factory=None,sanitizer=None,signature_fn=None,domain=None,extension_workdir=None):
    cache=fit_cache(bundle,seed,projection=projection,fold_factory=fold_factory,sanitizer=sanitizer,signature_fn=signature_fn,extension_workdir=extension_workdir)
    return apply_cached(bundle,cache,variant,projection=projection,fold_factory=fold_factory,sanitizer=sanitizer,signature_fn=signature_fn,domain=domain)
