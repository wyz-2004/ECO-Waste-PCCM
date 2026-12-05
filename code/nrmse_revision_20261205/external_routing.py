"""External transport/evaluation adapter for the common training-only router.

No data loader, estimator fitting, model selection or formal-study authority is
provided here. Optimization remains routing_core.fit_route. A caller must supply
the four authenticated native-domain callbacks and exact three-bank receipts.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from external_interface import (np,check,NativeCallbacks,ExternalProjectionBridge,
                                normalized_to_source,source_to_normalized)

HEADS=('reference_consensus','l2','missforest','extratrees','extratrees_asinh',
       'source_balanced_extratrees','knn','median','overlap_knn')


def _records(safe):
    value=safe.transforms
    return value.to_dict('records') if hasattr(value,'to_dict') else value


def _assert_safe(safe):
    fixed=np.asarray(safe.fixed_mask);test=np.asarray(safe.test_mask)
    check(fixed.dtype==bool and test.dtype==bool and fixed.shape==test.shape and
          not test.any() and np.array_equal(safe.observed_mask,fixed),
          'External model input exposes evaluator roles')
    aliases=[safe.truth_norm,safe.physical,safe.original_values,safe.data.model_values,
             safe.schema.raw_values.to_numpy(float)]
    for value in aliases:
        a=np.asarray(value)
        check(a.shape==fixed.shape and np.isnan(a[~fixed]).all() and
              np.isfinite(a[fixed]).all(),'External model input exposes hidden numeric alias')


def _coupled_features(domain,features):
    if domain=='ceads':
        return np.array([f.startswith(('carbon__','carbon_share__')) or
                         f in {'carbon_total','sector_share_emissions'} for f in features],bool)
    return np.array([f.startswith('composition_msw_') or
                     f.startswith('waste_treatment_') or f=='waste_uncollected_percent'
                     for f in features],bool)


def transport_to_common(common_safe,own_safe,prediction,domain):
    """Source-aware common-domain Phi, including own-fold percent decisions.

    Negative predictions in an outer-log field are floored at zero only where
    the own meta bank had no label. This is a declared transport policy, not an
    equivalence claim. A floor touching a native coupled field is rejected:
    altering a carbon atom/share after the native QP is not a certified shortcut.
    """
    owntr=_records(own_safe);outertr=_records(common_safe)
    source=normalized_to_source(prediction,owntr)
    fixed=np.asarray(own_safe.fixed_mask)
    check(fixed.dtype==bool and source.shape==fixed.shape,'External transport mask')
    known=np.asarray(own_safe.original_values,float)
    check(np.isfinite(known[fixed]).all(),'Own known source values missing')
    source[fixed]=known[fixed]
    check(np.isfinite(source).all(),'Nonfinite own inverse transport')
    logged=np.array([bool(t['log1p']) for t in outertr])
    negative=(source<0)&logged[None,:]
    check(not (negative&fixed).any(),'Known source value outside common log domain')
    changed=negative&~fixed
    coupled=_coupled_features(domain,common_safe.data.features)
    check(not (changed&coupled[None,:]).any(),
          'Common-domain floor would alter a native coupled field; new policy/proof required')
    source[changed]=0.
    common=source_to_normalized(source,outertr)
    check(np.isfinite(common).all(),'Nonfinite external common coordinates')
    events=[{'feature_index':int(j),'feature':common_safe.data.features[j],
             'changed_cells':int(changed[:,j].sum()),
             'changed_parent_permitted_cells':int((changed[:,j]&common_safe.fixed_mask[:,j]).sum()),
             'policy':'meta_free_negative_source_to_zero_before_outer_log'}
            for j in np.flatnonzero(changed.any(axis=0))]
    return common,events,changed


def make_external_training_problem(safe,cache,*,domain,model_module,projection,
                                   fold_factory,sanitizer,signature_fn,head_names=None):
    """Use only parent-permitted meta labels and original own-fit candidates.

    All external features must be explicitly continuous. The single constraint
    group makes the common optimizer learn one vector, rather than independent
    field weights that could violate cross-row inventory equalities.
    """
    callbacks=NativeCallbacks(projection,fold_factory,sanitizer,signature_fn).validate()
    bridge=ExternalProjectionBridge(domain,callbacks)
    _assert_safe(safe)
    names=tuple(head_names if head_names is not None else cache.get('candidate_head_names',HEADS))
    check(len(names)>=2 and len(set(names))==len(names) and all(isinstance(h,str) for h in names),
          'Complete ordered candidate names required')
    if 'candidate_head_names' in cache:
        check(names==tuple(cache['candidate_head_names']),'Explicit candidate order differs from library receipt')
    before=signature_fn(safe)
    check(before==cache['model_input_signature'] and _records(safe)==cache['outer_transforms'],
          'External three-bank input/outer-unit identity differs')
    cont=np.asarray(model_module.continuous(safe),bool)
    check(cont.ndim==1 and cont.all() and len(cont)==safe.fixed_mask.shape[1],
          'Declared external all-continuous schema required')
    views=model_module._meta_views(safe,cache,fold_factory,sanitizer,signature_fn)
    check([v['cache']['name'] for v in views]==['pattern_matched','source_family'],
          'Original two own-fit view order changed')
    truth=source_to_normalized(np.asarray(safe.original_values,float),_records(safe))
    parts=[];contexts=[];diagnostics=[]
    for i,v in enumerate(views):
        _assert_safe(v['safe'])
        val=np.asarray(v['validation'])
        check(val.dtype==bool and val.shape==safe.fixed_mask.shape and
              not (val&~safe.fixed_mask).any() and not (val&v['safe'].fixed_mask).any(),
              'External meta target is unavailable or still used for fitting')
        rows,fields=np.where(val)
        check(len(rows)>0,'Empty external meta target view')
        projected=v['cache']['projected']
        check(set(projected)==set(names),'External complete candidate library changed')
        states=[];bound_events=[]
        for head in names:
            common,events,_=transport_to_common(safe,v['safe'],projected[head],domain)
            states.append(common)
            bound_events.extend([{'head':head,**event} for event in events])
        states=np.stack(states)
        X=states[:,rows,fields].T;y=truth[val]
        check(np.isfinite(X).all() and np.isfinite(y).all(),'Nonfinite external training design')
        parts.append({'X':X,'y':y,'row':rows,'field':fields,
                      'group':np.zeros(len(rows),int),'view':np.full(len(rows),i)})
        contexts.append({'view':v,'common_states':states,'rows':rows,'fields':fields})
        diagnostics.append({'view':v['cache']['name'],'meta_targets':int(len(rows)),
                            'meta_rows':int(len(np.unique(rows))),
                            'common_domain_events':bound_events})
    problem={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    problem.update({'groups':['all_continuous'],'columns':[cont.copy()],
        'views':[v['cache']['name'] for v in views],'n_rows':len(safe.fixed_mask),
        'contexts':contexts,'safe':safe,'model':model_module,'cont':cont,
        'domain':domain,'bridge':bridge,'diagnostics':diagnostics,
        'head_names':names,
        'outer_labels_consumed':0,'automatic_saved_bank_reuse_authorized':False})
    check(signature_fn(safe)==before,'External problem construction mutated model input')
    return problem


def evaluate_external_route(problem,routes,folds):
    """Evaluate each held-row routing fold by a separate whole-matrix native call.

    CEADs constraints cross rows. Splicing differently trained row-fold weights
    into one matrix changes its QP, so no City two-call batching is used. Labels
    enter only the final held-meta risk; the native callback receives safe views.
    """
    safe=problem['safe'];bridge=problem['bridge'];folds=np.asarray(folds)
    check(folds.shape==(problem['n_rows'],) and folds.dtype.kind in 'iu' and
          np.all(folds>=0),'External routing row-fold integer assignment')
    predictions=[];events=[];diagnostics=[];max_change=0.;calls0=bridge.calls
    for context in problem['contexts']:
        v=context['view'];states=context['common_states']
        rows,fields=context['rows'],context['fields']
        prediction=np.full(len(rows),np.nan)
        for f in np.unique(folds[rows]):
            check(int(f) in routes,'Missing external held-row route')
            route=routes[int(f)];w=np.asarray(route['weights'],float)
            check(w.shape==(1,len(problem['head_names'])) and np.isfinite(w).all() and
                  (w>=0).all() and abs(float(w.sum())-1.)<=1e-12,
                  'External native requires one common simplex vector')
            raw=np.tensordot(w[0],states,axes=(0,0))
            source=normalized_to_source(raw,_records(safe))
            own=source_to_normalized(source,_records(v['safe']))
            fixed=v['safe'].fixed_mask
            own[fixed]=v['safe'].data.model_values[fixed]
            corrected,diag=bridge.project(v['safe'],own)
            common,new_events,_=transport_to_common(safe,v['safe'],corrected,problem['domain'])
            held=folds[rows]==f
            prediction[held]=common[rows[held],fields[held]]
            change=np.abs(common[rows[held],fields[held]]-raw[rows[held],fields[held]])
            max_change=max(max_change,float(change.max(initial=0)))
            events.extend([{'view':v['cache']['name'],'fold':int(f),**e} for e in new_events])
            diagnostics.append({'view':v['cache']['name'],'fold':int(f),
                                'held_meta_events':int(held.sum()),'native_diagnostics':diag})
        check(np.isfinite(prediction).all(),'Nonfinite external held-route prediction')
        predictions.append(prediction)
    prediction=np.concatenate(predictions);residual=prediction-problem['y']
    check(np.isfinite(residual**2).all(),'Invalid external held-route residual')
    return {'prediction':prediction,'residual':residual,'count':len(residual),
        'MSE':float(np.mean(residual**2)),'MAE':float(np.mean(abs(residual))),
        'RMSE':float(np.sqrt(np.mean(residual**2))),
        'max_postprojection_change_common':max_change,'native_calls':bridge.calls-calls0,
        'common_domain_events':events,'native_diagnostics':diagnostics,
        'fold_row_splicing_used':False,'postprojection_global_optimum_claimed':False}
