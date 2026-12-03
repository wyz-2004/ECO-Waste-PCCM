"""Typed, structurally consistent calibration of unchanged frozen experts.

The two meta masks contain only the supplied parent's fixed labels. Every
meta model receives a separately sanitized, fit-only Bundle. The evaluator's
labels are reconstructed by the selector, never passed to an expert.
"""
from __future__ import annotations
from pathlib import Path
import os,sys,time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
for path in [HERE,ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps',
             ROOT/'code/supplemental_20261030',ROOT/'code/consensus_suite_20261202',
             ROOT/'code/model_revision_20261203',ROOT/'code']:
    if str(path) not in sys.path:sys.path.insert(0,str(path))
import numpy as np
from threadpoolctl import threadpool_limits
import common,models,suite_core
import protocol_guard as guard
import masked_knn
import validation
import encoded_projection
import expert_bank
import encoded_classifier

IDS=['reference_consensus','semantic_consensus','semantic_stable_fusion',
     'semantic_expert_router','semantic_expert_router_pooled','semantic_joint_router']
HEADS=['extratrees','extratrees_asinh','source_balanced_extratrees','knn','overlap_knn','median']
GRID=(0.,.25,.5,.75,1.)
PRIOR_ROWS=20.
PURE_SWITCH_MIN_ROWS=100
VERSION='typed-consistent-calibration-v1'

def continuous(bundle):
    return np.array(['::' not in f and f not in bundle.data.binary_features for f in bundle.data.features],bool)

def _call(projection,bundle,raw):
    out,diag=projection(bundle,np.array(raw,copy=True))
    if out.shape!=bundle.fixed_mask.shape or not np.isfinite(out).all():raise AssertionError('Nonfinite native projection')
    return out

def _heads(bundle,seed,projection,fold_factory=None):
    raw,unc,logs,trace=suite_core.predict(bundle,seed,projection=projection,fold_factory=fold_factory)
    parts=trace['components']
    raws={'reference_consensus':raw,'l2':parts['raw_l2'],'missforest':parts['raw_mf']}
    uncertainty={'reference_consensus':unc,'l2':parts['uncertainty_l2'],'missforest':parts['uncertainty_mf']}
    bank=expert_bank.fit_bank(bundle,seed,projection=projection)
    raws.update(bank['raw']);uncertainty.update(bank['uncertainty'])
    for name,method in [('knn','KNN'),('median','Median')]:
        pred,proxy,_=models.predict(bundle,method,seed)
        raws[name]=pred;uncertainty[name]=proxy
    overlap=masked_knn.predict(bundle)
    raws['overlap_knn']=overlap['mean'];uncertainty['overlap_knn']=overlap['uncertainty']
    projected={name:_call(projection,bundle,value) for name,value in raws.items()}
    return {'raw':raws,'projected':projected,'uncertainty':uncertainty,
            'metadata':{'core_selection':logs,'tree_bank':bank['metadata']},'core_trace':trace,
            'encoded':encoded_classifier.fit_encoded(bundle,seed)}

def fit_cache(bundle,seed,projection=None,fold_factory=None,sanitizer=None,signature_fn=None):
    """Fit the full bank once and independent banks on the two meta folds."""
    apply=projection or common.fixed_projection
    factory=fold_factory or common.split_data
    sanitize=sanitizer or guard.sanitize_bundle
    signature=signature_fn or guard.view_signature
    before=signature(bundle);start=time.perf_counter()
    metas=[]
    masks=validation.validation_masks(bundle,seed)
    with threadpool_limits(limits=1):
        for name,mask in masks:
            if (mask&~bundle.fixed_mask).any():raise AssertionError('Meta targets outside supplied fixed pool')
            fit_mask=bundle.fixed_mask&~mask
            evaluation=factory(bundle.schema,bundle.test_mask,fit_mask=fit_mask)
            safe=sanitize(evaluation)
            if not safe.transforms.equals(evaluation.transforms):raise AssertionError('Sanitizer changed meta coordinates')
            if not np.array_equal(safe.fixed_mask,fit_mask):raise AssertionError('Meta fitting roles changed')
            meta_signature=signature(safe)
            print('META FIT START '+name+' labels='+str(mask.sum()),flush=True)
            heads=_heads(safe,seed,apply,fold_factory)
            if signature(safe)!=meta_signature:raise AssertionError('Expert changed meta model input')
            metas.append({'name':name,'validation':mask.copy(),'fit_mask':fit_mask.copy(),
                'transforms':evaluation.transforms.to_dict('records'),'model_input_signature':meta_signature,**heads})
            print('META FIT DONE '+name,flush=True)
        full=_heads(bundle,seed,apply,fold_factory)
    if signature(bundle)!=before:raise AssertionError('Expert changed full model input')
    return {'version':VERSION,'seed':int(seed),'model_input_signature':before,
        'outer_transforms':bundle.transforms.to_dict('records'),'metas':metas,'full':full,
        'reference_raw':full['raw']['reference_consensus'].copy(),
        'reference_uncertainty':full['uncertainty']['reference_consensus'].copy(),
        'validation_diagnostics':validation.validation_diagnostics(bundle,masks),
        'elapsed_seconds':time.perf_counter()-start,'label_storage':'No evaluator truth arrays stored',
        'native_projection_required':True}

def _blocks(bundle,custom_domain):
    cont=continuous(bundle)
    if custom_domain:return [('all_continuous',cont)] if cont.any() else []
    assigned=np.zeros_like(cont);blocks=[]
    for name,columns in common.closure_groups(bundle.data.features).items():
        cols=np.zeros_like(cont);cols[columns]=True;cols&=cont
        if cols.any():blocks.append(('account:'+name,cols));assigned|=cols
    for j in np.flatnonzero(cont&~assigned):
        cols=np.zeros_like(cont);cols[j]=True;blocks.append(('field:'+bundle.data.features[j],cols))
    return blocks

def _meta_views(bundle,cache,factory,sanitizer,signature):
    views=[]
    for meta in cache['metas']:
        val=np.asarray(meta['validation'],bool)
        assert not (val&~bundle.fixed_mask).any()
        assert np.array_equal(meta['fit_mask'],bundle.fixed_mask&~val)
        evaluation=factory(bundle.schema,bundle.test_mask,fit_mask=meta['fit_mask'])
        if evaluation.transforms.to_dict('records')!=meta['transforms']:raise AssertionError('Meta cached coordinates changed')
        safe=sanitizer(evaluation)
        if signature(safe)!=meta['model_input_signature']:raise AssertionError('Meta cached training view changed')
        views.append({'evaluation':evaluation,'safe':safe,'validation':val,'cache':meta})
    return views

def _losses(views,predictions,cols):
    values=[]
    for view,pred in zip(views,predictions):
        target=view['validation']&cols[None,:]
        if not target.any():continue
        residual=pred[target]-view['evaluation'].truth_norm[target]
        if not np.isfinite(residual).all():raise AssertionError('Nonfinite training-only meta loss')
        values.append((float(np.mean(np.abs(residual))),float(np.mean(residual*residual))))
    return np.array(values,float).reshape(-1,2)

def _objective(losses,base):
    if not len(losses):return 0.
    a=losses.mean(axis=0);b=base.mean(axis=0)
    return float(.5*(a[0]/max(b[0],1e-8)+np.sqrt(a[1]/max(b[1],1e-16))))

def _allowed(losses,base,per_view=True):
    if not len(losses) or losses.shape!=base.shape:return False
    a,b=(losses,base) if per_view else (losses.mean(axis=0),base.mean(axis=0))
    return bool((a<=b).all())

def _fuse(bundle,heads,beta):
    cont=continuous(bundle);out=heads['raw']['reference_consensus'].copy()
    out[:,cont]=(beta[None,:]*heads['projected']['l2']+(1-beta[None,:])*heads['projected']['missforest'])[:,cont]
    out[bundle.fixed_mask]=bundle.data.model_values[bundle.fixed_mask]
    return out

def _fit_beta(views,cols,prior):
    numerator=denominator=0.;supports=[];details=[]
    for view in views:
        target=view['validation']&cols[None,:]
        if not target.any():continue
        heads=view['cache'];a=heads['projected']['l2'];b=heads['projected']['missforest']
        direction=a[target]-b[target]
        residual=view['evaluation'].truth_norm[target]-b[target]
        numerator+=float(np.mean(direction*residual));denominator+=float(np.mean(direction*direction))
        neff,mass=validation.direction_effective_rows(view['safe'],view['validation'],a,b,cols)
        supports.append(float(neff))
        details.append({'name':heads['name'],'direction_concentration_rows':float(neff),
                        'validation_cells':int(target.sum()),'largest_row_fraction':float(mass.max()/max(mass.sum(),1e-300))})
    n=min(supports) if len(supports)==len(views) else 0.
    fitted=float(np.clip(numerator/denominator,0.,1.)) if denominator>1e-12 else float(prior)
    shrink=n/(n+PRIOR_ROWS)
    return float(prior+shrink*(fitted-prior)),{'prior':float(prior),'least_squares_beta':fitted,
        'direction_concentration_rows':n,'shrinkage':shrink,'views':details}

def _semantic_state(bundle,raw,apply):
    boxed=_call(apply,bundle,raw)
    return encoded_projection.project(bundle,boxed)[0]

def _binary_groups(bundle):
    result={}
    for j,name in enumerate(bundle.data.features):
        if '::' in name or name in bundle.data.binary_features:
            result.setdefault(name.split('::',1)[0],[]).append(j)
    groups=[]
    for name,indices in result.items():
        cols=np.zeros(len(bundle.data.features),bool);cols[indices]=True
        t=bundle.transforms.iloc[indices]
        if t.log1p.to_numpy(bool).any() or not np.array_equal(t.percent_divisor.to_numpy(float),np.ones(len(indices))):
            continue
        groups.append((name,cols))
    return groups

def _encoded_route(bundle,cache,views,validation_raw,raw,unc,apply):
    """Conditional binary heads, scored only as actual feasible typed states."""
    groups=_binary_groups(bundle)
    if not groups:return raw,unc,[]
    binary=np.logical_or.reduce([cols for _,cols in groups])
    full_box=_call(apply,bundle,raw);full_base=encoded_projection.project(bundle,full_box)[0]
    coded=np.array(['::' in name for name in bundle.data.features],bool)
    unc=unc.copy();unc[:,coded]+=.5*np.abs(full_base[:,coded]-full_box[:,coded])
    bases=[_semantic_state(v['safe'],r,apply) for v,r in zip(views,validation_raw)]
    heads={};full_heads={}
    for head in ['soft','hard']:
        states=[]
        for v,base in zip(views,bases):
            trial=base.copy();trial[:,binary]=v['cache']['encoded']['raw'][head][:,binary]
            states.append(_semantic_state(v['safe'],trial,apply))
        heads[head]=states
        trial=full_base.copy();trial[:,binary]=cache['full']['encoded']['raw'][head][:,binary]
        full_heads[head]=_semantic_state(bundle,trial,apply)
    shrink=np.zeros(len(binary));support={};eligible_family={};coverage={}
    for name,cols in groups:
        n=int(np.logical_or.reduce([np.any(v['validation']&cols[None,:],axis=1) for v in views]).sum())
        support[name]=n;shrink[cols]=n/(n+PRIOR_ROWS);details=[]
        for v in views:
            target=v['validation']&cols[None,:]
            y=v['evaluation'].original_values[target]
            details.append({'targets':int(len(y)),'positive_cells':int(np.sum(y==1)),
                            'negative_cells':int(np.sum(y==0)),
                            'binary_values':bool(np.isin(y,[0.,1.]).all())})
        coverage[name]=details
        eligible_family[name]=(len(details)==2 and all(d['positive_cells']>=2 and d['negative_cells']>=2
                                                        and d['binary_values'] for d in details))
    grid={}
    for head in ['soft','hard']:
        for requested in GRID[1:]:
            weight=shrink*requested;states=[]
            for v,base,other in zip(views,bases,heads[head]):
                trial=base.copy()
                trial[:,binary]=((1-weight[None,:])*base+weight[None,:]*other)[:,binary]
                states.append(_semantic_state(v['safe'],trial,apply))
            grid[(head,requested)]=states
    out=full_base.copy();meta_outputs=[base.copy() for base in bases];logs=[];selected=[]
    original=[v['cache']['projected']['reference_consensus'] for v in views]
    for name,cols in groups:
        base_loss=_losses(views,bases,cols);original_loss=_losses(views,original,cols)
        # A structural projection may free squared-error risk while changing
        # MAE. Retain its MAE gains, and use the original fixed-half MSE as the
        # ceiling rather than insisting that every later module improve every
        # preceding module. All losses are actual post-projection states.
        ceiling=original_loss.copy()
        if len(ceiling):ceiling[:,0]=np.minimum(ceiling[:,0],base_loss[:,0])
        options=[(_objective(base_loss,original_loss),0.,0,'base')];trials=[]
        for index,head in enumerate(['soft','hard'],1):
            for requested in GRID[1:]:
                weight=float(shrink[cols][0])*requested
                loss=_losses(views,grid[(head,requested)],cols)
                accepted=(eligible_family[name] and len(loss)==len(ceiling)==len(views)==2
                          and _allowed(loss,ceiling,True))
                objective=_objective(loss,original_loss)
                trials.append({'head':head,'requested_lambda':requested,'applied_lambda':weight,
                               'eligible':accepted,'objective':objective,'view_mae_mse':loss.tolist()})
                if accepted:options.append((objective,weight,index,head))
            if support[name]>=PURE_SWITCH_MIN_ROWS:
                loss=_losses(views,heads[head],cols)
                accepted=(eligible_family[name] and len(loss)==len(ceiling)==len(views)==2
                          and _allowed(loss,ceiling,True) and bool(np.all(np.any(loss<ceiling,axis=1))))
                objective=_objective(loss,original_loss)
                trials.append({'head':head,'applied_lambda':1.,'unshrunk_switch':True,
                               'eligible':accepted,'objective':objective,'view_mae_mse':loss.tolist()})
                if accepted:options.append((objective,1.,index,head))
        objective,weight,_,head=min(options)
        if head!='base':
            out[:,cols]=((1-weight)*full_base+weight*full_heads[head])[:,cols]
            unc[:,cols]=((1-weight)*unc+weight*cache['full']['encoded']['uncertainty'][head]
                         +.5*weight*np.abs(full_base-full_heads[head]))[:,cols]
            for i,base in enumerate(bases):
                meta_outputs[i][:,cols]=((1-weight)*base+weight*heads[head][i])[:,cols]
        selected.append((name,cols,ceiling,head!='base'))
        logs.append({'stage':'conditional_binary_source','source':name,'validation_coverage':coverage[name],
            'eligible_positive_negative_coverage':eligible_family[name], 'distinct_validation_rows':support[name],
            'selected_head':head,'applied_lambda':weight,'objective':objective,
            'base_view_mae_mse':base_loss.tolist(),'original_reference_view_mae_mse':original_loss.tolist(),
            'applied_loss_ceiling':ceiling.tolist(),'trials':trials})
    applied=[_semantic_state(v['safe'],r,apply) for v,r in zip(views,meta_outputs)]
    for name,cols,ceiling,changed in selected:
        if changed and len(ceiling)==2 and not _allowed(_losses(views,applied,cols),ceiling,True):
            raise AssertionError('Applied encoded router violates two-view guard: '+name)
    return _semantic_state(bundle,out,apply),unc,logs

def apply_cached(bundle,cache,candidate,projection=None,fold_factory=None,sanitizer=None,signature_fn=None):
    if candidate not in IDS:raise ValueError(candidate)
    apply=projection or common.fixed_projection;factory=fold_factory or common.split_data
    sanitize=sanitizer or guard.sanitize_bundle;signature=signature_fn or guard.view_signature
    if signature(bundle)!=cache['model_input_signature'] or bundle.transforms.to_dict('records')!=cache['outer_transforms']:
        raise AssertionError('Full cached fitting view changed')
    raw=cache['reference_raw'].copy();unc=cache['reference_uncertainty'].copy();logs=[]
    if candidate=='reference_consensus':return raw,unc,logs,{'candidate':candidate,'version':VERSION}
    if candidate!='semantic_consensus':
        views=_meta_views(bundle,cache,factory,sanitize,signature)
        cols_all=continuous(bundle);beta=np.full(len(cols_all),.5)
        proposed,global_log=_fit_beta(views,cols_all,.5)
        # The global estimate is a shrunken prior; each local applied weight
        # still has to pass both actual meta masks against fixed-half.
        beta[cols_all]=proposed
        logs.append({'stage':'global_direction_shrinkage',**global_log,'proposed_beta':proposed})
        blocks=_blocks(bundle,projection is not None)
        if blocks:
            count=np.sum([cols.astype(int) for _,cols in blocks],axis=0)
            if np.any(count[cols_all]!=1) or np.any(count[~cols_all]):raise AssertionError('Selection blocks overlap or omit continuous fields')
        local_logs=[];proposals=[];option=np.full(len(cols_all),.5)
        for name,cols in blocks:
            chosen,detail=_fit_beta(views,cols,proposed)
            option[cols]=chosen;proposals.append((name,cols,chosen,detail))
        baseline=[v['cache']['projected']['reference_consensus'] for v in views]
        candidate_states=[_call(apply,v['safe'],_fuse(v['safe'],v['cache'],option)) for v in views]
        for name,cols,chosen,detail in proposals:
            base_loss=_losses(views,baseline,cols);loss=_losses(views,candidate_states,cols)
            accepted=_allowed(loss,base_loss,True)
            beta[cols]=chosen if accepted else .5
            local_logs.append({'stage':'stable_block_fusion','block':name,**detail,
                'proposed_beta':chosen,'applied_beta':float(beta[cols][0]),'accepted':accepted,
                'base_view_mae_mse':base_loss.tolist(),'applied_view_mae_mse':loss.tolist()})
        raw=_fuse(bundle,cache['full'],beta)
        cont=continuous(bundle);full=cache['full']
        unc[:,cont]=(beta[None,:]*full['uncertainty']['l2']+(1-beta[None,:])*full['uncertainty']['missforest']
                     +.5*np.abs(full['projected']['l2']-full['projected']['missforest']))[:,cont]
        logs+=local_logs
        if 'expert_router' in candidate or candidate=='semantic_joint_router':
            validation_raw=[_fuse(v['safe'],v['cache'],beta) for v in views]
            per_view=candidate=='semantic_expert_router'
            native_base=[_call(apply,v['safe'],r) for v,r in zip(views,validation_raw)]
            shrink_vector=np.zeros(len(cols_all));row_counts={};shrinkages={}
            for name,cols in blocks:
                nrows=int(np.logical_or.reduce([np.any(v['validation']&cols[None,:],axis=1) for v in views]).sum())
                shrink=nrows/(nrows+PRIOR_ROWS)
                row_counts[name]=nrows;shrinkages[name]=shrink;shrink_vector[cols]=shrink
            # Native city projection factors over the explicit accounting
            # blocks. Batch all block trials in one state per head/lambda,
            # then extract each block's exact post-projection loss. Custom
            # domains use a single block, retaining their full native coupling.
            grid_states={}
            for head in HEADS:
                for requested in GRID[1:]:
                    weight=shrink_vector*requested;states=[]
                    for view,base in zip(views,validation_raw):
                        trial=base.copy()
                        trial[:,cols_all]=((1-weight[None,:])*base+weight[None,:]*view['cache']['projected'][head])[:,cols_all]
                        trial[view['safe'].fixed_mask]=view['safe'].data.model_values[view['safe'].fixed_mask]
                        states.append(_call(apply,view['safe'],trial))
                    grid_states[(head,requested)]=states
                pure=[]
                for view,base in zip(views,validation_raw):
                    trial=base.copy()
                    trial[:,cols_all]=view['cache']['projected'][head][:,cols_all]
                    trial[view['safe'].fixed_mask]=view['safe'].data.model_values[view['safe'].fixed_mask]
                    pure.append(_call(apply,view['safe'],trial))
                grid_states[(head,'pure')]=pure
            accepted_blocks=[]
            for name,cols in blocks:
                base_loss=_losses(views,native_base,cols)
                nrows=row_counts[name];shrink=shrinkages[name]
                options=[(_objective(base_loss,base_loss),0.,0,'base')];trials=[]
                for index,head in enumerate(HEADS,1):
                    for requested in GRID[1:]:
                        weight=shrink*requested
                        loss=_losses(views,grid_states[(head,requested)],cols)
                        accepted=_allowed(loss,base_loss,per_view);objective=_objective(loss,base_loss)
                        trials.append({'head':head,'requested_lambda':requested,'applied_lambda':weight,
                                       'eligible':accepted,'objective':objective,'view_mae_mse':loss.tolist()})
                        if accepted:options.append((objective,weight,index,head))
                    if nrows>=PURE_SWITCH_MIN_ROWS:
                        loss=_losses(views,grid_states[(head,'pure')],cols)
                        accepted=(len(loss)==len(base_loss)==len(views)==2
                                  and _allowed(loss,base_loss,True)
                                  and bool(np.all(np.any(loss<base_loss,axis=1))))
                        objective=_objective(loss,base_loss)
                        trials.append({'head':head,'requested_lambda':1.,'applied_lambda':1.,
                            'unshrunk_switch':True,'minimum_distinct_rows':PURE_SWITCH_MIN_ROWS,
                            'guard':'both views nonworsening MAE/MSE and each view improves at least one',
                            'eligible':accepted,'objective':objective,'view_mae_mse':loss.tolist()})
                        if accepted:options.append((objective,1.,index,head))
                objective,weight,_,head=min(options)
                accepted_blocks.append((name,cols,base_loss,weight==1.))
                if head!='base':
                    previous=raw.copy()
                    raw[:,cols]=((1-weight)*raw+weight*full['projected'][head])[:,cols]
                    unc[:,cols]=((1-weight)*unc+weight*full['uncertainty'][head]
                        +.5*weight*np.abs(previous-full['projected'][head]))[:,cols]
                    for i,view in enumerate(views):
                        validation_raw[i][:,cols]=((1-weight)*validation_raw[i]+weight*view['cache']['projected'][head])[:,cols]
                logs.append({'stage':'extra_head_selection','block':name,'distinct_validation_rows':nrows,
                    'prior_rows':PRIOR_ROWS,'row_shrinkage':shrink,'per_view_guard':per_view,
                    'selected_head':head,'applied_lambda':weight,'objective':objective,
                    'base_view_mae_mse':base_loss.tolist(),'trials':trials})
            final_meta=[_call(apply,v['safe'],r) for v,r in zip(views,validation_raw)]
            for name,cols,base_loss,pure_switch in accepted_blocks:
                if len(base_loss) and not _allowed(_losses(views,final_meta,cols),base_loss,per_view or pure_switch):
                    raise AssertionError('Applied combined head state violated meta guard: '+name)
            if candidate=='semantic_joint_router':
                raw,unc,binary_logs=_encoded_route(bundle,cache,views,validation_raw,raw,unc,apply)
                logs+=binary_logs
    # Start from the native delivered state, including its indicator bounds.
    # The sub-simplex SSE comparison is to this feasible-box baseline, not to
    # an unbounded reconstruction that the reference would clip before scoring.
    before=_call(apply,bundle,raw)
    raw,structural=encoded_projection.project(bundle,before)
    encoded=np.array(['::' in f for f in bundle.data.features],bool)
    unc[:,encoded]+=.5*np.abs(raw[:,encoded]-before[:,encoded])
    raw[bundle.fixed_mask]=bundle.data.model_values[bundle.fixed_mask]
    if not np.isfinite(raw).all() or not np.isfinite(unc).all() or np.any(unc<0):raise AssertionError('Invalid final model state')
    logs.append({'stage':'encoded_subsimplex','diagnostics':structural})
    return raw,np.maximum(unc,1e-4),logs,{'candidate':candidate,'version':VERSION,
        'calibration':logs,'outer_input_signature':cache['model_input_signature'],
        'final_projection_required':True,'uncertainty_calibrated':False}

def predict(bundle,seed,candidate='semantic_expert_router',**kwargs):
    cache=fit_cache(bundle,seed,**kwargs)
    raw,unc,logs,trace=apply_cached(bundle,cache,candidate,**kwargs)
    return raw,unc,logs,{'operator':trace,'fitted_cache':cache}
