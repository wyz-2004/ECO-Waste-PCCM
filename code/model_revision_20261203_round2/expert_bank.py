"""Three continuous-target ExtraTrees views using supplied visible cells only.

The identity expert is the unchanged frozen continuous-target ExtraTrees.
The second expert uses a training-only asinh coordinate view, restores the
caller's normalized coordinates, and then applies the same native projection.
No validation, benchmark result, schema.raw_values or truth array is read.
The third view changes only predictor screening: pairwise visible-rank relevance
and a fixed source-family budget replace coverage-only ordering.
"""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
for directory in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps',
                  ROOT/'code/supplemental_20261030',ROOT/'code/model_improvement_20261202',ROOT/'code']:
    if str(directory) not in sys.path:sys.path.insert(0,str(directory))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import common
import tree_experts

EXPECTED_TREE_SHA256='b0e9ebf67c8996ba9dd2b3d038bb05e8eb5df5b59418b290d9837a6ce9e4e9f1'
DEFAULT_INCLUDE=('extratrees','extratrees_asinh','source_balanced_extratrees')
SCALE_FLOOR=.1
INVERSE_FLOAT_SAFETY_LIMIT=700.
SOURCE_CORRELATION_MIN_OVERLAP=8
SOURCE_CORRELATION_PRIOR=20.
SOURCE_MAX_SIBLINGS=2
SOURCE_PREDICTOR_BUDGET=36
_FIT_LOCK=threading.RLock()
_CITY_PROJECTION=common.fixed_projection


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {path.relative_to(ROOT).as_posix():_sha(path) for path in
            [Path(__file__),Path(tree_experts.__file__),Path(common.__file__)]}


def _array_sha(values):
    array=np.ascontiguousarray(values)
    return hashlib.sha256(str(array.shape).encode()+array.dtype.str.encode()+array.tobytes()).hexdigest()


def _visible_input(bundle):
    supplied=np.asarray(bundle.data.model_values,float)
    fixed=np.asarray(bundle.fixed_mask)
    if supplied.ndim!=2 or min(supplied.shape)<1 or fixed.dtype!=np.bool_ or fixed.shape!=supplied.shape:
        raise ValueError('A nonempty model matrix and same-shape Boolean fixed mask are required')
    if not np.isfinite(supplied[fixed]).all() or not np.isnan(supplied[~fixed]).all():
        raise ValueError('Visible model values must be finite and every unknown model input must be NaN')
    features=list(bundle.data.features)
    if len(features)!=supplied.shape[1] or any(not isinstance(name,str) for name in features):
        raise ValueError('Frozen feature names must match the model matrix')
    context=bundle.data.context
    if not isinstance(context,pd.DataFrame) or len(context)!=len(supplied) or context.columns.duplicated().any():
        raise ValueError('Public static context must have one row per model row and unique columns')
    # Only these target values are ever copied into a fitting object. No Bundle
    # clone, truth/physical alias, raw source table or city frame reaches trees.
    values=np.full(supplied.shape,np.nan)
    values[fixed]=supplied[fixed]
    continuous=np.array(['::' not in name and name not in bundle.data.binary_features
                         for name in features],bool)
    return values,fixed.copy(),context.copy(deep=True),features,continuous


def _input_signature(values,fixed,context):
    digest=hashlib.sha256()
    digest.update(_array_sha(fixed).encode())
    digest.update(_array_sha(np.where(fixed,values,0.)).encode())
    digest.update(context.to_json(orient='split',force_ascii=True,index=False).encode())
    return digest.hexdigest()


def _median_nonnegative(values):
    """Median of finite nonnegative values without overflowing a central sum."""
    if not len(values):return 0.
    ordered=np.sort(values)
    middle=len(ordered)//2
    if len(ordered)%2:return float(ordered[middle])
    lo,hi=ordered[middle-1:middle+1]
    return float(lo+(hi-lo)/2.)


def _median_finite(values):
    if not len(values):return 0.
    ordered=np.sort(values);middle=len(ordered)//2
    return float(ordered[middle]) if len(ordered)%2 else float(.5*ordered[middle-1]+.5*ordered[middle])


def _asinh_view(values,fixed,continuous):
    transformed=values.copy();scales=np.ones(values.shape[1]);records=[]
    for j in np.flatnonzero(continuous):
        known=values[fixed[:,j],j]
        scale=max(_median_nonnegative(np.abs(known)),SCALE_FLOOR)
        scales[j]=scale
        with np.errstate(over='ignore',invalid='ignore'):
            z=np.arcsinh(known/scale)
        unsafe=~np.isfinite(z)
        if unsafe.any():
            # Stable asinh asymptote only where the quotient overflows. Targets
            # themselves are not clipped or selected using held-out values.
            z[unsafe]=np.sign(known[unsafe])*(np.log(np.abs(known[unsafe]))-np.log(scale)+np.log(2.))
        if not np.isfinite(z).all():raise FloatingPointError('Nonfinite visible asinh coordinates')
        transformed[fixed[:,j],j]=z
        median=_median_finite(known)
        records.append({'column':int(j),'visible_targets':int(len(known)),'scale':scale,
            'training_min':float(known.min()) if len(known) else 0.,
            'training_max':float(known.max()) if len(known) else 0.,'training_median':median,
            'stable_forward_quotient_overflows':int(unsafe.sum())})
    if not np.isnan(transformed[~fixed]).all():raise AssertionError('Unknown asinh targets must remain absent')
    return transformed,scales,records


def _restore_asinh(latent,identity,values,fixed,continuous,scales,training_records):
    restored=np.array(identity,copy=True)
    totals={'inverse_argument_safety_clips':0,'nonfinite_inverse':0,
            'fallback_to_identity':0,'fallback_to_training_median':0}
    by_column={row['column']:row for row in training_records}
    for j in np.flatnonzero(continuous):
        free=~fixed[:,j]
        z=np.asarray(latent)[free,j]
        safety=np.abs(z)>INVERSE_FLOAT_SAFETY_LIMIT
        with np.errstate(over='ignore',invalid='ignore'):
            inverse=scales[j]*np.sinh(np.clip(z,-INVERSE_FLOAT_SAFETY_LIMIT,INVERSE_FLOAT_SAFETY_LIMIT))
        nonfinite=~np.isfinite(inverse)
        bad=safety|nonfinite
        row=by_column[int(j)]
        fallback=np.array(identity[free,j],copy=True)
        valid_identity=np.isfinite(fallback)
        # A fallback bound is learned from this column's fixed labels only.
        fallback[valid_identity]=np.clip(fallback[valid_identity],row['training_min'],row['training_max'])
        fallback[~valid_identity]=row['training_median']
        inverse[bad]=fallback[bad]
        restored[free,j]=inverse
        totals['inverse_argument_safety_clips']+=int(safety.sum())
        totals['nonfinite_inverse']+=int(nonfinite.sum())
        totals['fallback_to_identity']+=int((bad&valid_identity).sum())
        totals['fallback_to_training_median']+=int((bad&~valid_identity).sum())
    restored[fixed]=values[fixed]
    if not np.isfinite(restored).all():raise FloatingPointError('Nonfinite restored expert after visible-only fallbacks')
    return restored,totals


def _source_balanced_selector(values,fixed,features,continuous,original):
    """Fixed-mask pairwise rank screening with a frozen source-family budget."""
    from scipy.stats import rankdata
    coverage=fixed.mean(axis=0)
    sources=[name.split('::',1)[0] for name in features]
    visibility=float(tree_experts.frozen_config('extratrees')['predictor_min_visible_fraction'])
    selections={};logs=[]
    for j in np.flatnonzero(continuous):
        pool=[int(k) for k in np.flatnonzero(coverage>=visibility) if k!=j]
        candidates=[]
        for k in pool:
            pair=fixed[:,j]&fixed[:,k];n=int(pair.sum())
            if n<SOURCE_CORRELATION_MIN_OVERLAP:continue
            target=values[pair,j];predictor=values[pair,k]
            if target.min()==target.max() or predictor.min()==predictor.max():continue
            a=rankdata(target,method='average');b=rankdata(predictor,method='average')
            a-=a.mean();b-=b.mean()
            denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
            if not denominator>0:continue
            rho=float(np.clip((a@b)/denominator,-1.,1.))
            score=abs(rho)*n/(n+SOURCE_CORRELATION_PRIOR)
            candidates.append({'column':k,'score':score,'spearman_rho':rho,'pairwise_visible_rows':n})
        if not candidates:
            chosen=original(fixed,int(j),SOURCE_PREDICTOR_BUDGET)
            selections[int(j)]=np.array(chosen,dtype=int,copy=True)
            logs.append({'target_column':int(j),'fallback_to_original':True,
                         'reason':'no nonconstant pair with eight jointly visible rows',
                         'selected_columns':selections[int(j)].tolist()})
            continue
        candidates.sort(key=lambda row:(-row['score'],-coverage[row['column']],row['column']))
        by_column={row['column']:row for row in candidates}
        ordered=[row['column'] for row in candidates]
        ordered += sorted((k for k in pool if k not in by_column),key=lambda k:(-coverage[k],k))
        chosen=[];counts={}
        for k in ordered:
            family=sources[k]
            if counts.get(family,0)>=SOURCE_MAX_SIBLINGS:continue
            chosen.append(k);counts[family]=counts.get(family,0)+1
            if len(chosen)>=SOURCE_PREDICTOR_BUDGET:break
        selections[int(j)]=np.asarray(chosen,dtype=int)
        logs.append({'target_column':int(j),'fallback_to_original':False,
            'valid_pairwise_candidates':len(candidates),'selected_columns':chosen,
            'selected_source_counts':counts,'selected_predictors':[
                {'column':k,'source':sources[k],'coverage':float(coverage[k]),
                 'selection':'pairwise_rank' if k in by_column else 'coverage_fill',
                 **by_column.get(k,{})} for k in chosen]})

    def choose(mask,target,max_features):
        if not np.array_equal(mask,fixed):raise AssertionError('Source selector used outside its own fitted mask')
        if int(max_features)!=SOURCE_PREDICTOR_BUDGET:
            raise AssertionError('Frozen ET predictor budget changed')
        return selections[int(target)].copy() if int(target) in selections else original(mask,target,max_features)

    return choose,{'minimum_pairwise_overlap':SOURCE_CORRELATION_MIN_OVERLAP,
        'spearman_overlap_prior':SOURCE_CORRELATION_PRIOR,'maximum_encoded_siblings_per_source':SOURCE_MAX_SIBLINGS,
        'predictor_budget':SOURCE_PREDICTOR_BUDGET,'original_visibility_fraction':visibility,
        'rank_rule':'abs(Spearman)*n/(n+20), then coverage descending, then feature index ascending',
        'source_definition':"feature prefix before '::'",'responses_transformed':False,
        'label_scope':'jointly fixed target and predictor cells only','targets':logs}


def fit_bank(bundle,seed,projection=None,include=DEFAULT_INCLUDE):
    """Return raw/projected/uncertainty dictionaries plus auditable metadata.

    The caller supplies a training-only Bundle and, for external domains, the
    original native projection callback. All banks predict continuous targets;
    encoded/binary columns retain frozen grouped-median fills and are outside
    this bank's head-selection scope. Authoritative fold normalization and
    source-unit scoring are unchanged. No validation or fusion is done here.
    """
    if isinstance(include,str):raise ValueError('include must be a tuple/list of expert identifiers')
    requested=tuple(include)
    if not requested or len(set(requested))!=len(requested) or any(name not in DEFAULT_INCLUDE for name in requested):
        raise ValueError('Choose unique entries from '+str(DEFAULT_INCLUDE))
    if not isinstance(seed,(int,np.integer)) or isinstance(seed,bool) or seed<0:
        raise ValueError('seed must be a nonnegative integer')
    expected_path=(ROOT/'code/model_improvement_20261202/tree_experts.py').resolve()
    if Path(tree_experts.__file__).resolve()!=expected_path or _sha(expected_path)!=EXPECTED_TREE_SHA256:
        raise AssertionError('Frozen ExtraTrees implementation changed')
    values,fixed,context,features,continuous=_visible_input(bundle)
    initial=_input_signature(values,fixed,context);initial_sources=source_hashes()
    target_columns=np.flatnonzero(continuous).tolist()
    apply=projection or _CITY_PROJECTION
    raw={};uncertainty={};projected={};diagnostics={};expert_metadata={}
    with _FIT_LOCK,threadpool_limits(limits=1):
        identity=identity_unc=None
        if 'extratrees' in requested or 'extratrees_asinh' in requested:
            identity,identity_unc,identity_meta=tree_experts.predict_tree(
                SimpleNamespace(model_values=values,context=context),fixed,int(seed),mode='extratrees',
                target_columns=target_columns,cache_dir=None,use_cache=False)
            raw['extratrees']=identity;uncertainty['extratrees']=identity_unc
            expert_metadata['extratrees']=identity_meta
        if 'extratrees_asinh' in requested:
            transformed,scales,training_records=_asinh_view(values,fixed,continuous)
            latent,_,latent_meta=tree_experts.predict_tree(
                SimpleNamespace(model_values=transformed,context=context),fixed,int(seed),mode='extratrees',
                target_columns=target_columns,cache_dir=None,use_cache=False)
            restored,fallbacks=_restore_asinh(latent,identity,values,fixed,continuous,scales,training_records)
            with np.errstate(over='ignore',invalid='ignore'):
                proxy=identity_unc+.5*np.abs(restored-identity)
            invalid_proxy=~np.isfinite(proxy)
            proxy[invalid_proxy]=identity_unc[invalid_proxy]
            raw['extratrees_asinh']=restored;uncertainty['extratrees_asinh']=np.maximum(proxy,1e-4)
            expert_metadata['extratrees_asinh']={
                'tree_fit':latent_meta,'transform':'asinh(x / training_median_abs_scale)',
                'training_scale_floor':SCALE_FLOOR,'column_training_statistics':training_records,
                'transform_applied_to':'continuous predictor/response coordinates consistently; encoded columns unchanged',
                'inverse':'scale*sinh(latent), then restore exact known labels',
                'inverse_argument_float_safety_limit':INVERSE_FLOAT_SAFETY_LIMIT,
                'numerical_fallbacks':fallbacks,'nonfinite_proxy_fallbacks':int(invalid_proxy.sum()),
                'uncertainty':'original identity-tree uncalibrated proxy + 0.5*absolute bank disagreement'}
        if 'source_balanced_extratrees' in requested:
            original_selector=tree_experts._choose_predictors
            selector,selector_meta=_source_balanced_selector(values,fixed,features,continuous,original_selector)
            try:
                tree_experts._choose_predictors=selector
                balanced,balanced_unc,balanced_meta=tree_experts.predict_tree(
                    SimpleNamespace(model_values=values,context=context),fixed,int(seed),mode='extratrees',
                    target_columns=target_columns,cache_dir=None,use_cache=False)
            finally:
                tree_experts._choose_predictors=original_selector
            raw['source_balanced_extratrees']=balanced;uncertainty['source_balanced_extratrees']=balanced_unc
            expert_metadata['source_balanced_extratrees']={
                'tree_fit':balanced_meta,'source_balanced_selector':selector_meta,
                'persistent_cache_disabled_to_prevent_selector_hook_key_collision':True,
                'original_selector_restored':tree_experts._choose_predictors is original_selector}
        for name in requested:
            if not np.array_equal(raw[name][fixed],values[fixed]):raise AssertionError('Tree expert changed visible targets')
            result=apply(bundle,np.array(raw[name],copy=True))
            state,diag=result if isinstance(result,tuple) else (result,pd.DataFrame())
            state=np.asarray(state,float)
            if state.shape!=values.shape or not np.isfinite(state).all():raise ValueError('Native projection returned invalid coordinates')
            if not np.array_equal(state[fixed],values[fixed]):raise AssertionError('Native projection changed known labels')
            projected[name]=state;diagnostics[name]=diag.copy(deep=True)
    after_values,after_fixed,after_context,after_features,after_continuous=_visible_input(bundle)
    if (_input_signature(after_values,after_fixed,after_context)!=initial or features!=after_features
            or not np.array_equal(continuous,after_continuous) or source_hashes()!=initial_sources):
        raise AssertionError('Expert bank mutated its inputs or frozen source')
    try:callback_source=inspect.getsourcefile(apply)
    except TypeError:callback_source=None
    callback_path=Path(callback_source).resolve() if callback_source else None
    callback_hash=(_sha(callback_path) if callback_path and callback_path.is_file()
                   and callback_path.is_relative_to(ROOT) else None)
    metadata={'version':'round2-visible-extratrees-bank-v1','requested':list(requested),'seed':int(seed),
        'source_sha256':initial_sources,'visible_input_signature':initial,
        'fixed_mask_sha256':_array_sha(fixed),'continuous_target_columns':target_columns,
        'target_names':[features[j] for j in target_columns],'encoded_targets_fitted':False,
        'persistent_cache_enabled':False,'cpu_threads':1,'label_access':['data.model_values[fixed_mask]'],
        'static_access':['frozen feature roles','public context'],'outside_label_aliases_read':False,
        'identity_fitted_for_inverse_safety':'extratrees_asinh' in requested,
        'tree_predict_calls':int(identity is not None)+int('extratrees_asinh' in requested)+int('source_balanced_extratrees' in requested),
        'projection_callback':getattr(apply,'__module__',type(apply).__module__)+'.'+getattr(apply,'__qualname__',type(apply).__qualname__),
        'projection_callback_source_sha256':callback_hash,
        'coordinate_contract':'all returned predictions use authoritative outer Bundle normalized coordinates',
        'authoritative_units_or_metrics_changed':False,'final_native_projection_required_after_fusion':True,
        'uncertainty_calibrated':False,'experts':{name:expert_metadata[name] for name in requested}}
    return {'raw':{name:raw[name] for name in requested},'projected':projected,
            'uncertainty':{name:uncertainty[name] for name in requested},
            'diagnostics':diagnostics,'metadata':metadata}
