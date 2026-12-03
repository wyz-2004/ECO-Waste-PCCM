"""Visible-label binary logistic heads for retained one-hot source indicators.

Targets are frozen binary_features plus names containing '::'. Every sibling of the current source is
excluded from its predictors. Public supplied context is allowed; city/country
frames, raw tables, truth arrays and held-out-label aliases are never accessed.
This module does not fit at import, write caches, select heads or change metrics.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import warnings

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
for path in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps']:
    if str(path) not in sys.path:sys.path.insert(0,str(path))
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

PUBLIC_CONTEXT={'region_id','income_id','income_id_2022','year','sector_key','sector_group'}
MINIMUM_TARGETS=18
MINIMUM_PER_CLASS=2
MINIMUM_OVERLAP=8
OVERLAP_PRIOR=20.
VISIBILITY=.08
MAXIMUM_SIBLINGS=2
PREDICTOR_BUDGET=36
X_CLIP=8.
CONFIG={'C':.1,'solver':'liblinear','penalty':'l2','class_weight':None,'max_iter':200}


def _sha(array):
    array=np.ascontiguousarray(array)
    return hashlib.sha256(str(array.shape).encode()+array.dtype.str.encode()+array.tobytes()).hexdigest()


def _inputs(bundle):
    supplied=np.asarray(bundle.data.model_values,float);fixed=np.asarray(bundle.fixed_mask)
    if supplied.ndim!=2 or min(supplied.shape)<1 or fixed.dtype!=np.bool_ or fixed.shape!=supplied.shape:
        raise ValueError('Nonempty model values and same-shape Boolean fixed mask required')
    if not np.isfinite(supplied[fixed]).all() or not np.isnan(supplied[~fixed]).all():
        raise ValueError('Only fixed model values may be finite; every unknown model input must be NaN')
    features=list(bundle.data.features)
    if len(features)!=supplied.shape[1] or any(not isinstance(name,str) for name in features):
        raise ValueError('Frozen feature names differ from matrix width')
    binary=set(bundle.data.binary_features)
    if not binary<=set(features):raise ValueError('A frozen binary role names an absent feature')
    centre=np.asarray(bundle.data.feature_mean,float);scale=np.asarray(bundle.data.feature_scale,float)
    if centre.shape!=(len(features),) or scale.shape!=centre.shape or not np.isfinite(centre).all() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError('Positive finite authoritative affine scales and finite centres required')
    context=bundle.data.context
    if not isinstance(context,pd.DataFrame) or len(context)!=len(supplied) or context.columns.duplicated().any():
        raise ValueError('Public context must have one row per model row and unique columns')
    if not set(context.columns)<=PUBLIC_CONTEXT:
        raise ValueError('Unregistered context; no country/city or new metadata is allowed')
    if any(not pd.api.types.is_scalar(value) for value in context.to_numpy(object).ravel()):
        raise ValueError('Context may contain public scalars only')
    transforms=bundle.transforms
    if (not isinstance(transforms,pd.DataFrame)
            or not {'feature','percent_divisor','log1p'}<=set(transforms)
            or transforms.feature.tolist()!=features):
        raise ValueError('Authoritative public transform rows must match frozen features')
    units=transforms[['feature','percent_divisor','log1p']].copy(deep=True)
    targets=[j for j,name in enumerate(features) if '::' in name or name in binary]
    for j in targets:
        log=units.log1p.iloc[j];divisor=float(units.percent_divisor.iloc[j])
        if not isinstance(log,(bool,np.bool_)) or bool(log) or divisor!=1.:
            raise ValueError('Unsupported binary units for '+features[j]+': require affine log1p=False and percent_divisor=1')
    values=np.full(supplied.shape,np.nan);values[fixed]=supplied[fixed]
    return values,fixed.copy(),features,centre.copy(),scale.copy(),context.copy(deep=True),binary,units


def _signature(values,fixed,features,centre,scale,context,binary,units):
    digest=hashlib.sha256()
    for item in [fixed,np.where(fixed,values,0.),centre,scale]:digest.update(_sha(item).encode())
    digest.update(repr(features).encode());digest.update(context.to_json(orient='split',index=False).encode())
    digest.update(repr(sorted(binary)).encode());digest.update(units.to_json(orient='split',index=False).encode())
    return digest.hexdigest()


def _predictors(values,fixed,features,target):
    source=features[target].split('::',1)[0];sources=[name.split('::',1)[0] for name in features]
    coverage=fixed.mean(axis=0)
    pool=[int(k) for k in np.flatnonzero(coverage>=VISIBILITY) if sources[k]!=source]
    candidates=[]
    for k in pool:
        pair=fixed[:,target]&fixed[:,k];n=int(pair.sum())
        if n<MINIMUM_OVERLAP:continue
        y=values[pair,target];x=values[pair,k]
        if y.min()==y.max() or x.min()==x.max():continue
        a=rankdata(y,method='average');b=rankdata(x,method='average');a-=a.mean();b-=b.mean()
        denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
        if not denominator>0:continue
        rho=float(np.clip((a@b)/denominator,-1.,1.))
        candidates.append({'column':k,'score':abs(rho)*n/(n+OVERLAP_PRIOR),
                           'spearman_rho':rho,'pairwise_visible_rows':n})
    candidates.sort(key=lambda row:(-row['score'],-coverage[row['column']],row['column']))
    by_column={row['column']:row for row in candidates}
    ordered=[row['column'] for row in candidates]
    ordered+=sorted((k for k in pool if k not in by_column),key=lambda k:(-coverage[k],k))
    chosen=[];counts={}
    for k in ordered:
        if counts.get(sources[k],0)>=MAXIMUM_SIBLINGS:continue
        chosen.append(k);counts[sources[k]]=counts.get(sources[k],0)+1
        if len(chosen)>=PREDICTOR_BUDGET:break
    if any(sources[k]==source for k in chosen):raise AssertionError('Same-source target sibling in predictors')
    return chosen,{'excluded_source':source,'selected_columns':chosen,'selected_source_counts':counts,
        'valid_pairwise_candidates':len(candidates),'predictors':[
            {'column':k,'source':sources[k],'coverage':float(coverage[k]),
             'selection':'pairwise_rank' if k in by_column else 'coverage_fill',**by_column.get(k,{})}
            for k in chosen]}


def _design(values,fixed,columns,context,known_target):
    numeric=np.empty((len(values),len(columns)))
    missing=np.empty_like(numeric)
    for position,k in enumerate(columns):
        known=values[fixed[:,k],k]
        median=float(np.median(known)) if len(known) else 0.
        numeric[:,position]=np.clip(np.where(fixed[:,k],values[:,k],median),-X_CLIP,X_CLIP)
        missing[:,position]=(~fixed[:,k]).astype(float)
    public=context.astype('string').fillna('__MISSING__')
    train_context=pd.get_dummies(public.loc[known_target],dtype=float)
    all_context=pd.get_dummies(public,dtype=float).reindex(columns=train_context.columns,fill_value=0.)
    design=np.column_stack([numeric,missing,all_context.to_numpy(float)])
    intercept_sentinel=design.shape[1]==0
    if intercept_sentinel:design=np.zeros((len(values),1))
    if not np.isfinite(design).all():raise ValueError('Nonfinite classifier predictor matrix')
    return design,{'numeric_columns':columns,'missingness_columns':columns,
        'context_dummy_columns':list(train_context),'context_vocabulary_scope':'target-known rows only',
        'median_scope':'all currently fixed predictor cells; no unknown target label',
        'intercept_only_zero_feature':intercept_sentinel,'design_columns':design.shape[1]}


def fit_encoded(bundle,seed):
    """Return soft/hard raw states in the caller's affine normalized coordinates.

    Nonbinary free entries are neutral zero placeholders, not predictions from
    this binary head. All fixed entries are exact. The supervising operator
    applies this head only to retained indicators/static binary roles and
    its prospectively registered native/subsimplex correction after fusion.
    """
    if not isinstance(seed,(int,np.integer)) or isinstance(seed,bool) or not 0<=seed<2**32:
        raise ValueError('seed must be an unsigned-32-bit-compatible integer')
    values,fixed,features,centre,scale,context,binary,units=_inputs(bundle)
    signature=_signature(values,fixed,features,centre,scale,context,binary,units)
    soft=np.zeros_like(values);hard=np.zeros_like(values);uncertainty=np.zeros_like(values)
    targets=[j for j,name in enumerate(features) if '::' in name or name in binary];logs=[]
    with threadpool_limits(limits=1):
        for j in targets:
            known=fixed[:,j];physical=values[known,j]*scale[j]+centre[j]
            rounded=np.rint(physical)
            if not np.isfinite(physical).all() or not np.all(np.abs(physical-rounded)<=1e-8) or not np.isin(rounded,[0.,1.]).all():
                raise ValueError('Binary fixed labels must decode affinely to original 0/1 for '+features[j])
            labels=rounded.astype(int);n=len(labels)
            counts=np.bincount(labels,minlength=2)
            prior=float(labels.mean()) if n else 0.
            record={'column':j,'feature':features[j],'source':features[j].split('::',1)[0],
                'visible_targets':n,'class_counts':counts.tolist(),'empirical_mean':prior}
            if n<MINIMUM_TARGETS or min(counts)<MINIMUM_PER_CLASS:
                probability=np.full(len(values),prior)
                record|={'fitted':False,'fallback':'training_empirical_mean',
                    'reason':'fewer than 18 targets or fewer than two observations of either class'}
            else:
                columns,screening=_predictors(values,fixed,features,j)
                design,design_meta=_design(values,fixed,columns,context,known)
                model=LogisticRegression(**CONFIG,random_state=int(seed))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always');model.fit(design[known],labels)
                probability=model.predict_proba(design)[:,int(np.flatnonzero(model.classes_==1)[0])]
                if not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):
                    raise FloatingPointError('Invalid logistic probabilities')
                record|={'fitted':True,'screening':screening,'design':design_meta,
                    'iterations':model.n_iter_.tolist(),'warnings':[str(item.message) for item in caught]}
            soft[:,j]=(probability-centre[j])/scale[j]
            hard[:,j]=((probability>=.5).astype(float)-centre[j])/scale[j]
            uncertainty[:,j]=np.sqrt(probability*(1.-probability))/scale[j]+1e-4
            logs.append(record)
    soft[fixed]=values[fixed];hard[fixed]=values[fixed];uncertainty[fixed]=0.
    if not np.isfinite(soft).all() or not np.isfinite(hard).all() or not np.isfinite(uncertainty).all():
        raise FloatingPointError('Nonfinite encoded predictions in authoritative coordinates')
    if _signature(*_inputs(bundle))!=signature:raise AssertionError('Encoded classifier mutated its input')
    metadata={'version':'round2-source-isolated-logistic-v1','seed':int(seed),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions':{'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__},
        'visible_input_signature':signature,'fixed_mask_sha256':_sha(fixed),'target_columns':targets,
        'config':CONFIG.copy(),'minimum_visible_targets':MINIMUM_TARGETS,'minimum_per_class':MINIMUM_PER_CLASS,
        'predictor_rules':{'minimum_overlap':MINIMUM_OVERLAP,'overlap_prior':OVERLAP_PRIOR,
            'visibility':VISIBILITY,'max_siblings_per_source':MAXIMUM_SIBLINGS,'budget':PREDICTOR_BUDGET,
            'same_source_predictors':'all excluded','X_only_clip':[-X_CLIP,X_CLIP]},
        'hard_threshold':.5,'continuous_free_policy':'neutral zero; supervising operator must not use as continuous head',
        'target_roles':'frozen binary_features union retained :: indicators; no value-range-based role discovery',
        'standalone_binary_targets':[features[j] for j in targets if '::' not in features[j]],
        'binary_units_contract':'all targets verified percent_divisor=1 and log1p=False; unsupported units fail explicitly',
        'source_sum_to_one_enforced':False,'source_is_exhaustive_assumed':False,
        'final_native_correction_required':True,'fixed_uncertainty':0.,
        'uncertainty':'sqrt(p*(1-p))/authoritative_scale + 1e-4; fixed zero; uncalibrated proxy',
        'uncertainty_calibrated':False,'label_access':['data.model_values[fixed_mask]'],
        'static_access':['feature names and binary roles','authoritative affine normalization and unit flags','registered public context'],
        'outside_truth_or_raw_aliases_read':False,'cpu_threads':1,'targets':logs}
    return {'raw':{'soft':soft,'hard':hard},
            'uncertainty':{'soft':uncertainty.copy(),'hard':uncertainty.copy()},'metadata':metadata}
