"""Canonical-fraction schema/factory and evaluator-only source-unit delivery.

No real source/map is loaded and no study is run on import. This new factory
never guesses units. The immutable strict guard/native projector are retained.
"""
from __future__ import annotations
from pathlib import Path
import copy,hashlib,importlib.util,json,sys,threading,weakref
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('_canonical_source_codec',HERE/'codec.py');codec=importlib.util.module_from_spec(spec);sys.modules[spec.name]=codec;spec.loader.exec_module(codec)
np,pd=codec.np,codec.pd
import common
GUARD_SOURCE=ROOT/'code/model_revision_20261203/protocol_guard.py';GUARD_SHA='7f85abaaa4399716276eb1507e5a4da4145f10973fc24ba888e8db6f30a2cfc4'
COMMON_SOURCE=ROOT/'code/supplemental_20261030/common.py';COMMON_SHA='46f30a9db999ef281ed6e7d63a811d8cbd2a6dadde4b3447a815bf093ec06466'
if hashlib.sha256(GUARD_SOURCE.read_bytes()).hexdigest()!=GUARD_SHA or hashlib.sha256(COMMON_SOURCE.read_bytes()).hexdigest()!=COMMON_SHA:raise RuntimeError('Frozen guard/native/normalization dependency changed')
spec=importlib.util.spec_from_file_location('_canonical_frozen_guard',GUARD_SOURCE);guard=importlib.util.module_from_spec(spec);sys.modules[spec.name]=guard;spec.loader.exec_module(guard)
_SCHEMAS={};_LOCK=threading.RLock()

def _register(schema,identity):
    """Runtime-only canonical provenance, with no extra PreparedData fields."""
    key=id(schema)
    def remove(ref):
        with _LOCK:
            old=_SCHEMAS.get(key)
            if old is not None and old[0] is ref:_SCHEMAS.pop(key,None)
    with _LOCK:_SCHEMAS[key]=(weakref.ref(schema,remove),identity)
    return schema

def _identity(schema):
    with _LOCK:item=_SCHEMAS.get(id(schema))
    if item is None or item[0]() is not schema:raise ValueError('Unregistered source/legacy schema cannot enter a canonical fold; no numeric unit guessing')
    return item[1]

def percentage_columns(schema):return np.array([f in schema.percent_features and f not in schema.binary_features and '::' not in f for f in schema.features],bool)

def canonicalize_schema(source_schema,metadata_map,*,workbook_sha256,row_ids):
    """One explicit source->canonical step; do not pass result into it again."""
    guard._expect_fields(source_schema,guard.DATA_FIELDS,'Source schema')
    canonical,source=codec.build_view(source_schema.raw_values.to_numpy(float),source_schema.features,row_ids,percentage_columns(source_schema),metadata_map,workbook_sha256=workbook_sha256)
    n,p=canonical.shape;features=list(source_schema.features);names=list(common.base.EVIDENCE_FEATURE_NAMES)
    # Neutral arrays prevent source-coordinate global statistics/reliability
    # from becoming an alternative path to labels or old numerical units.
    result=common.base.PreparedData(city=guard._public_city(source_schema.city,n),codebook=pd.DataFrame({'feature':features}),features=features,
        percent_features=set(source_schema.percent_features),binary_features=set(source_schema.binary_features),raw_values=pd.DataFrame(canonical,columns=features),
        model_values=canonical.copy(),observed_mask=np.isfinite(canonical),feature_mean=np.zeros(p),feature_scale=np.ones(p),
        static_reliability=np.full((n,p),.55),reliability=np.full((n,p),.55),evidence_features=np.zeros((n,p,len(names))),evidence_feature_names=names,
        evidence_calibration_weights=pd.DataFrame(),evidence_calibration_diagnostics=pd.DataFrame(),context=guard._public_context(source_schema.context,n))
    # Context is immutable released metadata. No source unit cells/flags enter it.
    result.context=guard._public_context(source_schema.context,n)
    if not np.array_equal(result.observed_mask,source.observed_mask):raise AssertionError('Unit conversion changed observation inventory')
    _register(result,source.codec_signature)
    return result,source

def canonical_split(schema,test_mask,fit_mask=None):
    """Old fit-only transform algebra with metadata units explicitly fixed to1.

    All callers, including nested expert folds, must start from canonical raw
    schema values. No source unit map/view/raw-factor alias is accepted here.
    """
    guard._expect_fields(schema,guard.DATA_FIELDS,'Canonical schema');identity=_identity(schema)
    original=schema.raw_values.to_numpy(float).copy();observed=np.isfinite(original);test=np.asarray(test_mask)
    if test.dtype!=bool or test.shape!=original.shape or (test&~observed).any():raise ValueError('Boolean canonical observed targets required')
    fixed=observed&~test if fit_mask is None else np.asarray(fit_mask)
    if fixed.dtype!=bool or fixed.shape!=original.shape or (fixed&~observed).any() or (fixed&test).any():raise ValueError('Boolean canonical fit mask must exclude targets')
    test=test.copy();fixed=fixed.copy();transformed=original.copy();records=[]
    for j,feature in enumerate(schema.features):
        fit=original[fixed[:,j],j];is_fraction=feature in schema.percent_features
        use_log=bool(not is_fraction and fit.size and fit.min()>=0 and np.quantile(fit,.95)>1000)
        if use_log:
            with np.errstate(divide='ignore',invalid='ignore'):transformed[:,j]=np.log1p(original[:,j])
        visible=transformed[fixed[:,j],j];visible=visible[np.isfinite(visible)]
        centre=float(np.median(visible)) if visible.size else 0.;scale=float(np.quantile(visible,.75)-np.quantile(visible,.25)) if visible.size else 1.
        if not np.isfinite(scale) or scale<=1e-9:scale=float(np.std(visible)) if visible.size else 1.
        if not np.isfinite(scale) or scale<=1e-9:scale=1.
        records.append({'feature':feature,'fit_cells':int(fit.size),'percent_divisor':1.,'log1p':use_log,'centre':centre,'scale':scale,'unit_decision':'preauthorized_canonical_units_no_reparse'})
    transforms=pd.DataFrame(records);centre=transforms.centre.to_numpy();scale=transforms.scale.to_numpy();truth=(transformed-centre)/scale
    data=copy.copy(schema);data.model_values=np.where(fixed,truth,np.nan);data.observed_mask=fixed.copy();data.feature_mean=centre.copy();data.feature_scale=scale.copy()
    data.raw_values=pd.DataFrame(np.where(fixed,original,np.nan),columns=schema.features);data.city=guard._public_city(schema.city,len(original));data.reliability=np.full_like(truth,.55);data.static_reliability=schema.static_reliability.copy()
    _register(data,identity)
    return common.Bundle(data,truth,original.copy(),transforms,fixed,observed,test,original,schema)

def canonical_sanitize(evaluation):
    """Frozen strict sanitizer plus runtime provenance for derived meta schemas."""
    identity=_identity(evaluation.schema);safe=guard.sanitize_bundle(evaluation)
    _register(safe.schema,identity);_register(safe.data,identity)
    return safe

def canonical_normalize(values,transforms):
    a=np.asarray(values,float);logs=transforms.log1p.to_numpy(bool)
    if a.ndim!=2 or a.shape[1]!=len(transforms) or not np.array_equal(transforms.percent_divisor.to_numpy(float),np.ones(len(transforms))):raise ValueError('Canonical fit coordinates require divisor1')
    a=a.copy()
    with np.errstate(divide='ignore',invalid='ignore'):a[:,logs]=np.log1p(a[:,logs])
    return (a-transforms.centre.to_numpy()[None,:])/transforms.scale.to_numpy()[None,:]

def source_delivery(evaluation,view,pred_norm,path):
    """Final native->canonical->source CSV->canonical readback; evaluator only."""
    if tuple(evaluation.data.features)!=view.features or codec.array_sha(evaluation.original_values)!=view.canonical_values_sha256:raise ValueError('Evaluation/source view canonical identity differs')
    final,diagnostic=common.fixed_projection(evaluation,pred_norm);physical=common.to_physical(evaluation,final)
    physical[evaluation.fixed_mask]=evaluation.original_values[evaluation.fixed_mask]
    receipt=codec.write_source_csv(path,physical,view,evaluation.fixed_mask);delivered=codec.read_source_csv(path,view,evaluation.fixed_mask)
    truth=canonical_normalize(evaluation.original_values,evaluation.transforms);prediction=canonical_normalize(delivered,evaluation.transforms)
    continuous=np.array(['::' not in f and f not in evaluation.data.binary_features for f in evaluation.data.features],bool);metrics={}
    for name,mask in [('all',evaluation.test_mask),('continuous',evaluation.test_mask&continuous[None,:])]:
        e=(prediction-truth)[mask]
        if not len(e) or not np.isfinite(e).all():raise ValueError('Nonfinite/empty canonical delivered target error')
        metrics[name+'_nmae']=float(np.mean(np.abs(e)));metrics[name+'_nrmse']=float(np.sqrt(np.mean(e**2)));metrics[name+'_cells']=int(len(e))
    reread_accounting=common.audit_physical(evaluation,delivered)
    return {'source_csv':receipt,'canonical_metrics':metrics,'all_fixed_source_values_byte_exact':True,
        'codec_signature':view.codec_signature,'native_accounting':reread_accounting,'canonical_delivered':delivered,
        'free_roundtrip_max_abs_difference':float(np.max(np.abs(delivered[~evaluation.fixed_mask]-physical[~evaluation.fixed_mask]))) if (~evaluation.fixed_mask).any() else 0.}
