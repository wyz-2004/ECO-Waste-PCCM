"""One fixed Consensus operator for the unified experiment suite.

The original L2 and shallow-tree sources are read-only. Domain callbacks change
the supplied schema/projection, not the two experts or their fixed fusion rule.
All temporary hooks are process-local and restored even on failure.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
for p in [ROOT/'code',ROOT/'code/supplemental_20261030',HERE]:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import common
import models
from ablation_controls import controls,assert_log_intervention,VARIANT_DEFINITIONS

VERSION='Ours-L2-Consensus'
CONFIG={
    'version':VERSION,'display_name':'Ours','weights':[.5,.5],
    'l2_core':'frozen supplemental_20261030/models.py Ours-L2',
    'tree_core':'frozen custom MissForest, two sweeps and five shallow bootstrap trees',
    'operator_order':'individual physical projection, normalized continuous average, final physical projection',
    'encoded_policy':'unchanged L2 raw prediction and uncertainty',
    'uncertainty':'0.5*L2_unc + 0.5*MF_unc + 0.5*absolute projected disagreement; uncalibrated',
    'tuning':'no tuning of the final Consensus weights or operator using test outcomes',
    'domain_policy':'identical expert algorithms and fusion; frozen domain schema, fit-only transforms and domain constraints',
    'variants':VARIANT_DEFINITIONS,
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def source_hashes():
    paths=[Path(__file__),HERE/'ablation_controls.py']
    paths += [ROOT/'code/supplemental_20261030'/p for p in ['common.py','models.py','fields.py']]
    paths += [ROOT/'code'/p for p in ['ecowaste_core.py','run_experiment.py','run_topvenue_method_comparison.py']]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def bounds_only(bundle,raw):
    """City/Defra independent bounds with exact visible observations, no closure."""
    fixed=bundle.fixed_mask
    physical=common.to_physical(bundle,raw)
    fallback=common.to_physical(bundle,np.zeros_like(raw))
    physical=np.where(np.isfinite(physical),physical,fallback)
    for j,f in enumerate(bundle.data.features):
        if f in bundle.data.percent_features:
            physical[~fixed[:,j],j]=np.clip(physical[~fixed[:,j],j],0,1)
    for j in np.flatnonzero(bundle.transforms.log1p.to_numpy(bool)):
        physical[~fixed[:,j],j]=np.maximum(physical[~fixed[:,j],j],0.)
    physical[fixed]=bundle.physical[fixed]
    normalized=common.to_normalized(bundle,physical)
    normalized[fixed]=bundle.truth_norm[fixed]
    return normalized,common.audit_physical(bundle,physical)


@contextmanager
def projection_context(variant,projection=None,bounds_projection=None):
    original_projection=common.fixed_projection
    original_simplex=common.bounded_weighted_simplex
    chosen=projection or original_projection
    if variant=='no_joint_projection':chosen=bounds_projection or bounds_only
    if variant=='equal_scales':
        if projection is not None:
            raise ValueError('Equal-scale custom-domain projection must be explicitly implemented by that domain adapter')
        def equal(z,scales,total,*args,**kwargs):
            return original_simplex(z,np.ones_like(scales),total,*args,**kwargs)
        common.bounded_weighted_simplex=equal
    common.fixed_projection=chosen
    try:yield chosen
    finally:
        common.fixed_projection=original_projection
        common.bounded_weighted_simplex=original_simplex


def project(bundle,raw,variant='full',projection=None,bounds_projection=None):
    if variant not in VARIANT_DEFINITIONS:raise ValueError(variant)
    with projection_context(variant,projection,bounds_projection) as apply:
        return apply(bundle,raw)


def predict(bundle,seed,variant='full',projection=None,fold_factory=None,bounds_projection=None):
    """Return raw-before-final-projection, heuristic uncertainty, logs, trace.

    `projection(bundle, raw) -> normalized, diagnostics` is a physical-domain
    projection. `fold_factory(schema, test_mask, fit_mask=mask) -> Bundle` must
    fit transformations only to mask. It is used by every nested L2 fold.
    Save the trace with save_trace(), which separates arrays into a lossless NPZ.
    """
    if variant not in VARIANT_DEFINITIONS:raise ValueError(variant)
    events=[]
    original_fold=models.fold_bundle
    if fold_factory is not None:
        models.fold_bundle=lambda b,m:fold_factory(b.schema,b.test_mask,fit_mask=m)
    try:
        with projection_context(variant,projection,bounds_projection) as apply:
            with controls(variant,events):
                l2,u2,l2_logs=models.predict(bundle,'Ours-L2',int(seed))
            assert_log_intervention(variant,l2_logs)
            if variant=='without_mf':
                mf=umf=None
                mf_logs=[]
            else:
                mf,umf,mf_logs=models.predict(bundle,'MissForest',int(seed))
            continuous=np.array(['::' not in f and f not in bundle.data.binary_features
                                 for f in bundle.data.features],bool)
            projected_l2,diag_l2=apply(bundle,l2)
            projected_mf=diag_mf=None
            if mf is not None:projected_mf,diag_mf=apply(bundle,mf)
            raw=l2.copy();unc=u2.copy()
            if variant=='without_l2':
                raw[:,continuous]=projected_mf[:,continuous]
                unc[:,continuous]=umf[:,continuous]
            elif variant=='without_mf':
                # Return the original raw L2 to reproduce its final export exactly.
                pass
            else:
                first,second=(l2,mf) if variant=='mix_then_project' else (projected_l2,projected_mf)
                raw[:,continuous]=.5*first[:,continuous]+.5*second[:,continuous]
                unc[:,continuous]=(.5*u2+.5*umf+.5*np.abs(first-second))[:,continuous]
            unc=np.maximum(unc,1e-4)
            if not np.isfinite(raw).all() or not np.isfinite(unc).all():
                raise AssertionError('Nonfinite unified Consensus output')
    finally:
        models.fold_bundle=original_fold
    arrays={'raw_l2':l2,'uncertainty_l2':u2,'projected_l2':projected_l2}
    if mf is not None:
        arrays.update(raw_mf=mf,uncertainty_mf=umf,projected_mf=projected_mf)
    trace={
        'model':VERSION,'display_name':'Ours','variant':variant,
        'definition':VARIANT_DEFINITIONS[variant],'seed':int(seed),'config':CONFIG,
        'fixed_mask_sha256':array_sha(bundle.fixed_mask),'test_mask_sha256':array_sha(bundle.test_mask),
        'continuous_columns':continuous.tolist(),'validation_events':events,
        'fold_factory':None if fold_factory is None else fold_factory.__module__+'.'+fold_factory.__name__,
        'projection':None if projection is None else projection.__module__+'.'+projection.__name__,
        'bounds_projection':None if bounds_projection is None else bounds_projection.__module__+'.'+bounds_projection.__name__,
        'source_hashes':source_hashes(),'l2_selection':l2_logs,'mf_selection':mf_logs,
        'components':arrays,'output_raw_sha256':array_sha(raw),'output_uncertainty_sha256':array_sha(unc),
        'final_projection_required':True,
    }
    logs=list(l2_logs)+[{'stage':'unified_consensus','variant':variant,'weights':[.5,.5],
                         'continuous_cells':int(continuous.sum()),'encoded_policy':CONFIG['encoded_policy']}]
    return raw,unc,logs,trace


def save_trace(directory,trace):
    directory=Path(directory).resolve()
    if not directory.is_relative_to(ROOT):raise ValueError('Trace outside workspace')
    directory.mkdir(parents=True,exist_ok=True)
    arrays={}
    def convert(value,key):
        if isinstance(value,np.ndarray):
            arrays[key]=value
            return {'npz':key,'shape':list(value.shape),'dtype':str(value.dtype),'sha256':array_sha(value)}
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,dict):return {str(k):convert(v,key+'.'+str(k)) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [convert(v,key+'.'+str(i)) for i,v in enumerate(value)]
        if isinstance(value,Path):return str(value)
        return value
    metadata=convert(trace,'trace')
    payload=directory/'arrays.npz'
    with payload.open('wb') as handle:np.savez_compressed(handle,**arrays)
    metadata['array_payload_sha256']=sha(payload)
    metadata_path=directory/'trace.json'
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    return {'trace':{'path':str(metadata_path.relative_to(ROOT)),'sha256':sha(metadata_path)},
            'arrays':{'path':str(payload.relative_to(ROOT)),'sha256':sha(payload)}}
