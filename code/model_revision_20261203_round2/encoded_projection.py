"""Fixed-observation sub-simplex projection for retained categorical indicators.

The immutable encoder creates I(source==retained_label), so a retained vector
may sum to zero (Other), and never needs to sum to one. This is a projection in
the authoritative normalized Euclidean metric. MAE improvement is not claimed.
"""
from __future__ import annotations
import numpy as np

VERSION='retained-category-subsimplex-v1'
TOL=1e-10

def project_vector(values,scales,capacity):
    """min sum((p-values)/scales)^2; 0<=p<=1, sum(p)<=capacity.

    Use the original unbounded values in the multiplier equation, not an
    independently clipped vector. Monotone bisection solves the KKT equation.
    """
    z=np.asarray(values,float);s=np.asarray(scales,float)
    if z.ndim!=1 or s.shape!=z.shape or not np.isfinite(z).all() or not np.isfinite(s).all() or np.any(s<=0):
        raise ValueError('Finite vector and positive finite normalization scales required')
    if not np.isfinite(capacity) or capacity<0:raise ValueError('Invalid residual capacity')
    if not len(z):return z.copy()
    if capacity==0:return np.zeros_like(z)
    bounded=np.clip(z,0.,1.)
    if bounded.sum()<=capacity:return bounded
    # Dividing weights by their maximum changes only the multiplier, not the
    # solution, and avoids large reciprocals for small normalization scales.
    squared=s*s
    if not np.isfinite(squared).all() or np.any(squared==0):raise ValueError('Unsafe squared scale')
    ratio=squared/squared.min()
    if not np.isfinite(ratio).all():raise ValueError('Unsafe scale ratio')
    low=0.;high=float(max(np.max(z/ratio),0.))
    for _ in range(90):
        mid=(low+high)/2
        value=np.clip(z-mid*ratio,0.,1.)
        if value.sum()>capacity:low=mid
        else:high=mid
    out=np.clip(z-high*ratio,0.,1.)
    if out.sum()>capacity+TOL:raise AssertionError('Categorical capacity not satisfied')
    return out

def groups(bundle):
    result={}
    for j,name in enumerate(bundle.data.features):
        if '::' in name:result.setdefault(name.split('::',1)[0],[]).append(j)
    return result

def project(bundle,raw):
    """Return a raw normalized state and structural diagnostics.

    Only encoded coordinates are changed. The caller must apply the same
    native continuous accounting projection before export. Invalid fixed
    records/units are flagged and never repaired using hidden target values.
    """
    raw=np.asarray(raw,float)
    if raw.shape!=bundle.fixed_mask.shape or not np.isfinite(raw).all():raise ValueError('Invalid prediction state')
    out=raw.copy();logs=[]
    for source,columns in groups(bundle).items():
        features=[bundle.data.features[j] for j in columns]
        transforms=bundle.transforms.iloc[columns]
        valid=(all(f in bundle.data.binary_features and f in bundle.data.percent_features for f in features)
               and not transforms.log1p.to_numpy(bool).any()
               and np.array_equal(transforms.percent_divisor.to_numpy(float),np.ones(len(columns))))
        if not valid:
            logs.append({'source':source,'status':'skipped_invalid_encoding_or_units','rows_changed':0})
            continue
        centre=np.asarray(bundle.data.feature_mean)[columns]
        scales=np.asarray(bundle.data.feature_scale)[columns]
        physical=raw[:,columns]*scales[None,:]+centre[None,:]
        fixed=bundle.fixed_mask[:,columns]
        known=bundle.original_values[:,columns]
        changed=0;infeasible=0;max_excess=0.
        for row in range(len(raw)):
            keep=fixed[row];free=~keep
            visible=known[row,keep]
            if (not np.isfinite(visible).all() or not np.isin(visible,[0.,1.]).all()
                or visible.sum()>1.):
                infeasible+=1;continue
            if not free.any():continue
            residual=1.-float(visible.sum())
            projected=project_vector(physical[row,free],scales[free],residual)
            indices=np.asarray(columns)[free]
            normalized=(projected-centre[free])/scales[free]
            changed+=int(not np.array_equal(out[row,indices],normalized))
            out[row,indices]=normalized
            max_excess=max(max_excess,float(max(projected.sum()-residual,0.)))
        logs.append({'source':source,'status':'pass' if not infeasible else 'review_fixed_records',
                     'rows_changed':changed,'infeasible_fixed_rows':infeasible,
                     'columns':len(columns),'max_capacity_excess':max_excess})
    # Preserve every original fixed normalized value byte-for-byte; neither
    # this projection nor a source-unit round trip may alter an observation.
    encoded=np.array(['::' in f for f in bundle.data.features],bool)
    fixed_encoded=bundle.fixed_mask&encoded[None,:]
    out[fixed_encoded]=bundle.data.model_values[fixed_encoded]
    if not np.array_equal(out[:,~encoded],raw[:,~encoded]):
        raise AssertionError('Categorical projection changed continuous/standalone binary columns')
    return out,{'version':VERSION,'families':logs,
                'sum_equals_one_enforced':False,'fixed_values_repaired':False,
                'metric':'normalized Euclidean; physical inverse-variance weights',
                'guarantee_scope':'Squared distance of a complete free vector to any feasible encoded truth; no MAE or scored-subset guarantee'}
