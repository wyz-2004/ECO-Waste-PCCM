"""Observed-overlap neighbours; no target values outside fixed_mask are read."""
from __future__ import annotations
import numpy as np

def predict(bundle, k=10):
    x=np.asarray(bundle.data.model_values,float)
    mask=np.asarray(bundle.fixed_mask,bool)
    assert np.isfinite(x[mask]).all() and np.isnan(x[~mask]).all()
    names=bundle.data.features
    sources=[name.split('::',1)[0] for name in names]
    count={name:sources.count(name) for name in set(sources)}
    feature_weight=np.array([1/count[name] for name in sources])
    # Clipping is only for neighbour distance, never for the response targets.
    v=np.where(mask,np.clip(x,-8,8),0.)
    m=mask.astype(float)
    overlap=(m*feature_weight)@m.T
    squares=v*v*feature_weight
    distance=(squares@m.T)+(m@squares.T)-2*(v*feature_weight)@v.T
    distance=np.maximum(distance,0)/np.maximum(overlap,1e-12)
    context=bundle.data.context
    if len(context.columns):
        mismatch=np.zeros_like(distance)
        for column in context:
            label=context[column].fillna('').astype(str).to_numpy()
            mismatch+=(label[:,None]!=label[None,:])
        distance+=.15*mismatch/len(context.columns)
    distance[overlap<3.]=np.inf
    np.fill_diagonal(distance,np.inf)
    mean=np.zeros_like(x);median=np.zeros_like(x);unc=np.zeros_like(x)
    for j in range(x.shape[1]):
        known=np.flatnonzero(mask[:,j])
        values=x[known,j]
        fallback=float(np.median(values)) if len(values) else 0.
        scale=float(np.median(np.abs(values-fallback))) if len(values) else 1.
        mean[:,j]=median[:,j]=fallback
        unc[:,j]=max(scale,.05)
        if len(known):
            for i in np.flatnonzero(~mask[:,j]):
                order=np.argsort(distance[i,known],kind='stable')[:min(k,len(known))]
                nearest=known[order]
                finite=np.isfinite(distance[i,nearest])
                nearest=nearest[finite]
                if not len(nearest):continue
                weight=1/np.sqrt(distance[i,nearest]+1e-3)
                weight/=weight.sum()
                y=x[nearest,j]
                mu=float(weight@y)
                by_value=np.argsort(y,kind='stable')
                med=float(y[by_value[min(np.searchsorted(np.cumsum(weight[by_value]),.5),len(y)-1)]])
                mean[i,j]=mu;median[i,j]=med
                unc[i,j]=max(float(weight@np.abs(y-mu)),.01)
        mean[mask[:,j],j]=x[mask[:,j],j]
        median[mask[:,j],j]=x[mask[:,j],j]
    assert np.isfinite(mean).all() and np.isfinite(median).all()
    return {'mean':mean,'median':median,'uncertainty':unc,
            'configuration':{'k':k,'distance_clip':8,'minimum_overlap_weight':3,
                             'context_penalty':.15,'feature_weight':'inverse retained source-family size',
                             'response_clipping':False}}
