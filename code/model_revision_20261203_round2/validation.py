"""Boolean-only matched meta-validation masks and directional row support.

The mask builders read only the current fixed mask and static feature names.
They never read values, original observed inventories, test masks or files.
Each row/source selection hides only currently visible siblings. Complete
categorical vectors are not required and unknown siblings are never filled.
"""
from __future__ import annotations
import numpy as np

RATE=.16
FALLBACK_RATE=.22
FALLBACK_MINIMUM_CELLS=300
MIN_REMAIN=18
SEED_OFFSETS={'pattern_matched':72401,'source_family':72419}

def _inputs(safe):
    fixed=np.asarray(safe.fixed_mask)
    features=list(safe.data.features)
    if fixed.dtype!=bool or fixed.ndim!=2 or fixed.shape[1]!=len(features):
        raise ValueError('Expected a Boolean current fixed mask matching static feature names')
    if any(not isinstance(name,str) for name in features) or len(set(features))!=len(features):
        raise ValueError('Feature names must be unique strings')
    groups={}
    for column,name in enumerate(features):groups.setdefault(name.split('::',1)[0],[]).append(column)
    return fixed,features,[(name,np.asarray(columns,int)) for name,columns in groups.items()]

def _draw(fixed,groups,seed,rate,matched):
    rng=np.random.default_rng(int(seed))
    remaining=np.maximum(fixed.sum(axis=0)-MIN_REMAIN,0).astype(int)
    result=np.zeros_like(fixed)
    for _,columns in groups:
        visible_count=fixed[:,columns].sum(axis=1)
        rows=np.flatnonzero(visible_count>0)
        if not len(rows):continue
        partial_fraction=float(np.mean(visible_count[rows]<len(columns)))
        for row in rng.permutation(rows):
            visible=columns[fixed[row,columns]]
            cellwise=matched and rng.random()<partial_fraction
            if cellwise:
                proposed=visible[rng.random(len(visible))<rate]
                proposed=proposed[remaining[proposed]>0]
                result[row,proposed]=True
                remaining[proposed]-=1
            elif rng.random()<rate:
                # Do not partially clip a source-row action at an exhausted cap.
                if np.all(remaining[visible]>0):
                    result[row,visible]=True
                    remaining[visible]-=1
    if (result&~fixed).any():raise AssertionError('Meta-validation introduced a hidden cell')
    expected=np.minimum(fixed.sum(axis=0),MIN_REMAIN)
    if ((fixed&~result).sum(axis=0)<expected).any():raise AssertionError('Meta-validation exceeded a per-column cap')
    return result

def validation_masks(safe,seed):
    """Return independently seeded `(name, Boolean mask)` meta folds.

    The matched fold's cellwise probability is the proportion of partially
    visible rows among the source family's any-visible rows. The second fold
    always hides a selected row's currently visible source siblings together.
    Both use rate.16, fallback.22 when the initial total is below300, and leave
    at least18 fitting labels per column whenever that support existed.
    """
    fixed,_,groups=_inputs(safe)
    output=[]
    for name,offset in SEED_OFFSETS.items():
        matched=name=='pattern_matched'
        mask=_draw(fixed,groups,int(seed)+offset,RATE,matched)
        if int(mask.sum())<FALLBACK_MINIMUM_CELLS:
            mask=_draw(fixed,groups,int(seed)+offset,FALLBACK_RATE,matched)
        output.append((name,mask))
    return output

def validation_diagnostics(safe,folds):
    """Describe support using only masks and names; a zero OOF is explicit."""
    fixed,features,groups=_inputs(safe)
    binary=set(getattr(safe.data,'binary_features',set()))
    encoded=np.array(['::' in name or name in binary for name in features],bool)
    onehot=np.array(['::' in name for name in features],bool)
    family=[]
    for source,columns in groups:
        count=fixed[:,columns].sum(axis=1);visible=count>0
        family.append({'source':source,'columns':len(columns),'any_visible_rows':int(visible.sum()),
            'partially_visible_rows':int(((count>0)&(count<len(columns))).sum()),
            'partial_fraction_among_visible':float(np.mean(count[visible]<len(columns))) if visible.any() else 0.})
    rows=[]
    for name,mask in folds:
        mask=np.asarray(mask)
        if mask.dtype!=bool or mask.shape!=fixed.shape or (mask&~fixed).any():raise ValueError('Invalid returned validation mask')
        remainder=(fixed&~mask).sum(axis=0)
        cap_ok=bool((remainder>=np.minimum(fixed.sum(axis=0),MIN_REMAIN)).all())
        rows.append({'name':name,'validation_cells':int(mask.sum()),'validation_rows':int(mask.any(axis=1).sum()),
            'continuous_validation_cells':int(mask[:,~encoded].sum()),'encoded_validation_cells':int(mask[:,encoded].sum()),
            'onehot_validation_cells':int(mask[:,onehot].sum()),'encoded_oof_available':bool(mask[:,encoded].any()),
            'zero_encoded_support_reason':None if mask[:,encoded].any() else 'No selected currently-visible encoded cell within the fixed per-column support caps.',
            'columns_with_zero_oof':int((~mask.any(axis=0)).sum()),'per_column_caps_satisfied':cap_ok,
            'validation_subset_of_current_fixed':True})
    return {'rate':RATE,'fallback_rate':FALLBACK_RATE,'fallback_below_cells':FALLBACK_MINIMUM_CELLS,
        'minimum_remaining':MIN_REMAIN,'seed_offsets':SEED_OFFSETS.copy(),'folds':rows,'families':family,
        'label_or_outer_test_values_used':False,'unknown_siblings_filled':False}

def direction_effective_rows(fold,val,a,b,cols):
    """Return Kish effective rows and unnormalized row directional mass.

    A row's mass is sum_target((a-b)**2) over selected columns. This reads
    prediction directions only, without validation truth or other labels.
    Kish support is calculated after rescaling masses for numerical stability;
    it equals `(sum(mass)**2)/sum(mass**2)` and is zero for identical experts.
    """
    fixed=np.asarray(fold.fixed_mask);val=np.asarray(val)
    if fixed.dtype!=bool or val.dtype!=bool or val.shape!=fixed.shape or (fixed&val).any():
        raise ValueError('Validation must be Boolean, shape-matched and hidden from fold fitting')
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=fixed.shape or b.shape!=fixed.shape:raise ValueError('Prediction shapes do not match fold coordinates')
    columns=np.asarray(cols)
    if columns.dtype==bool:
        if columns.shape!=(fixed.shape[1],):raise ValueError('Column mask width differs')
        keep=columns
    elif columns.ndim==1 and np.issubdtype(columns.dtype,np.integer):
        if (columns<0).any() or (columns>=fixed.shape[1]).any():raise ValueError('Column index outside fold')
        keep=np.zeros(fixed.shape[1],bool);keep[columns]=True
    else:raise ValueError('Columns must be a Boolean mask or integer indices')
    target=val&keep[None,:]
    mass=np.zeros(fixed.shape[0],float)
    if target.any():
        with np.errstate(over='ignore',invalid='ignore'):
            difference=a[target]-b[target]
            squared=np.square(difference)
        if not np.isfinite(squared).all():raise ValueError('Nonfinite or overflowed validation directions')
        contributions=np.zeros_like(a);contributions[target]=squared
        mass=contributions.sum(axis=1)
        if not np.isfinite(mass).all():raise ValueError('Directional row mass overflowed')
    peak=float(mass.max()) if len(mass) else 0.
    if peak==0:return 0.,mass
    scaled=mass/peak
    effective=float(np.square(scaled.sum())/np.square(scaled).sum())
    return effective,mass
