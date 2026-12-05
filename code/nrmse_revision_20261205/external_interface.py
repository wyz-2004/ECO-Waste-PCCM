"""Prepared custom-native bridge for a future common NRMSE route operator.

This module supplies no fitted model, official result, source loader or adoption
authority. City and custom domains must share the eventual optimizer; only the
declared source units, folds, sanitizer and native delivery callback differ.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib,sys
sys.dont_write_bytecode=True
ROOT=Path('E:/waste')
for p in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps']:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import numpy as np

DOMAINS={
 'defra':{'unit_policy':'sealed_domain_native_source_units_fit_only_v1','continuous_weight_sharing':'global_all_continuous_by_default',
   'normalized_convex_mixture_certified':False,'native_scope':'Constructed material/channel share normalization and free scalar bounds; not verified physical waste-flow conservation.',
   'native_postprocessing':'Default frozen common fixed_projection, including original infeasible-fixed flags.'},
 'ceads':{'unit_policy':'sealed_domain_native_source_units_fit_only_v1','continuous_weight_sharing':'global_all_continuous',
   'normalized_convex_mixture_certified':False,'native_scope':'Year-coupled row/fuel national carbon inventory equalities, fixed share equalities and nonnegative carbon QP.',
   'native_postprocessing':'After QP, derive only free fuel/sector shares and intensity proxy. Preserve fixed ratios/proxies and report declared flags; intensity is not a physical mixed-unit energy relation.'}}

def check(v,m):
    if not bool(v):raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_to_normalized(values,transforms):
    """External source storage -> own-fold normalized coordinates, once.

    percent_divisor belongs to that source/fold. It is NOT the City cellwise D.
    This mapping is for cross-view objective coordinates, not a projection.
    """
    x=np.asarray(values,float).copy();check(x.ndim==2 and x.shape[1]==len(transforms),'Source coordinate dimensions')
    for j,t in enumerate(transforms):
        x[:,j]/=float(t['percent_divisor'])
        if bool(t['log1p']):x[:,j]=np.log1p(x[:,j])
        x[:,j]=(x[:,j]-float(t['centre']))/float(t['scale'])
    return x
def normalized_to_source(values,transforms):
    x=np.asarray(values,float).copy();check(x.ndim==2 and x.shape[1]==len(transforms),'Normalized coordinate dimensions')
    for j,t in enumerate(transforms):
        x[:,j]=x[:,j]*float(t['scale'])+float(t['centre'])
        if bool(t['log1p']):x[:,j]=np.expm1(x[:,j])
        x[:,j]*=float(t['percent_divisor'])
    return x
def remap_own_to_reference(values,own_transforms,reference_transforms):
    return source_to_normalized(normalized_to_source(values,own_transforms),reference_transforms)

REUSE_KEYS=('candidate_provider_sha256','candidate_configuration_sha256','source_input_sha256',
 'feature_order_sha256','row_order_sha256','source_unit_policy','model_seed','test_mask_sha256','fixed_mask_sha256',
 'outer_transforms_sha256','meta_validation_sha256','meta_fit_sha256','meta_transforms_sha256',
 'projection_implementation_sha256','projection_objective_and_tolerances_sha256','public_metadata_sha256',
 'public_context_sha256','sanitizer_contract_sha256','signature_contract_sha256')
def reuse_differences(saved_identity,new_identity):
    """An empty difference list is necessary, never a reuse authorization."""
    missing=[k for k in REUSE_KEYS if k not in saved_identity or k not in new_identity]
    return {'missing':missing,'different':[k for k in REUSE_KEYS if k not in missing and saved_identity[k]!=new_identity[k]],
            'automatic_reuse_authorized':False,'requires_new_study_explicit_reuse_receipt':True}

@dataclass(frozen=True)
class NativeCallbacks:
    projection:object
    fold_factory:object
    sanitizer:object
    signature_fn:object
    def validate(self):
        check(all(callable(getattr(self,k)) for k in ['projection','fold_factory','sanitizer','signature_fn']),
              'All four custom-domain callbacks are required; no City default fallback')
        return self
    def as_model_kwargs(self):
        self.validate();return {k:getattr(self,k) for k in ['projection','fold_factory','sanitizer','signature_fn']}

class ExternalProjectionBridge:
    """Actual complete projection, without an assumed convex/fieldwise shortcut.

    The future driver owns a private native namespace and staging IO context.
    A CEADs _plans cache must never be transferred between public-RHS identities.
    A missing/failed callback is an explicit failure, not a switch to City Pi.
    """
    def __init__(self,domain,callbacks):
        check(domain in DOMAINS,'Unregistered external domain');self.domain=domain;self.callbacks=callbacks.validate();self.calls=0
    def project(self,safe,raw):
        x=np.asarray(raw,float);fixed=np.asarray(safe.fixed_mask)
        check(fixed.dtype==bool and x.shape==fixed.shape and np.isfinite(x).all(),'Finite projected input contract')
        check(not np.asarray(safe.test_mask).any() and np.array_equal(safe.observed_mask,fixed),'Model input exposes evaluator mask')
        for a in [safe.truth_norm,safe.physical,safe.original_values,safe.data.model_values,safe.schema.raw_values.to_numpy(float)]:
            check(np.isnan(np.asarray(a)[~fixed]).all(),'Custom-domain hidden numeric alias')
        before=self.callbacks.signature_fn(safe)
        # Every trial is projected as one whole matrix in its OWN fit coordinates.
        # The accepted output, not an unprojected Gram prediction, determines risk.
        result=self.callbacks.projection(safe,x.copy());self.calls+=1
        check(isinstance(result,tuple) and len(result)==2,'Native callback must return state and diagnostics')
        out,diag=result;out=np.asarray(out,float)
        check(out.shape==x.shape and np.isfinite(out).all(),'Nonfinite native callback result')
        known=np.asarray(safe.data.model_values)[fixed]
        check(out[fixed].tobytes()==known.tobytes(),'Native callback changed known normalized values')
        check(self.callbacks.signature_fn(safe)==before,'Native callback changed model input')
        # Preserve infeasible-fixed diagnostics, which are not prediction repairs.
        # Only a declared feasible component that fails its native tolerance is an
        # engineering failure. No blanket assertion on unenforced fixed proxies.
        if hasattr(diag,'columns') and 'feasible' in diag:
            feasible=diag['feasible'].to_numpy(bool)
            if 'status' in diag:check(not np.any(feasible&(diag['status'].to_numpy()!='pass')),'Declared feasible native component failed')
            if self.domain=='ceads' and 'max_relative_linear_residual' in diag:
                r=diag['max_relative_linear_residual'].to_numpy(float)
                check(np.isfinite(r).all() and not np.any(feasible&(r>1e-5)),'Declared carbon linear residual failed')
        return out,diag
    def contract(self):
        return {'status':'prepared_interface_not_frozen_model','domain':self.domain,**DOMAINS[self.domain],
          'projection_calls':self.calls,'all_trials_actual_complete_native':True,'City_factor_map_applied':False,
          'custom_projection_in_all_inner_fits_required':True,'global_postprojection_optimum_claimed':False,
          'encoded_policy':'Use explicit frozen roles. Current external schemas are entirely continuous, so categorical learner/Pcat is inactive; do not infer categorical roles from values in[0,1].',
          'risk_policy':'Only permitted training-meta labels; use own-coordinate inverse, declared common objective coordinates and actual post-native candidate state. The core must define pooled-cell normalization and fixed numerical allowance prospectively.'}
