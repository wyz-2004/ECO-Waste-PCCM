"""Numeric-only external SoftImpute library heads, without invented City context.

The upstream fancyimpute0.7.0 algorithm and settings match the registered City
reference adapter. Its input contract differs explicitly: normalized numeric
responses only, with zero auxiliary columns. Native delivery remains the
caller's responsibility, using the supplied complete external callback.
"""
from pathlib import Path
from dataclasses import fields,is_dataclass
from contextlib import redirect_stdout
import hashlib,importlib.util,io,os,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
TMP=ROOT/'outputs/nrmse_revision_20261205/tmp/external_spectral'
def configure():
    TMP.mkdir(parents=True,exist_ok=True)
    for k in ['TEMP','TMP','TMPDIR','JOBLIB_TEMP_FOLDER','XDG_CACHE_HOME','MPLCONFIGDIR']:os.environ[k]=str(TMP)
configure()
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
import external_routing as external
np=external.np
from threadpoolctl import threadpool_limits
STANDARD=ROOT/'code/comparator_validity_20261204/standard_adapters.py'
STANDARD_SHA='1f8528240ab3190e28fd824603075e7083041bc51a17dd2127299360370faaac'
METHODS=('Reference-SoftImpute-r18','Reference-SoftImpute-r30')
CALLBACKS=('projection','fold_factory','sanitizer','signature_fn')
_STD=None

def check(v,msg):
    if not bool(v):raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def array_sha(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def standard():
    global _STD
    check(sha(STANDARD)==STANDARD_SHA,'Frozen standard adapter changed')
    if _STD is None:
        spec=importlib.util.spec_from_file_location('_nrmse_external_spectral_standard',STANDARD)
        _STD=importlib.util.module_from_spec(spec);sys.modules[spec.name]=_STD;spec.loader.exec_module(_STD)
    configure()
    return _STD
def source_hashes():
    return standard().source_hashes()|{rel(Path(__file__)):sha(__file__),
      rel(HERE/'external_routing.py'):sha(HERE/'external_routing.py'),
      rel(HERE/'external_interface.py'):sha(HERE/'external_interface.py')}

def validate_input(safe,callbacks):
    check(isinstance(callbacks,dict) and all(callable(callbacks.get(k)) for k in CALLBACKS),
          'All four original custom-domain callbacks are required')
    external._assert_safe(safe)
    # Preserve strict dataclass/alias isolation while the registered sanitizer
    # verifies the exact documented public-metadata exception for this domain.
    for obj in [safe,safe.data,safe.schema]:
        check(is_dataclass(obj) and set(vars(obj))=={f.name for f in fields(obj)},
              'Unexpected external Bundle/PreparedData field or dynamic alias')
    fixed=np.asarray(safe.fixed_mask)
    for prepared in [safe.data,safe.schema]:
        check(list(prepared.features)==list(safe.data.features) and
              np.array_equal(prepared.observed_mask,fixed),'Prepared field/visibility inventory differs')
        for value in [prepared.model_values,prepared.raw_values.to_numpy(float)]:
            a=np.asarray(value)
            check(a.shape==fixed.shape and np.isnan(a[~fixed]).all() and np.isfinite(a[fixed]).all(),
                  'Hidden numeric alias in external PreparedData')
    check(not any('::' in f or f in safe.data.binary_features for f in safe.data.features),
          'External spectral library currently requires explicit all-continuous fields')
    signature=callbacks['signature_fn'];before=signature(safe)
    rebuilt=callbacks['sanitizer'](safe);external._assert_safe(rebuilt)
    check(signature(rebuilt)==before and signature(safe)==before,
          'External public metadata/numeric state differs from its registered sanitized view')
    visible=np.asarray(safe.data.model_values,float)
    return {'model_input_signature':before,'normalized_input_sha256':array_sha(visible),
            'fixed_mask_sha256':array_sha(fixed),'shape':list(visible.shape),
            'input_contract':'own_fit_normalized_numeric_responses_only_no_auxiliary_context',
            'auxiliary_columns':0}

def predict(safe,method,seed,callbacks):
    check(method in METHODS,'Only the two source-fixed SoftImpute ranks are registered')
    identity=validate_input(safe,callbacks);std=standard()
    fixed=np.asarray(safe.fixed_mask);X=np.where(fixed,np.asarray(safe.data.model_values,float),np.nan)
    before=array_sha(X);rank=18 if method==METHODS[0] else 30
    started=time.perf_counter();output=io.StringIO();seen=[];sigma=[]
    # Exactly the original reference adapter's solver, settings, RNG scope and
    # one-thread linear algebra. No train-derived clipping, blend or fake aux.
    with std._LOCK,threadpool_limits(limits=1),std._rng(seed),redirect_stdout(output):
        module=std._soft_module()
        imputer=module.SoftImpute(max_rank=rank,max_iters=100,convergence_threshold=.001,
             init_fill_method='zero',shrinkage_value=None,min_value=None,max_value=None,
             normalizer=None,verbose=False)
        svd=imputer._svd_step;maximum=imputer._max_singular_value
        def recorded_svd(*args,**kwargs):
            result=svd(*args,**kwargs);seen.append(int(result[1]));return result
        def recorded_max(*args,**kwargs):
            result=maximum(*args,**kwargs);sigma.append(float(result));return result
        imputer._svd_step=recorded_svd;imputer._max_singular_value=recorded_max
        raw=np.asarray(imputer.fit_transform(X.copy()),float).copy()
        check(raw.shape==X.shape and np.isfinite(raw).all(),'External SoftImpute returned invalid completion')
        check(len(sigma)==1 and np.isfinite(sigma[0]) and sigma[0]>=0,'Unchanged default shrinkage rule was not recorded')
        raw[fixed]=X[fixed]
    after=validate_input(safe,callbacks)
    check(after==identity and array_sha(np.where(fixed,np.asarray(safe.data.model_values,float),np.nan))==before,
          'External spectral fit changed its input')
    check(raw[fixed].tobytes()==X[fixed].tobytes(),'External spectral fit changed known values')
    metadata={'method':method,'seed':int(seed),'library':'fancyimpute','version':'0.7.0',
      'max_rank':rank,'iterations':len(seen),'achieved_ranks':seen,
      'train_only_sigma_max':sigma[0],'shrinkage_value':sigma[0]/50.,
      'convergence_threshold':.001,'max_iters':100,'init_fill_method':'zero',
      'normalizer':None,'min_value':None,'max_value':None,'no_median_blend':True,
      'no_prediction_clipping':True,'new_fit':True,'outer_truth_accessed':False,
      'native_projection_performed_here':False,'auxiliary_columns':0,'auxiliary_names':[],
      'public_context_used_by_solver':False,'no_synthetic_City_context_created':True,
      'available_public_context_fields':list(safe.data.context.columns),
      'input_contract':identity['input_contract'],'target_shape':list(X.shape),
      'safe_target_values_sha256':before,'fixed_mask_sha256':array_sha(fixed),
      'model_input_signature':identity['model_input_signature'],
      'empty_numeric_columns':np.flatnonzero(~fixed.any(axis=0)).tolist(),
      'empty_response_rows':int((~fixed.any(axis=1)).sum()),
      'empty_support_policy':'All response coordinates retained; upstream zero initialization and unchanged completion; no fabricated observed labels.',
      'raw_sha256':array_sha(raw),'fit_elapsed_seconds':time.perf_counter()-started,
      'upstream_stdout':output.getvalue(),'source_sha256':source_hashes()}
    return raw,np.ones_like(raw),metadata
