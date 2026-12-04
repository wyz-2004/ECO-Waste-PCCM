"""Public-library reference imputers, with explicitly shared released context.

No evaluator, source-unit view, original targets or outer loss enters this API.
The immutable upstream source files are loaded into private namespaces. Shims
only preserve APIs removed from current NumPy/SciPy/scikit-learn.
"""
from pathlib import Path
from types import ModuleType
from contextlib import contextmanager,redirect_stdout
import ast,hashlib,importlib.util,inspect,io,json,os,sys,threading,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];VENDOR=ROOT/'tools/comparator_validity_20261204/vendor';OUT=ROOT/'outputs/comparator_validity_20261204'
for key in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER','XDG_CACHE_HOME']:os.environ[key]=str(OUT/'tmp')
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
sys.path[:0]=[str(ROOT/'tools/supplemental_pydeps'),str(ROOT/'tools/ems_figure_pydeps')]
import numpy as np
import pandas as pd
from scipy.stats import mode as scipy_mode
from sklearn.utils import check_array as sklearn_check_array
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier
from threadpoolctl import threadpool_limits
METHODS=['Reference-MissForest','Reference-SoftImpute-r18','Reference-SoftImpute-r30','Reference-IterativeExtraTrees']
CONTEXT=['region_id','income_id','income_id_2022'];_LOCK=threading.RLock()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_sha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes());return h.hexdigest()
def source_hashes():
    paths=[Path(__file__),ROOT/'tools/comparator_validity_20261204/download_manifest.json',VENDOR/'missingpy/missforest.py',VENDOR/'missingpy/pairwise_external.py',VENDOR/'fancyimpute/soft_impute.py',VENDOR/'fancyimpute/solver.py',VENDOR/'fancyimpute/common.py',OUT/'reference_protocol.json']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
def check_array(*args,**kwargs):
    if 'force_all_finite' in kwargs and 'force_all_finite' not in inspect.signature(sklearn_check_array).parameters:kwargs['ensure_all_finite']=kwargs.pop('force_all_finite')
    return sklearn_check_array(*args,**kwargs)
class _NumpyAPI:
    def __getattr__(self,name):
        if name=='in1d':return lambda a,b:np.isin(np.asarray(a).ravel(),b)
        return getattr(np,name)
def _package(name,path):
    m=ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m;return m
def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def _forest_module(extra):
    prefix='_reference_missingpy_ET' if extra else '_reference_missingpy_RF';_package(prefix,VENDOR/'missingpy')
    pair=ModuleType(prefix+'.pairwise_external');pair.np=np
    src=VENDOR/'missingpy/pairwise_external.py';nodes=[n for n in ast.parse(src.read_text('utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='_get_mask']
    if len(nodes)!=1:raise RuntimeError('Upstream missing-value mask API changed')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src)+'::unaltered_mask_function','exec'),pair.__dict__);sys.modules[pair.__name__]=pair
    module=_load(prefix+'.missforest',VENDOR/'missingpy/missforest.py');module.np=_NumpyAPI();module.check_array=check_array
    module.mode=lambda *a,**k:scipy_mode(*a,**dict(k,keepdims=True))
    fits=[]
    def constructor(categorical):
        cls=(ExtraTreesClassifier if categorical else ExtraTreesRegressor) if extra else (RandomForestClassifier if categorical else RandomForestRegressor)
        def make(**kwargs):
            if kwargs.get('criterion')=='mse':kwargs['criterion']='squared_error'
            if kwargs.get('max_features')=='auto':kwargs['max_features']='sqrt' if categorical else 1.0
            if extra:kwargs['bootstrap']=False
            model=cls(**kwargs);original=model.fit
            def observed_fit(X,y,*args,**kw):
                fits.append({'categorical':categorical,'observed_rows':len(y),'predictor_columns':X.shape[1],'estimator':cls.__name__,'parameters':model.get_params(deep=False)})
                return original(X,y,*args,**kw)
            model.fit=observed_fit;return model
        return make
    module.RandomForestRegressor=constructor(False);module.RandomForestClassifier=constructor(True)
    return module,fits
def _soft_module():
    prefix='_reference_fancyimpute_070';_package(prefix,VENDOR/'fancyimpute')
    for name in ['common','solver','soft_impute']:
        m=_load(prefix+'.'+name,VENDOR/'fancyimpute'/(name+'.py'))
        if hasattr(m,'check_array'):m.check_array=check_array
    return m
def _context_matrix(context,n):
    if not isinstance(context,pd.DataFrame) or len(context)!=n or any(name not in context for name in CONTEXT):raise ValueError('All three released metadata fields are required')
    columns=[];names=[]
    for field in CONTEXT:
        series=context[field].astype('string').fillna('<MISSING>')
        for value in sorted(series.unique().tolist()):
            columns.append((series==value).to_numpy(float));names.append(field+'=='+str(value))
    return np.column_stack(columns),names
@contextmanager
def _rng(seed):
    saved=np.random.get_state();np.random.seed(int(seed))
    try:yield
    finally:np.random.set_state(saved)
def predict(safe,method,seed):
    if method not in METHODS:raise ValueError('Unregistered reference method')
    data=safe.data;fixed=np.asarray(safe.fixed_mask);X=np.asarray(data.model_values,float)
    if fixed.dtype!=bool or fixed.shape!=X.shape or not np.isfinite(X[fixed]).all():raise ValueError('Finite strict-safe fixed observations required')
    # Discard every nonfixed value before vocabulary, statistics or estimator IO.
    X=np.where(fixed,X,np.nan);before=array_sha(X);n,p=X.shape
    aux,aux_names=_context_matrix(data.context,n);matrix=np.column_stack([X,aux]);target_known=fixed.copy()
    categorical=np.array(['::' in f or f in data.binary_features for f in data.features],bool)
    if len(categorical)!=p:raise ValueError('Feature schema mismatch')
    start=time.perf_counter();metadata={'method':method,'seed':int(seed),'target_shape':[n,p],'fixed_mask_sha256':array_sha(fixed),'safe_target_values_sha256':before,'public_context_fields':CONTEXT,'auxiliary_names':aux_names,'auxiliary_sha256':array_sha(aux),'auxiliary_columns':len(aux_names),'auxiliary_fully_observed':True,'auxiliary_scored':False,'outer_truth_accessed':False,'new_fit':True}
    output=io.StringIO()
    with _LOCK,threadpool_limits(limits=1),_rng(seed),redirect_stdout(output):
        if 'SoftImpute' in method:
            module=_soft_module();rank=18 if '-r18' in method else 30
            imputer=module.SoftImpute(max_rank=rank,max_iters=100,convergence_threshold=.001,init_fill_method='zero',shrinkage_value=None,min_value=None,max_value=None,normalizer=None,verbose=False)
            svd=imputer._svd_step;maximum=imputer._max_singular_value;seen=[];sigma=[]
            def record_svd(*args,**kw):
                result=svd(*args,**kw);seen.append(int(result[1]));return result
            def record_max(*args,**kw):
                result=maximum(*args,**kw);sigma.append(float(result));return result
            imputer._svd_step=record_svd;imputer._max_singular_value=record_max
            filled=imputer.fit_transform(matrix)
            raw=filled[:,:p].copy();metadata.update(library='fancyimpute',version='0.7.0',max_rank=rank,iterations=len(seen),achieved_ranks=seen,train_only_sigma_max=sigma[0],shrinkage_value=sigma[0]/50.,convergence_threshold=.001,max_iters=100,no_median_blend=True,no_prediction_clipping=True)
        else:
            extra=method=='Reference-IterativeExtraTrees';module,fits=_forest_module(extra)
            nonempty=np.any(np.isfinite(matrix),axis=0);kept=np.flatnonzero(nonempty);work=matrix[:,kept].copy();cat=np.r_[categorical,np.ones(aux.shape[1],bool)][kept];maps={}
            for j in np.flatnonzero(cat):
                known=np.isfinite(work[:,j]);levels=np.unique(work[known,j]);maps[int(j)]=levels.copy();work[known,j]=np.searchsorted(levels,work[known,j])
            cat_indices=np.flatnonzero(cat).tolist();imputer=module.MissForest(max_iter=10,n_estimators=100,criterion=('mse','gini'),max_features='auto',n_jobs=1,random_state=int(seed),verbose=0,bootstrap=not extra)
            # Explicit fit/transform avoids unrelated modern mixin/tag API changes.
            filled=imputer.fit(work,cat_vars=cat_indices or None).transform(work)
            for j,levels in maps.items():
                indices=filled[:,j].astype(int)
                if not np.array_equal(indices,filled[:,j]) or (indices<0).any() or (indices>=len(levels)).any():raise RuntimeError('Categorical estimator returned a non-level')
                filled[:,j]=levels[indices]
            allfilled=np.zeros_like(matrix);allfilled[:,kept]=filled;raw=allfilled[:,:p].copy()
            empty=np.flatnonzero(~nonempty[:p]).tolist()
            metadata.update(library='missingpy',version='0.2.0',estimator_family='ExtraTrees mixed-type chained wrapper' if extra else 'MissForest RandomForest classifier/regressor',iterations=int(imputer.iter_count_),max_iters=10,n_estimators=100,upstream_return_previous_iteration=True,stopping_rule='unaltered missingpy numerical-and-categorical difference stopping',empty_target_columns=empty,empty_column_policy='exclude unidentifiable column from fitting; explicit zero in its existing normalized coordinates',categorical_target_columns=np.flatnonzero(categorical).tolist(),categorical_labels_from_fixed_only=True,regressor_max_features=1.0,classifier_max_features='sqrt',no_damping=True,no_prediction_clipping=True,estimator_fit_calls=len(fits),tree_fit_count=100*len(fits),estimator_fits=fits)
        if not np.isfinite(raw).all():raise RuntimeError('Reference imputer returned nonfinite targets')
        # Full known coordinates remain exact; constraint closure is evaluator-only.
        raw[fixed]=X[fixed]
    metadata['fit_elapsed_seconds']=time.perf_counter()-start;metadata['upstream_stdout']=output.getvalue();metadata['raw_sha256']=array_sha(raw)
    if array_sha(np.where(fixed,np.asarray(data.model_values,float),np.nan))!=before:raise RuntimeError('Reference model changed its input')
    return raw,np.ones_like(raw),metadata
