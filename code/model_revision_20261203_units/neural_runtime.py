"""Strict canonical-safe host/worker IO for the two official neural controls.

Only a sanitized normalized matrix and its visible mask cross the process
boundary. SourceUnitsView, evaluator targets and per-cell unit factors do not.
No model is loaded, fitted or inferred by importing this module.
"""
from __future__ import annotations
from pathlib import Path
import ast, copy, hashlib, importlib.util, json, os, subprocess, sys, uuid
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
TOOLS=ROOT/'tools/recent_models_20261202'
FORMAL=ROOT/'outputs/model_revision_20261203_units/formal/primary'
EXECUTION=FORMAL/'execution_plan.json';REGISTRATION=FORMAL/'research_plan.json'
INVENTORY=ROOT/'outputs/model_revision_20261203_units/formal_planning/formal_inventory_and_interface_plan.json'
INVENTORY_SHA='f4ada47c30639d2992b014a8d17a34ff873485a3a64152954690fac29579b3d6'
GUARD=ROOT/'code/model_revision_20261203/protocol_guard.py'
GUARD_SHA='7f85abaaa4399716276eb1507e5a4da4145f10973fc24ba888e8db6f30a2cfc4'
PYTHON=Path('E:/植物遮挡/outputs/harm_local_parallel_20261114/env/Scripts/python.exe')
CACHE_ROOT=ROOT/'tmp/model_revision_20261203_units/neural'
CACHE_KEYS=('TEMP','TMP','TMPDIR','CUDA_CACHE_PATH','TORCH_HOME','TORCHINDUCTOR_CACHE_DIR',
 'TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','PYTORCH_KERNEL_CACHE_PATH','HF_HOME','HF_HUB_CACHE',
 'HUGGINGFACE_HUB_CACHE','HF_DATASETS_CACHE','HF_ASSETS_CACHE','HF_MODULES_CACHE','TRANSFORMERS_CACHE',
 'TABPFN_MODEL_CACHE_DIR','TABPFN_STATE_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME',
 'XDG_CONFIG_HOME','JOBLIB_TEMP_FOLDER','PIP_CACHE_DIR','CUPY_CACHE_DIR','WANDB_DIR','WANDB_CACHE_DIR')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def content_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(path,value):
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT):raise PermissionError('Neural writes must stay within E:/waste')
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),'utf-8');tmp.replace(p)

def runtime_environment():
    """Dedicated process environment; never repurpose HOME or the shared bootstrap."""
    env=os.environ.copy()
    for k in CACHE_KEYS:
        path=CACHE_ROOT/k.lower();path.mkdir(parents=True,exist_ok=True);env[k]=str(path)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TABPFN_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',WANDB_MODE='disabled')
    return env

def arrays():
    try:import numpy as np
    except ModuleNotFoundError:
        p=ROOT/'tools/supplemental_pydeps'
        if str(p) not in sys.path:sys.path.insert(0,str(p))
        import numpy as np
    return np

def array_sha(a):
    np=arrays();a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.shape).encode()+a.dtype.str.encode()+a.tobytes()).hexdigest()

def guard_module():
    if sha(GUARD)!=GUARD_SHA:raise RuntimeError('Frozen sanitizer changed')
    name='_official_unit_neural_guard'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,GUARD);m=importlib.util.module_from_spec(spec)
        sys.modules[name]=m;spec.loader.exec_module(m)
    return sys.modules[name]

def budget(method):
    if sha(INVENTORY)!=INVENTORY_SHA:raise RuntimeError('Original official budgets changed')
    return copy.deepcopy(next(r['frozen_budget'] for r in read(INVENTORY)['method_runtime_inventory'] if r['method']==method))

def pinned_sources(adapter,worker,repo,old_bridge,old_sha,extras=()):
    if sha(old_bridge)!=old_sha:raise RuntimeError('Original official bridge source changed')
    paths=[Path(adapter),Path(worker),Path(__file__),HERE/'runtime_env.ps1',ROOT/'outputs/model_revision_20261203_units/formal/neural_adapter_plan.json',INVENTORY,GUARD,Path(old_bridge),*map(Path,extras)]
    paths.extend(p for p in Path(repo).rglob('*.py') if not any(x in p.parts for x in ['.git','__pycache__']))
    return {rel(p):sha(p) for p in sorted(set(paths))}

def load_exact_functions(path,expected,names,namespace):
    """Reuse exact frozen function ASTs; never import/execute the old CLI."""
    if sha(path)!=expected:raise RuntimeError('Frozen function source changed')
    tree=ast.parse(Path(path).read_text('utf-8-sig'));nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Frozen helper registry incomplete')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

def validate_authority(authority,method,seed,workdir,source_pins):
    required={'status','unit_identity','formal_execution_sha256','study_registration_sha256','task','model_input_signature','method','implementation_budget'}
    if not isinstance(authority,dict) or set(authority)!=required:raise PermissionError('Exact frozen canonical formal authority required')
    if not EXECUTION.is_file() or sha(EXECUTION)!=authority['formal_execution_sha256']:raise PermissionError('New formal execution is not frozen or changed')
    p=read(EXECUTION);t=authority['task']
    if p['status']!='frozen_new_unit_formal_before_any_fit' or p['cohort']!='primary' or p['projection'] is not None or p['old_cache_or_result_reuse_allowed']:raise PermissionError('Fresh canonical primary execution required')
    if (authority['status']!='frozen_units_formal_execution' or authority['method']!=method or method not in p['baseline_methods']
        or authority['unit_identity']!=p['unit_identity'] or authority['study_registration_sha256']!=sha(REGISTRATION)
        or p['registration_sha256']!=sha(REGISTRATION) or authority['implementation_budget']!=budget(method)):
        raise PermissionError('Official authority unit/source/budget identity mismatch')
    if set(t)!={'cohort','stem','protocol','seed','model_seed','test_sha256','fixed_sha256'} or t['cohort']!='primary' or t['model_seed']!=seed or seed!=t['seed']+17:raise PermissionError('Exact model seed and primary task required')
    matches=[x for x in p['tasks'] if x['stem']==t['stem']]
    if len(matches)!=1:raise PermissionError('Task not in frozen original20')
    old=matches[0]
    expected={k:old[k] for k in ['cohort','stem','protocol','seed','model_seed']}
    expected.update(test_sha256=old['test_array_sha256_typed'],fixed_sha256=old['fixed_array_sha256_typed'])
    if t!=expected:raise PermissionError('Frozen task masks/seed changed')
    slug=''.join(c if c.isalnum() else '_' for c in method).strip('_')
    target=FORMAL/'splits'/t['stem']/'neural'/slug
    if Path(workdir).resolve()!=target.resolve():raise PermissionError('Neural output must use the fresh frozen task directory')
    for path,h in source_pins.items():
        if p['source_sha256'].get(path)!=h or sha(ROOT/path)!=h:raise PermissionError('Official neural source not pinned by execution: '+path)
    return p

def validate_bundle(bundle,authority):
    np=arrays();g=guard_module();g.assert_sanitized(bundle)
    if g.view_signature(bundle)!=authority['model_input_signature']:raise ValueError('Neural safe-view signature differs')
    fixed=np.asarray(bundle.fixed_mask)
    if fixed.dtype!=bool or array_sha(fixed)!=authority['task']['fixed_sha256']:raise ValueError('Neural visibility differs from original task')
    if not np.array_equal(bundle.transforms.percent_divisor.to_numpy(float),np.ones(fixed.shape[1])):raise ValueError('Only canonical divisor1 inputs are admitted')
    if not all(str(x)=='preauthorized_canonical_units_no_reparse' for x in bundle.transforms.unit_decision):raise ValueError('Original unit heuristic cannot enter canonical official inference')
    visible=np.array(bundle.data.model_values,dtype=np.float64,copy=True)
    if visible.shape!=fixed.shape or not np.isfinite(visible[fixed]).all() or not np.isnan(visible[~fixed]).all():raise ValueError('Input must contain visible normalized values and unknown NaNs only')
    return visible,fixed.copy()

def validate_request(path):
    """Worker validates identity before importing torch or any official package."""
    np=arrays();path=Path(path).resolve();r=read(path);work=Path(r['workdir']).resolve()
    if path!=work/'request.json' or not work.is_relative_to(FORMAL.resolve()):raise PermissionError('Worker request outside new formal task')
    # A request cannot choose a convenient subset (including an empty set) of
    # source pins. Rebuild the complete static method registry without loading
    # torch, weights or either official model, then require exact equality.
    files={'TabImpute (2025)':'tabimpute_adapter.py','DiffPuter':'diffputer_adapter.py'}
    if r['method'] not in files:raise PermissionError('Unregistered official method')
    spec=importlib.util.spec_from_file_location('_neural_worker_source_registry',HERE/files[r['method']]);adapter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    if r['source_sha256']!=adapter.source_hashes():raise PermissionError('Worker requires the complete frozen official source registry')
    validate_authority(r['authority'],r['method'],r['seed'],work,r['source_sha256'])
    if content_sha({k:v for k,v in r.items() if k!='request_sha256'})!=r['request_sha256']:raise RuntimeError('Request descriptor changed')
    ip=work/'visible_normalized.npz'
    if sha(ip)!=r['input_file_sha256']:raise RuntimeError('Neural input file changed')
    with np.load(ip,allow_pickle=False) as z:
        if set(z.files)!={'visible','fixed'}:raise ValueError('Worker input may contain only visible values and mask')
        visible=z['visible'].copy();fixed=z['fixed'].copy()
    if (fixed.dtype!=bool or visible.dtype!=np.float64 or visible.shape!=fixed.shape or list(visible.shape)!=r['shape']
        or array_sha(visible)!=r['visible_array_sha256'] or array_sha(fixed)!=r['fixed_array_sha256'] or array_sha(fixed)!=r['authority']['task']['fixed_sha256']
        or not np.isfinite(visible[fixed]).all() or not np.isnan(visible[~fixed]).all()):raise ValueError('Worker visibility/type/shape mismatch')
    return r,visible,fixed

def finish(request,raw,unc,details):
    np=arrays();work=Path(request['workdir']);raw=np.asarray(raw);unc=np.asarray(unc)
    if raw.shape!=tuple(request['shape']) or unc.shape!=raw.shape or not np.isfinite(raw).all() or not np.isfinite(unc).all() or (unc<0).any():raise ValueError('Invalid official normalized raw/uncertainty output')
    np.save(work/'raw_normalized.npy',raw);np.save(work/'uncertainty_normalized.npy',unc)
    result={'status':'complete','request_sha256':request['request_sha256'],'input_file_sha256':request['input_file_sha256'],
        'source_sha256':request['source_sha256'],'authority':request['authority'],'raw_sha256':sha(work/'raw_normalized.npy'),
        'uncertainty_sha256':sha(work/'uncertainty_normalized.npy'),'details':details,'old_city_fit_or_output_reused':False,
        'source_units_or_evaluator_labels_received':False,'final_projection_performed_here':False}
    dump(work/'result.json',result);return result

def load_result(workdir,request):
    np=arrays();work=Path(workdir);r=read(work/'result.json')
    if r['status']!='complete' or r['request_sha256']!=request['request_sha256'] or r['authority']!=request['authority'] or r['source_sha256']!=request['source_sha256'] or r['old_city_fit_or_output_reused'] or r['source_units_or_evaluator_labels_received']:raise RuntimeError('Existing neural output belongs to another source/input/unit/budget')
    if r['raw_sha256']!=sha(work/'raw_normalized.npy') or r['uncertainty_sha256']!=sha(work/'uncertainty_normalized.npy'):raise RuntimeError('Neural output bytes changed')
    raw=np.load(work/'raw_normalized.npy',allow_pickle=False);unc=np.load(work/'uncertainty_normalized.npy',allow_pickle=False)
    if raw.shape!=tuple(request['shape']) or unc.shape!=raw.shape or not np.isfinite(raw).all() or not np.isfinite(unc).all() or (unc<0).any():raise RuntimeError('Invalid saved neural output')
    return raw,unc,[{'stage':'canonical_official_neural_adapter','method':request['method'],'receipt_path':rel(work/'result.json'),'receipt_sha256':sha(work/'result.json'),**r}]

def invoke(bundle,seed,*,workdir,device,authority,method,worker,source_pins):
    """The sole production entry; no model-side source view, no old output roots."""
    validate_authority(authority,method,seed,workdir,source_pins);visible,fixed=validate_bundle(bundle,authority)
    if device not in ['auto','cpu','cuda','cuda:0']:raise ValueError('Device must be auto, cpu or cuda:0')
    np=arrays();work=Path(workdir).resolve();work.mkdir(parents=True,exist_ok=True);inputfile=work/'visible_normalized.npz'
    identity={'method':method,'seed':seed,'workdir':str(work),'device':device,'authority':copy.deepcopy(authority),
        'source_sha256':source_pins,'shape':list(visible.shape),'visible_array_sha256':array_sha(visible),'fixed_array_sha256':array_sha(fixed)}
    existing=work/'request.json'
    if existing.is_file():
        request=read(existing)
        if any(request.get(k)!=v for k,v in identity.items()) or sha(inputfile)!=request['input_file_sha256']:raise RuntimeError('Neural workdir already belongs to different fresh execution')
    else:
        if any(work.iterdir()):raise RuntimeError('Unbound neural artifacts cannot be reused')
        np.savez_compressed(inputfile,visible=visible,fixed=fixed);request=dict(identity,input_file_sha256=sha(inputfile))
        request['request_sha256']=content_sha(request);dump(existing,request)
    validate_request(existing)
    if not (work/'result.json').is_file():
        if not PYTHON.is_file():raise FileNotFoundError('Pinned existing CUDA-capable Python unavailable; do not silently change environment')
        with (work/'worker.log').open('a',encoding='utf-8') as log:
            subprocess.run([str(PYTHON),'-B',str(worker),'--request',str(existing)],cwd=ROOT,env=runtime_environment(),
                stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    result=load_result(work,request)
    if guard_module().view_signature(bundle)!=authority['model_input_signature']:raise RuntimeError('Official adapter mutated safe input')
    return result

class gpu_lock:
    """Cooperate with existing official runs without removing another owner."""
    def __init__(self,active,method):self.active=active;self.method=method;self.path=TOOLS/'gpu.lock';self.token=str(uuid.uuid4())
    def __enter__(self):
        if self.active:
            fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            with os.fdopen(fd,'w') as f:json.dump({'owner':'canonical_'+self.method,'pid':os.getpid(),'token':self.token},f)
        return self
    def __exit__(self,*exc):
        if self.active and self.path.is_file() and read(self.path).get('token')==self.token:self.path.unlink()

def device_for(torch,requested):
    if requested=='auto':return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    chosen='cuda:0' if requested=='cuda' else requested
    if chosen.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable; no silent fallback')
    return chosen
