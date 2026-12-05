"""GPU-only metadata/resource facade. No model or process control at import."""
from pathlib import Path
from datetime import datetime,timezone
import ctypes as C,ctypes.wintypes as W,hashlib,importlib.util,json,math,os,re,subprocess,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];STUDY=ROOT/'outputs/confirmation_20261204'
OUT=STUDY/'recovery_gpu_v1';PROBES=OUT/'artificial_checkpoint_probe_gpu_named_v2'
CAP_SOURCE=HERE.parent/'recovery_job_cap_named.py';OUTER_SOURCE=HERE.parent/'recovery_outer_job.py';OWNER_SOURCE=HERE.parent/'resource_host_control_v2.py'
ORIGINAL_WORKER=ROOT/'code/model_revision_20261203_units/tabimpute_worker.py';ORIGINAL_WORKER_SHA='66c38592ae3cf1abb2fc2e91e5dbc2dfc97dba729a3065e12771f835f8cf3bc8'
ORIGINAL_RUNTIME=ROOT/'code/model_revision_20261203_units/neural_runtime.py';ORIGINAL_RUNTIME_SHA='c5566f81a0f380354c246d7bcdc57c96029bf47c2a10e44364bcd7ddd2766817'
EXEC_SHA='38df310e1994fef72225425a2e8af46c6229d479db73d58bc4f1081a735801e9'
GiB=2**30;CAP=4*GiB;GPU_RESERVE=2*GiB;GPU_FRACTION=.20
PROBE_PEER=OUT/'independent_review/gpu_probe_peer_review.json'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def need(v,message):
    if not v:raise PermissionError(message)
def load(p,name):
    if name not in sys.modules:
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
    return sys.modules[name]
def dump(p,d):
    p=Path(p).resolve();need(p.is_relative_to(OUT),'GPU recovery writes only in new namespace');p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n','utf-8');q.replace(p)
def exclusive(p,d):
    p=Path(p).resolve();need(p.is_relative_to(OUT),'Marker outside GPU namespace');p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def pins_check(pins):
    need(bool(pins),'Empty source registry')
    for name,digest in pins.items():
        p=(ROOT/name).resolve();need(p.is_relative_to(ROOT) and sha(p)==digest,'Source/authority changed: '+name)
def science():
    need(sha(STUDY/'execution_plan.json')==EXEC_SHA,'Original scientific execution changed')
    p=read(STUDY/'execution_plan.json');need(len(p['source_sha256'])==372 and p['required_rows']==175,'Original372/175 scope changed');pins_check(p['source_sha256'])
    need(sha(ORIGINAL_WORKER)==ORIGINAL_WORKER_SHA and sha(ORIGINAL_RUNTIME)==ORIGINAL_RUNTIME_SHA,'Original GPU worker/runtime changed');return p
def original_runtime():return load(ORIGINAL_RUNTIME,'_GPU_recovery_original_unit_runtime')
def budget():return load(HERE.parent/'tab_adapter.py','_GPU_recovery_original_budget').frozen_budget()
def source_hashes():
    old=load(HERE.parent/'tab_adapter.py','_GPU_recovery_original_budget')
    paths=[HERE/x for x in ['gpu_runtime.py','worker_gpu.py','probe_gpu.py']]+[ORIGINAL_WORKER,ORIGINAL_RUNTIME,CAP_SOURCE,OUTER_SOURCE,OWNER_SOURCE]
    return old.source_hashes()|{rel(p):sha(p) for p in paths}
def environment():
    env=os.environ.copy()
    for key in original_runtime().CACHE_KEYS:
        p=OUT/'tmp'/key.lower();p.mkdir(parents=True,exist_ok=True);env[key]=str(p)
    env.update(PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TABPFN_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',WANDB_MODE='disabled')
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
    return env
class PERF(C.Structure):
    _fields_=[('cb',W.DWORD),*[(n,C.c_size_t) for n in ['CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable','SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize']],('HandleCount',W.DWORD),('ProcessCount',W.DWORD),('ThreadCount',W.DWORD)]
class MEM(C.Structure):
    _fields_=[('length',W.DWORD),('MemoryLoad',W.DWORD),*[(n,C.c_ulonglong) for n in ['TotalPhys','AvailPhys','TotalPageFile','AvailPageFile','TotalVirtual','AvailVirtual','AvailExtendedVirtual']]]
def memory_sample():
    k=C.WinDLL('kernel32',use_last_error=True);p=C.WinDLL('psapi',use_last_error=True);k.GlobalMemoryStatusEx.argtypes=[C.POINTER(MEM)];k.GlobalMemoryStatusEx.restype=W.BOOL;p.GetPerformanceInfo.argtypes=[C.POINTER(PERF),W.DWORD];p.GetPerformanceInfo.restype=W.BOOL
    m=MEM();m.length=C.sizeof(m);a=PERF();a.cb=C.sizeof(a)
    if not k.GlobalMemoryStatusEx(C.byref(m)) or not p.GetPerformanceInfo(C.byref(a),C.sizeof(a)):raise C.WinError(C.get_last_error())
    return {'utc':now(),'available_physical_bytes':int(m.AvailPhys),'system_commit_headroom_bytes':int(a.CommitLimit-a.CommitTotal)*int(a.PageSize)}
def memory_admits(d):return d['available_physical_bytes']>=3*GiB+CAP and d['system_commit_headroom_bytes']>=3*GiB+CAP
def gpu_sample():
    text=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,memory.total,name','--format=csv,noheader,nounits'],text=True).strip();parts=text.split(',',2)
    need(len(parts)==3,'Unknown GPU resource response')
    return {'utc':now(),'physical_GPU_index':0,'free_bytes':int(float(parts[0])*2**20),'total_bytes':int(float(parts[1])*2**20),'name':parts[2].strip(),'required_free_bytes':math.ceil(GPU_RESERVE+GPU_FRACTION*int(float(parts[1])*2**20))}
def gpu_admits(d):return d['free_bytes']>=math.ceil(GPU_RESERVE+GPU_FRACTION*d['total_bytes'])
def resource_gate():
    need(not (STUDY/'resource_amendment_v2/dispatcher.lock').exists(),'Old CPU queue remains active')
    need(not (ROOT/'tools/recent_models_20261202/gpu.lock').exists(),'Another official GPU run owns the exclusive lock')
    m=memory_sample();g=gpu_sample();need(memory_admits(m) and gpu_admits(g),'Fresh dual host/GPU headroom insufficient');return {'host':m,'GPU':g}
def owner_identity(pid):
    p=load(OWNER_SOURCE,'_GPU_probe_readonly_owner').Native().proc(pid);need(p is not None,'Controller owner unknown/exited');return {'pid':pid,'creation_filetime':p['creation_filetime']}
def live_owner(d):need(owner_identity(d['pid'])['creation_filetime']==d['creation_filetime'],'Controller PID identity changed')
require_live_owner=live_owner
def formal_request(path):
    # Static closed boundary before importing a future formal handler. The
    # handler may be added later without changing these probe-verified cores.
    path=Path(path).resolve();need(path.is_relative_to(OUT.resolve()),'Formal request leaves new GPU namespace')
    p=HERE/'executor_gpu.py';execution=OUT/'execution_plan.json';publication=OUT/'public_gpu_receipt.json'
    need(p.is_file() and execution.is_file() and publication.is_file(),'Formal GPU authority/executor/publication is absent')
    plan=read(execution);public=read(publication)
    need(plan.get('status')=='frozen_uniform_GPU_confirmation_recovery' and plan.get('scientific_execution_sha256')==EXEC_SHA and plan.get('model_core_source_sha256')==source_hashes(),'Formal scientific/core identity changed')
    need(plan.get('selected_device')=='cuda:0' and plan.get('all25_Tab_selected_from_GPU') is True and plan.get('priorCPU_not_selected_by_scores') is True,'Predeclared uniform GPU decision missing')
    full=plan.get('full_source_sha256',{});need(full.get(rel(p))==sha(p) and all(full.get(k)==v for k,v in source_hashes().items()),'Future formal handler is not in the frozen complete registry');pins_check(full)
    acceptance=ROOT/plan['user_gpu_scope_acceptance_path'];need(sha(acceptance)==plan['user_gpu_scope_acceptance_sha256']=='b2f05f903a2c986db5428d042b01799e5e13a0948a3bf46c932e795afb182368','Actual uniform-GPU user scope changed')
    need(public.get('status')=='published_uniform_GPU_resource_policy_before_formal' and public.get('gpu_execution_sha256')==sha(execution) and public.get('scientific_execution_sha256')==EXEC_SHA and public.get('user_gpu_scope_acceptance_sha256')==sha(acceptance) and public.get('exact_readback') is True and re.fullmatch('[0-9a-f]{40}',public.get('commit','')),'Prospective actual safe policy commitment is required')
    return load(p,'_GPU_recovery_formal_executor').validate_worker_request(path)
