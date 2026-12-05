"""Fresh-study, uniformly cuda:0 TabImpute adapter; no model at import.

Only visible normalized values/fixed mask cross the process boundary. The host
checks the complete new freeze registry; the child checks implementation-only
dependencies, never opens source responses or evaluator/mask arrays. Inference
uses the already reviewed original GPU function/code objects and public budget.
"""
from pathlib import Path
from types import SimpleNamespace
import copy,hashlib,importlib.util,json,os,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT/'outputs/adaptive_revision_20261205/formal';FREEZE=OUT/'source_freeze.json';PROTOCOL=OUT/'protocol.json'
METHOD='TabImpute (2025)';WORKER=HERE/'tab_gpu_worker.py'
UNIT=ROOT/'code/model_revision_20261203_units'
ORIGINAL_WORKER=UNIT/'tabimpute_worker.py';ORIGINAL_WORKER_SHA='66c38592ae3cf1abb2fc2e91e5dbc2dfc97dba729a3065e12771f835f8cf3bc8'
ORIGINAL_RUNTIME=UNIT/'neural_runtime.py';ORIGINAL_RUNTIME_SHA='c5566f81a0f380354c246d7bcdc57c96029bf47c2a10e44364bcd7ddd2766817'
GPU_WRAPPER=ROOT/'code/confirmation_20261204/recovery_gpu/worker_gpu.py'
RESOURCE=ROOT/'code/confirmation_20261204/recovery_gpu/gpu_runtime.py'
CAP_SOURCE=ROOT/'code/confirmation_20261204/recovery_job_cap_named.py'
OUTER_SOURCE=ROOT/'code/confirmation_20261204/recovery_outer_job.py'
CHECKPOINT_PROOF=ROOT/'outputs/confirmation_20261204/recovery_gpu_v1/independent_review/gpu_checkpoint_result_review.json'
NATIVE_PROOF=ROOT/'outputs/confirmation_20261204/named_job_cap_design/native_capability.json'
GiB=2**30;CAP=4*GiB;GPU_RESERVE=2*GiB;GPU_FRACTION=.20
TASK_KEYS=('cohort','stem','protocol','seed','model_seed','fold','test_array_sha256_typed','fixed_array_sha256_typed')
AUTH_KEYS={'status','study_id','source_freeze_sha256','protocol_sha256','task_identity','model_input_signature','method','implementation_budget','seed','workdir'}

def need(v,msg):
    if not v:raise PermissionError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(p,name):
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return sys.modules[name]
def rt():return load(ORIGINAL_RUNTIME,'_nrmse_tab_original_runtime')
def adapter():return load(UNIT/'tabimpute_adapter.py','_nrmse_tab_original_budget')
def budget():return adapter().frozen_budget()
def arrays():return rt().arrays()
def safe_path(p):
    p=Path(p).resolve();need(p.is_relative_to(OUT.resolve()),'Tab writes must stay in new NRMSE study');return p
def dump(p,d):
    p=safe_path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def mask_sha(x):
    np=arrays();a=np.asarray(x)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def source_hashes():
    # The old adapter contributes code/library/checkpoint metadata, not its
    # historical scientific execution or data/results. No checkpoint load.
    paths=[Path(__file__),WORKER,GPU_WRAPPER,RESOURCE,CAP_SOURCE,OUTER_SOURCE,CHECKPOINT_PROOF,NATIVE_PROOF]
    return adapter().source_hashes()|{rel(p):sha(p) for p in paths}
def pins_check(pins):
    need(isinstance(pins,dict) and bool(pins),'Nonempty pinned registry required')
    for n,h in pins.items():
        p=(ROOT/n).resolve();need(p.is_relative_to(ROOT) and sha(p)==h,'Frozen source changed: '+n)
def identity(t):return {k:t[k] for k in TASK_KEYS}

def preflight_evidence():
    """Reuse exact inference/native evidence, not old scientific authorities."""
    p=read(CHECKPOINT_PROOF);n=read(NATIVE_PROOF)
    need(p.get('status')=='passed' and p.get('actual_device')=='cuda:0' and
         p.get('formal_data_used') is False and p.get('CPU_only_preflight_relabelled_GPU') is False and
         p.get('implementation_budget_sha256')==digest(budget()) and p.get('checks') and
         all(x.get('passed') is True for x in p['checks']),'Actual original GPU checkpoint evidence missing')
    critical=[ORIGINAL_WORKER,ORIGINAL_RUNTIME,GPU_WRAPPER,RESOURCE,CAP_SOURCE,OUTER_SOURCE]
    for path in critical:
        need(p['model_core_source_sha256'].get(rel(path))==sha(path),'Probed original inference/native dependency changed')
    for path,h in adapter().source_hashes().items():
        if path.startswith('tools/recent_models_20261202/tabimpute_official/'):
            need(p['model_core_source_sha256'].get(path)==h,'Official library differs from actual GPU checkpoint evidence')
    need(n.get('status')=='passed_native_stdlib_JobObject_capability_only' and
         n.get('checkpoint_preflight_passed') is False and n['source_sha256'].get(rel(CAP_SOURCE))==sha(CAP_SOURCE),
         'Native named-job evidence missing or relabelled as checkpoint evidence')
    detail=ROOT/n['report_path'];need(sha(detail)==n['report_sha256'],'Native capability detail changed')
    d=read(detail);need(d.get('status')==n['status'] and d.get('checks') and all(x.get('passed') is True for x in d['checks']),
                       'Native capability checks failed')
    return {'actual_original_GPU_checkpoint_proof_sha256':sha(CHECKPOINT_PROOF),
            'actual_named_job_native_proof_sha256':sha(NATIVE_PROOF),
            'new_model_calls_performed_by_this_check':0}

def validate_authority(a,seed,workdir,source_pins=None,*,worker=False):
    work=safe_path(workdir)
    need(isinstance(a,dict) and set(a)==AUTH_KEYS,'Exact new-study authority schema required')
    need(a['status']=='frozen_adaptive_formal_prediction' and a['study_id']=='adaptive_revision_20261205' and
         a['method']==METHOD and a['seed']==seed and a['workdir']==str(work),'New Tab authority scope/path/seed differs')
    need(FREEZE.is_file() and PROTOCOL.is_file(),'Root source freeze and mask protocol are absent')
    need(a['source_freeze_sha256']==sha(FREEZE) and a['protocol_sha256']==sha(PROTOCOL),'New study freeze/protocol changed')
    f=read(FREEZE);p=read(PROTOCOL)
    need(f.get('status')=='approved_adaptive_model_frozen_before_new_masks' and f.get('source_frozen_before_mask_draw') is True,
         'Root prospective model/source freeze missing')
    need(p.get('status')=='frozen_adaptive_revision_masks_before_new_fit' and p.get('source_freeze_sha256')==sha(FREEZE) and
         p.get('task_count')==25 and len(p.get('tasks',[]))==25 and METHOD in p.get('main_methods',[]),
         'Fresh25 registered task/protocol scope differs')
    task=a['task_identity'];matches=[t for t in p['tasks'] if t['stem']==task.get('stem')]
    need(len(matches)==1 and task==identity(matches[0]) and task['cohort']=='adaptive_revision_20261205' and
         task['model_seed']==seed and task['model_seed']==task['seed']+17 and task['stem'] in work.parts,
         'Exact registered task/mask hashes/model seed required')
    need(a['implementation_budget']==budget(),'Official checkpoint/context/permutation budget differs')
    need(isinstance(a['model_input_signature'],str) and len(a['model_input_signature'])==64,'Model-input signature missing')
    own=source_hashes()
    need(all(f['source_sha256'].get(k)==h for k,h in own.items()) and p.get('source_sha256')==f['source_sha256'],
         'Root freeze does not bind the complete Tab implementation registry')
    if worker:
        need(source_pins==own,'Worker needs exact implementation-only registry, not a chosen subset/extra data')
        pins_check(own)  # implementation sources only: no source data/labels.
    else:
        need(source_pins==f['source_sha256'],'Host requires complete new source-freeze registry')
        pins_check(source_pins)
    need(sha(ORIGINAL_WORKER)==ORIGINAL_WORKER_SHA and sha(ORIGINAL_RUNTIME)==ORIGINAL_RUNTIME_SHA,'Original infer/runtime changed')
    preflight_evidence()
    return matches[0],f,p

def make_authority(safe,task,workdir):
    # Host-only canonical dependencies; never imported by worker validation.
    study=load(HERE/'study_runtime.py','_nrmse_tab_host_canonical');cr,runtime=study.canonical()
    runtime.f.guard.assert_sanitized(safe)
    return {'status':'frozen_adaptive_formal_prediction','study_id':'adaptive_revision_20261205',
      'source_freeze_sha256':sha(FREEZE),'protocol_sha256':sha(PROTOCOL),'task_identity':identity(task),
      'model_input_signature':runtime.f.guard.view_signature(safe),'method':METHOD,
      'implementation_budget':budget(),'seed':task['model_seed'],'workdir':str(safe_path(workdir))}

def visible_input(safe,a):
    np=arrays();study=load(HERE/'study_runtime.py','_nrmse_tab_host_canonical');_,runtime=study.canonical()
    runtime.f.guard.assert_sanitized(safe)
    need(runtime.f.guard.view_signature(safe)==a['model_input_signature'],'Sanitized model-input signature differs')
    fixed=np.asarray(safe.fixed_mask);visible=np.asarray(safe.data.model_values,dtype=np.float64).copy()
    need(fixed.dtype==bool and mask_sha(fixed)==a['task_identity']['fixed_array_sha256_typed'],'New typed visibility hash differs')
    need(visible.shape==fixed.shape and np.isfinite(visible[fixed]).all() and np.isnan(visible[~fixed]).all(),'Visible/hidden input contract')
    need(np.array_equal(safe.transforms.percent_divisor.to_numpy(float),np.ones(visible.shape[1])) and
         all(str(v)=='preauthorized_canonical_units_no_reparse' for v in safe.transforms.unit_decision),
         'Only canonical source units may enter official inference')
    return visible,fixed.copy()

def descriptor(a,visible,fixed):
    return {'role':'adaptive_revision_fresh_Tab_GPU_prediction','method':METHOD,'seed':a['seed'],'device':'cuda:0',
        'workdir':a['workdir'],'authority':copy.deepcopy(a),'source_sha256':source_hashes(),
        'shape':list(visible.shape),'visible_array_sha256':rt().array_sha(visible),
        'fixed_array_sha256':rt().array_sha(fixed),'fixed_mask_protocol_sha256':mask_sha(fixed),
        'job_commit_cap_bytes':CAP,'source_units_or_evaluator_labels_received':False}

def validate_request(path):
    np=arrays();path=safe_path(path);q=read(path);work=safe_path(q['workdir'])
    need(path==work/'request.json','Worker request path differs')
    validate_authority(q['authority'],q['seed'],work,q.get('source_sha256'),worker=True)
    claim=read(work/'adapter_claim.json')
    need(claim=={'status':'exclusive_fresh_Tab_GPU_request','authority_sha256':digest(q['authority'])},
         'Worker lacks the exact exclusive new request claim')
    need(q.get('role')=='adaptive_revision_fresh_Tab_GPU_prediction' and q.get('device')=='cuda:0' and
         q.get('job_commit_cap_bytes')==CAP and q.get('source_units_or_evaluator_labels_received') is False,'Worker role/device/input scope changed')
    ip=work/'visible_normalized.npz';need(sha(ip)==q['input_file_sha256'],'Input package bytes changed')
    with np.load(ip,allow_pickle=False) as z:
        need(set(z.files)=={'visible','fixed'},'Worker package may contain only visible/fixed')
        visible=z['visible'].copy();fixed=z['fixed'].copy()
    need(visible.dtype==np.float64 and fixed.dtype==bool and visible.shape==fixed.shape and
         list(visible.shape)==q['shape'] and np.isfinite(visible[fixed]).all() and np.isnan(visible[~fixed]).all(),
         'Worker visibility/type/shape invalid')
    expected=descriptor(q['authority'],visible,fixed)|{'input_file_sha256':sha(ip)}
    expected['request_sha256']=digest(expected)
    need(q==expected and mask_sha(fixed)==q['authority']['task_identity']['fixed_array_sha256_typed'],
         'Worker exact descriptor/fixed mask differs')
    return q,visible,fixed

def environment():
    env=os.environ.copy()
    for k in rt().CACHE_KEYS:
        target=OUT/'tmp/tab_gpu'/k.lower();target.mkdir(parents=True,exist_ok=True);env[k]=str(target)
    env.update(PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
      TRANSFORMERS_OFFLINE='1',TABPFN_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',WANDB_MODE='disabled')
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    return env

def resource_gate():
    old=load(RESOURCE,'_nrmse_tab_resource_observations')
    need(not (rt().TOOLS/'gpu.lock').exists(),'Official GPU mutex already owned')
    host=old.memory_sample();gpu=old.gpu_sample()
    need(old.memory_admits(host) and old.gpu_admits(gpu),'Fresh physical/commit>=7GiB or GPU2GiB+.20total gate failed')
    outer=load(OUTER_SOURCE,'_nrmse_tab_outer_readonly').inspect_current_outer_job(expected_new_job_cap_bytes=CAP)
    need(outer.get('closed_reason')!='outer_job_or_process_limit_is_stricter_than_private_cap','Known inherited job limit is tighter than4GiB')
    return {'host':host,'GPU':gpu,'outer':outer,
        'higher_ancestors_scope':'Unknown ancestors are observed rather than certified capacity. All inherited limits remain effective; no breakaway/limit relaxation; exact owned4GiB cap is read back in the child.'}

def inference_facade(request):
    return SimpleNamespace(science=lambda:validate_authority(request['authority'],request['seed'],request['workdir'],request['source_sha256'],worker=True),
      ORIGINAL_WORKER=ORIGINAL_WORKER,ORIGINAL_WORKER_SHA=ORIGINAL_WORKER_SHA,
      ORIGINAL_RUNTIME_SHA=ORIGINAL_RUNTIME_SHA,need=need,rel=rel,GPU_RESERVE=GPU_RESERVE,GPU_FRACTION=GPU_FRACTION)

def worker(path):
    q,visible,fixed=validate_request(path);work=safe_path(q['workdir'])
    cap=load(CAP_SOURCE,'_nrmse_tab_owned_cap');member=cap.verify_current_job(expected_commit_cap_bytes=CAP)
    need(member.get('verified') is True,'Exact inherited owned4GiB job membership missing')
    marker={'request_sha256':q['request_sha256'],'source_freeze_sha256':q['authority']['source_freeze_sha256'],
            'protocol_sha256':q['authority']['protocol_sha256'],'actual_entrypoint':rel(WORKER)}
    dump(work/'worker_entered.json',marker);dump(work/'inference_started.json',marker)
    original=load(GPU_WRAPPER,'_nrmse_tab_original_GPU_function')
    raw,unc,details=original.inference(q,visible,inference_facade(q))
    d=details['GPU_recovery_runtime'];d['retained_wrapper_reported_path']=d.pop('actual_entrypoint');d['actual_entrypoint']=rel(WORKER)
    details.update(new_study='adaptive_revision_20261205',GPU_job_cap_membership=member,
                   original_GPU_inference_function_sha256=sha(GPU_WRAPPER),new_formal_predictions=1)
    return rt().finish(q,raw,unc,details)

def load_saved(work,q):
    c=read(work/'job_cap_receipt.json');before=c['cap_readback_before_resume'];after=c['post_exit_job_information']
    need(c.get('status')=='exited' and c.get('root_returncode')==0 and
         c.get('outcome_status')=='new_capped_process_exited_successfully' and c.get('source_sha256')==q['source_sha256'] and
         c.get('requested_job_commit_limit_bytes')==CAP,'No successful exact-source capped launch; no automatic retry')
    need(before['limit_flags']==after['limit_flags']==8704 and before['job_commit_limit_bytes']==after['job_commit_limit_bytes']==CAP and
         after['active_processes']==0 and c['root_exited_but_owned_descendants_still_active'] is False and
         c['remaining_owned_members_will_be_terminated_on_close'] is False,'Cap membership/descendant completion differs')
    for name in ['worker_entered.json','inference_started.json']:
        d=read(work/name);need(d['request_sha256']==q['request_sha256'] and
            d['source_freeze_sha256']==q['authority']['source_freeze_sha256'] and d['protocol_sha256']==q['authority']['protocol_sha256'],
            'Saved worker entry binds another request or study')
    value=read(work/'result.json');need(value['input_file_sha256']==q['input_file_sha256'] and value['final_projection_performed_here'] is False,'Saved result input/projection identity differs')
    raw,unc,logs=rt().load_result(work,q);details=logs[0]['details'];member=details['GPU_job_cap_membership'];owned=c['new_owned_process']
    need(details['device']=='cuda:0' and details['implementation_budget']==budget() and
         details.get('new_study')=='adaptive_revision_20261205' and
         details.get('original_GPU_inference_function_sha256')==sha(GPU_WRAPPER) and
         details['GPU_recovery_runtime'].get('actual_entrypoint')==rel(WORKER) and
         details['GPU_recovery_runtime'].get('original_infer_code_object_retained') is True and
         member['verified'] is True and member['limit_flags']==8704 and member['job_commit_limit_bytes']==CAP and
         member['private_owned_job_name']==owned['private_owned_job_name'] and member['private_owned_job_nonce']==owned['private_owned_job_nonce'] and
         member['query_access']=='JOB_OBJECT_QUERY_only' and member['query_handle_closed_before_return'] is True and member['ancestor_limits_bypassed'] is False,
         'Saved actual GPU/budget/exact owned job membership differs')
    return raw,unc,logs

def predict(safe,seed,workdir,authority,source_pins):
    """Return raw,U,logs; final native/Pcat/source scoring stays in main runner."""
    work=safe_path(workdir);validate_authority(authority,seed,work,source_pins)
    visible,fixed=visible_input(safe,authority);base=descriptor(authority,visible,fixed)
    if (work/'request.json').is_file():
        q,_,_=validate_request(work/'request.json')
        need(all(q.get(k)==v for k,v in base.items()),'Existing work belongs to another input/task')
        need((work/'result.json').is_file(),'Incomplete attempt retained; explicit recovery required, no automatic reinference')
        return load_saved(work,q)
    need(not work.exists() or not any(work.iterdir()),'Unbound earlier neural artifacts cannot be overwritten')
    resources=resource_gate();work.mkdir(parents=True,exist_ok=True)
    dump(work/'adapter_claim.json',{'status':'exclusive_fresh_Tab_GPU_request','authority_sha256':digest(authority)})
    np=arrays();np.savez_compressed(work/'visible_normalized.npz',visible=visible,fixed=fixed)
    q=base|{'input_file_sha256':sha(work/'visible_normalized.npz')};q['request_sha256']=digest(q);dump(work/'request.json',q)
    dump(work/'resource_admission.json',resources);validate_request(work/'request.json')
    cap=load(CAP_SOURCE,'_nrmse_tab_owned_cap');need(rt().PYTHON.is_file(),'Pinned CUDA-capable E Python missing')
    try:
        result=cap.run_capped([str(rt().PYTHON),'-B',str(WORKER),'--request',str(work/'request.json')],
            workdir=ROOT,environment=environment(),job_commit_cap_bytes=CAP,source_pins=q['source_sha256'],
            authorization={'status':'reviewed_recovery_attempt_launch','maximum_job_commit_cap_bytes':CAP,
                           'activation_and_resource_preflight_verified':True,'dual_memory_admission_verified':True},
            log_path=work/'worker.log',receipt_path=work/'job_cap_receipt.json')
        need(result.get('status')=='exited' and result.get('root_returncode')==0,'Fresh GPU job failed; retain all artifacts, no automatic retry')
        return load_saved(work,q)
    except BaseException as exc:
        if not (work/'failure.json').exists():dump(work/'failure.json',{'status':'failed_retained_no_automatic_retry','type':type(exc).__name__,'message':str(exc),'request_sha256':q['request_sha256']})
        raise

def metadata_check():
    preflight_evidence();np=arrays();pins=source_hashes();pins_check(pins)
    need(rt().PYTHON.is_file(),'Pinned E CUDA-capable interpreter missing')
    return {'status':'prepared_dependency_check_only_no_model','implementation_source_files':len(pins),
            'numpy_available':bool(np.__version__),'Torch_imported':'torch' in sys.modules,
            'pandas_imported':'pandas' in sys.modules,'formal_authority_consumed':False,
            'checkpoint_loaded':False,'GPU_initialized_by_this_check':False,'model_calls':0}
