"""Original GPU infer code object under a separately declared resource facade."""
from pathlib import Path
from types import FunctionType
import argparse,importlib.util,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
def load(p,name):
    if name not in sys.modules:
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
    return sys.modules[name]
def inference(request,visible,runtime,observer=None):
    runtime.science();old=load(runtime.ORIGINAL_WORKER,'_GPU_original_frozen_unit_worker')
    record={'actual_device':'cuda:0','original_infer_source_sha256':runtime.ORIGINAL_WORKER_SHA,'original_runtime_source_sha256':runtime.ORIGINAL_RUNTIME_SHA,'CPU_RNG_guard_installed':False,'GPU_fraction':.20,'CPU_host_threads':1,'cross_device_byte_equality_claimed':False}
    class Facade:
        def __getattr__(self,key):return getattr(old.rt,key)
        def device_for(self,torch,requested):
            runtime.need(requested=='cuda:0','This new entry permits only the fixed cuda:0 device')
            selected=old.rt.device_for(torch,requested);runtime.need(selected=='cuda:0','No CPU or alternate-device fallback');self.torch=torch;return selected
        def gpu_lock(self,active,method):
            runtime.need(active is True,'Original infer must take its GPU path');original=old.rt.gpu_lock(active,method);facade=self
            class Locked:
                def __enter__(self):
                    original.__enter__()
                    try:
                        free,total=facade.torch.cuda.mem_get_info(0)
                        runtime.need(free>=runtime.GPU_RESERVE+runtime.GPU_FRACTION*total,'GPU free reserve failed after exclusive original lock')
                        record['GPU_after_exclusive_lock']={'free_bytes':int(free),'total_bytes':int(total),'reserve_bytes':runtime.GPU_RESERVE,'original_fraction':.20}
                        return self
                    except BaseException:
                        original.__exit__(*sys.exc_info());raise
                def __exit__(self,*exc):return original.__exit__(*exc)
            return Locked()
    ns=dict(old.__dict__);ns['rt']=Facade();base=FunctionType(old.backend.__code__,ns,'backend',old.backend.__defaults__,old.backend.__closure__);contexts=[]
    def backend():
        values=base()
        if observer is not None:
            context=observer(values[1],values[3]);receipt=context.__enter__();contexts.append(context);record['observer']=receipt
        return values
    ns['backend']=backend;infer=FunctionType(old.infer.__code__,ns,'infer',old.infer.__defaults__,old.infer.__closure__)
    try:raw,unc,details=infer(request,visible)
    finally:
        for context in reversed(contexts):context.__exit__(*sys.exc_info())
    runtime.need(infer.__code__ is old.infer.__code__ and old.rt is old.__dict__['rt'],'Original infer code object or module globals changed')
    details['GPU_recovery_runtime']=record|{'actual_entrypoint':runtime.rel(Path(__file__)),'original_infer_code_object_retained':True,'original_GPU_lock_and_fraction_body_retained':True}
    return raw,unc,details
def main(path):
    rt=load(HERE/'gpu_runtime.py','_GPU_recovery_core');r=rt.read(path)
    if r.get('role')=='artificial_original_GPU_checkpoint_probe':return load(HERE/'probe_gpu.py','_GPU_probe_main').worker(path)
    rt.need(r.get('role')=='uniform_GPU_confirmation_attempt','Unregistered GPU worker artifact role')
    request,visible,fixed=rt.formal_request(path)
    executor=load(HERE/'executor_gpu.py','_GPU_recovery_formal_executor')
    return executor.worker_from_validated(request,visible,fixed)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True);main(p.parse_args().request)
