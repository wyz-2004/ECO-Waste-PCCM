"""New canonical-visible worker; the old fixed-output CLI is never executed."""
from pathlib import Path
import argparse,importlib.util,os,random,subprocess,sys,time
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_unit_tab_worker_runtime',HERE/'neural_runtime.py');rt=importlib.util.module_from_spec(spec);sys.modules[spec.name]=rt;spec.loader.exec_module(rt)
OLD=rt.ROOT/'code/recent_models_20261202/run_tabimpute_official.py';OLD_SHA='c38e3078ab19d625f5233ac0139c4dad1153d8de22d605ea0d77691448a6287e'
REPO=rt.TOOLS/'tabimpute_official';WEIGHTS=rt.TOOLS/'tabimpute_weights/tabimpute_001.ckpt'

def backend():
    """Called only after request verification, never during metadata preparation."""
    sys.path[:0]=[str(rt.TOOLS/'tabimpute_pydeps'),str(REPO/'mcpfn/src')]
    import numpy as np
    import torch
    from tabimpute.interface import ImputePFN
    from tabimpute.prepreocess import RandomColumnPermutation,RandomRowColumnPermutation,RandomRowPermutation
    namespace={'torch':torch};rt.load_exact_functions(OLD,OLD_SHA,{'install_gqa_compatibility'},namespace)
    return np,torch,ImputePFN,(RandomRowColumnPermutation,RandomRowPermutation,RandomColumnPermutation),namespace['install_gqa_compatibility']

def infer(request,visible):
    b=request['authority']['implementation_budget']
    if subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()!=b['official_commit']:raise RuntimeError('Official TabImpute checkout differs')
    metadata=rt.read(WEIGHTS.parent/'official_metadata.json')
    if metadata['revision']!=b['hf_revision'] or metadata['file']['lfs']['oid']!=b['checkpoint_sha256'] or rt.sha(WEIGHTS)!=b['checkpoint_sha256']:raise RuntimeError('Only the pinned public TabImpute weights are allowed')
    np,torch,ImputePFN,preclasses,compatibility=backend();device=rt.device_for(torch,request['device']);cuda=device.startswith('cuda')
    with rt.gpu_lock(cuda,'TabImpute'):
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        if cuda:
            torch.cuda.set_per_process_memory_fraction(.20,0);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        bridge=compatibility();rc,r,c=preclasses
        preprocessors=[rc(),rc(),r(),c()]
        cfg={k:b[k] for k in ['nhead','entry_wise_features','prediction_stat','max_num_rows','max_num_cols','max_num_chunks']}
        # Construction consumes RNG; original protocol resets immediately before
        # each input's inference, after construction and compatibility testing.
        started=time.perf_counter();model=ImputePFN(device=device,checkpoint_path=str(WEIGHTS),preprocessors=preprocessors,**cfg)
        random.seed(request['seed']);np.random.seed(request['seed']);torch.manual_seed(request['seed'])
        if cuda:torch.cuda.manual_seed_all(request['seed'])
        with torch.no_grad():raw=model.impute(visible.copy())
        if cuda:torch.cuda.synchronize()
        unc=np.ones_like(raw,dtype=float)
        return raw,unc,{'official_commit':b['official_commit'],'checkpoint_sha256':b['checkpoint_sha256'],'hf_revision':b['hf_revision'],
            'implementation_budget':b,'new_city_inference_calls':1,'new_EM_model_fits':0,'public_pretrained_weights_reused':True,
            'uncertainty':'Constant one normalized-unit interface proxy; uncalibrated, no posterior or interval claim',
            'seed_reset_after_model_construction':True,'GQA_compatibility':bridge,'device':device,'torch':torch.__version__,
            'numpy':np.__version__,'worker_python':sys.version,'inference_seconds':time.perf_counter()-started,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated() if cuda else 0}

def main(path):
    os.environ.update(rt.runtime_environment());request,visible,_=rt.validate_request(path)
    if request['method']!='TabImpute (2025)':raise PermissionError('Wrong official worker')
    raw,unc,details=infer(request,visible);return rt.finish(request,raw,unc,details)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True);args=p.parse_args();main(args.request)
