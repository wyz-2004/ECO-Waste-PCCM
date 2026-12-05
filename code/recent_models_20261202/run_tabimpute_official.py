"""Official frozen TabImpute inference; inputs contain no held-out ground truth."""
from pathlib import Path
import os,sys,json,hashlib,time,argparse,random,subprocess,importlib.metadata,traceback
ROOT=Path(__file__).resolve().parents[2]
TOOLS=ROOT/'tools/recent_models_20261202'
OUT=ROOT/'outputs/recent_models_20261202/tabimpute'
for d in ['tmp','raw','resource_probes']:(OUT/d).mkdir(parents=True,exist_ok=True)
for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER','TORCH_HOME','HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TABPFN_MODEL_CACHE_DIR','TABPFN_STATE_DIR','CUDA_CACHE_PATH','TRITON_CACHE_DIR','PYTORCH_KERNEL_CACHE_PATH','NUMBA_CACHE_DIR']:
    os.environ[k]=str(OUT/'tmp'/k.lower());Path(os.environ[k]).mkdir(parents=True,exist_ok=True)
os.environ['TABPFN_DISABLE_TELEMETRY']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['DO_NOT_TRACK']='1'
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(TOOLS/'tabimpute_pydeps'),str(TOOLS/'tabimpute_official/mcpfn/src')]
import numpy as np
import torch
from tabimpute.interface import ImputePFN


def install_gqa_compatibility():
    """PyTorch documented GQA expansion for torch 2.4's pre-enable_gqa API.

    The upstream model requires enable_gqa despite declaring torch>=2.2.
    This changes only the SDPA API bridge, not model weights or attention.
    https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
    """
    original=torch.nn.functional.scaled_dot_product_attention
    try:
        q=torch.zeros(1,2,2,4)
        original(q,q,q,enable_gqa=True)
        return dict(required=False)
    except TypeError as error:
        assert 'enable_gqa' in str(error)
    def sdpa_compat(query,key,value,*args,enable_gqa=False,**kwargs):
        if enable_gqa:
            assert query.size(-3)%key.size(-3)==0 and query.size(-3)%value.size(-3)==0
            key=key.repeat_interleave(query.size(-3)//key.size(-3),dim=-3)
            value=value.repeat_interleave(query.size(-3)//value.size(-3),dim=-3)
        return original(query,key,value,*args,**kwargs)
    gen=torch.Generator().manual_seed(315)
    q=torch.randn(2,4,7,8,generator=gen,dtype=torch.float64)
    k=torch.randn(2,2,5,8,generator=gen,dtype=torch.float64)
    v=torch.randn(2,2,5,6,generator=gen,dtype=torch.float64)
    actual=sdpa_compat(q,k,v,enable_gqa=True)
    expanded_k=k.repeat_interleave(2,dim=-3);expanded_v=v.repeat_interleave(2,dim=-3)
    expected=torch.softmax(q@expanded_k.transpose(-2,-1)/(8**.5),dim=-1)@expanded_v
    delta=float((actual-expected).abs().max());assert delta<1e-12
    torch.nn.functional.scaled_dot_product_attention=sdpa_compat
    return dict(required=True,bridge='documented repeat_interleave K/V head expansion',
                grouped_attention_float64_max_delta=delta,official_source_modified=False)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,data):p.write_text(json.dumps(data,indent=2),encoding='utf8')


def main(args):
    global OUT
    if args.suite=='ranking':
        OUT=ROOT/'outputs/recent_models_20261202/tabimpute_ranking'
        for d in ['tmp','raw','resource_probes']:(OUT/d).mkdir(parents=True,exist_ok=True)
    lock=TOOLS/'gpu.lock';token=dict(owner='TabImpute',pid=os.getpid(),started=time.time())
    # Never touch another agent's lock, models, processes or environment.
    with lock.open('x',encoding='utf8') as f:json.dump(token,f)
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        compatibility=install_gqa_compatibility()
        assert torch.cuda.is_available()
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction,0)
        weights=TOOLS/'tabimpute_weights/tabimpute_001.ckpt'
        hf=json.loads((weights.parent/'official_metadata.json').read_text(encoding='utf-8-sig'))
        assert sha(weights)==hf['file']['lfs']['oid']
        commit=subprocess.check_output(['git','-C',str(TOOLS/'tabimpute_official'),'rev-parse','HEAD'],text=True).strip()
        cfg=dict(device='cuda',checkpoint_path=str(weights),nhead=2,entry_wise_features=True,
                 prediction_stat='median',max_num_rows=args.rows or None,max_num_cols=args.cols or None,
                 max_num_chunks=args.chunks or None)
        pre=None
        if args.ensemble=='paper':
            from tabimpute.prepreocess import RandomColumnPermutation,RandomRowColumnPermutation,RandomRowPermutation
            pre=[RandomRowColumnPermutation(),RandomRowColumnPermutation(),RandomRowPermutation(),RandomColumnPermutation()]
        start=time.perf_counter();model=ImputePFN(**cfg,preprocessors=pre)
        print('OFFICIAL MODEL LOADED '+str(sum(p.numel() for p in model.model.parameters()))+' parameters',flush=True)
        observed_progress={'key':None,'chunks_completed':0}
        native_chunk=model._get_imputation_chunk
        def monitored_chunk(*positional,**keywords):
            result=native_chunk(*positional,**keywords)
            observed_progress['chunks_completed']+=1
            observed_progress['updated_unix']=time.time()
            if observed_progress['chunks_completed']%5==0:
                dump(OUT/'progress.json',observed_progress)
            return result
        model._get_imputation_chunk=monitored_chunk
        if args.smoke:
            x=np.array([[1.,2.,np.nan],[2.,np.nan,6.],[3.,6.,9.]])
            with torch.no_grad():prediction=model.impute(x.copy())
            assert np.isfinite(prediction).all()
            dump(OUT/'resource_probes/official_smoke.json',dict(status='passed',model_parameters=sum(p.numel() for p in model.model.parameters()),
                  elapsed_seconds=time.perf_counter()-start,prediction=prediction.tolist(),official_commit=commit,checkpoint_sha256=sha(weights),compatibility=compatibility))
            print('SMOKE PASSED',flush=True);return
        selected=sorted((OUT/'inputs').glob('*.npy')) if args.all else [OUT/'inputs'/f'{args.protocol}_{args.seed}.npy']
        for ip in selected:
            key=ip.stem;seed=int(key.rsplit('_',1)[1]);random.seed(seed+17);np.random.seed(seed+17);torch.manual_seed(seed+17);torch.cuda.manual_seed_all(seed+17)
            target=(OUT/'resource_probes' if args.probe else OUT/'raw')/key
            if args.probe:target=target.with_name(key+f'_r{args.rows}_c{args.cols}_k{args.chunks}_{args.ensemble}')
            matrix=np.load(ip);assert matrix.shape==(262,231)
            config=dict(**{k:v for k,v in cfg.items() if k!='checkpoint_path'},ensemble=args.ensemble,
                        checkpoint_sha256=sha(weights),official_commit=commit,hf_revision=hf['revision'],
                        precision='official entrywise bfloat16',memory_fraction=args.memory_fraction,compatibility=compatibility)
            if target.with_suffix('.json').exists() and target.with_suffix('.npy').exists():
                saved=json.loads(target.with_suffix('.json').read_text())
                if saved.get('status')=='complete' and saved.get('config')==config and saved.get('input_sha256')==sha(ip) and saved.get('prediction_sha256')==sha(target.with_suffix('.npy')):
                    print(f'SKIP verified {key}',flush=True);continue
            observed_progress.update(key=key,chunks_completed=0,started_unix=time.time(),config=config)
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();free,total=torch.cuda.mem_get_info()
            before=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
            started=time.perf_counter()
            try:
                with torch.no_grad():prediction=model.impute(matrix.copy())
                torch.cuda.synchronize()
                assert prediction.shape==matrix.shape and np.isfinite(prediction).all()
                # Observed values are restored by the common projection at scoring.
                np.save(target.with_suffix('.npy'),prediction)
                rec=dict(status='complete',input_sha256=sha(ip),prediction_sha256=sha(target.with_suffix('.npy')),
                         key=key,model_seed=seed+17,config=config,inference_seconds=time.perf_counter()-started,
                         cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         cuda_free_before=free,cuda_total=total,nvidia_smi_before=before,
                         runtime=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
                                      tabpfn=importlib.metadata.version('tabpfn')),input_only_visible_values=True)
                dump(target.with_suffix('.json'),rec)
                print(f'DONE {key} {rec["inference_seconds"]:.2f}s peak={rec["cuda_peak_allocated_bytes"]/2**30:.2f}GiB',flush=True)
            except BaseException as error:
                rec=dict(status='resource_failure' if isinstance(error,torch.cuda.OutOfMemoryError) else 'failed',
                         error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),config=config,
                         input_sha256=sha(ip),elapsed_seconds=time.perf_counter()-started,
                         cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
                dump(target.with_suffix('.json'),rec);print(json.dumps(rec),flush=True);raise
    finally:
        if lock.exists() and json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',default='legacy_cells');parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--suite',choices=['city','ranking'],default='city')
    parser.add_argument('--rows',type=int,default=0);parser.add_argument('--cols',type=int,default=0);parser.add_argument('--chunks',type=int,default=0)
    parser.add_argument('--memory-fraction',type=float,default=.20);parser.add_argument('--ensemble',choices=['none','paper'],default='none')
    parser.add_argument('--probe',action='store_true');parser.add_argument('--all',action='store_true');parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())
