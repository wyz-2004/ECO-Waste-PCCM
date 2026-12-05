"""Optional faithful SoftImpute candidates, saved separately from nine-head banks.

Development fits only the two permitted meta views. Formal production can also
extend the full permitted-data bank. No outer response is used for fitting.
"""
from pathlib import Path
import importlib.util,sys,json,hashlib,time,os
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/nrmse_revision_20261205'
for p in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps']:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import numpy as np
from threadpoolctl import threadpool_limits
EXTRA=('Reference-SoftImpute-r18','Reference-SoftImpute-r30')
ORIGINAL=('reference_consensus','l2','missforest','extratrees','extratrees_asinh','source_balanced_extratrees','knn','median','overlap_knn')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def array_sha(a):
    a=np.asarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def save(p,d):
    p=Path(p).resolve()
    if not p.is_relative_to(OUT):raise PermissionError('Extension outputs only in new study')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False,default=default);f.write('\n');f.flush();os.fsync(f.fileno())
_STD=None
def standard():
    global _STD
    if _STD is None:
        p=ROOT/'code/comparator_validity_20261204/standard_adapters.py'
        if sha(p)!='1f8528240ab3190e28fd824603075e7083041bc51a17dd2127299360370faaac':raise RuntimeError('Reference adapter changed')
        s=importlib.util.spec_from_file_location('_nrmse_faithful_spectral',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);_STD=m
    return _STD
def external_spectral():
    name='_nrmse_external_spectral_candidates'
    if name not in sys.modules:
        p=Path(__file__).resolve().parent/'external_spectral.py'
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
    return sys.modules[name]
def source_hashes():return standard().source_hashes()|external_spectral().source_hashes()|{rel(Path(__file__)):sha(__file__)}
def _view(safe,seed,folder,model,callbacks):
    signature=callbacks['signature_fn'];custom=callbacks.get('projection') is not None
    if custom:external_spectral().validate_input(safe,callbacks)
    else:model.guard.assert_sanitized(safe)
    before=signature(safe)
    identity={'model_input_signature':before,'seed':int(seed),'fixed_mask_sha256':array_sha(safe.fixed_mask),'own_transforms':safe.transforms.to_dict('records'),'heads':list(EXTRA),'source_sha256':source_hashes()}
    folder=Path(folder).resolve()
    if not folder.is_relative_to(OUT):raise PermissionError('Extension path escaped study')
    receipt=folder/'record.json';payload=folder/'arrays.npz'
    if receipt.exists():
        d=json.loads(receipt.read_text('utf-8-sig'))
        if d.get('status')!='own_fit_spectral_candidates_committed' or d.get('identity')!=identity or sha(payload)!=d['array_payload_sha256']:raise RuntimeError('Spectral sidecar identity changed')
        with np.load(payload,allow_pickle=False) as z:
            if set(z.files)!={f'{kind}_{i}' for kind in ['raw','projected','uncertainty'] for i in range(2)}:raise RuntimeError('Spectral sidecar keys differ')
            data={kind:{name:z[f'{kind}_{i}'].copy() for i,name in enumerate(EXTRA)} for kind in ['raw','projected','uncertainty']}
        for kind in data:
            for name,a in data[kind].items():
                if a.shape!=safe.fixed_mask.shape or not np.isfinite(a).all() or array_sha(a)!=d['typed_arrays'][kind][name] or (kind=='uncertainty' and np.any(a<0)):raise RuntimeError('Spectral array commitment differs')
        return data,d,False
    if folder.exists() and any(folder.iterdir()):raise RuntimeError('Incomplete extension retained; no automatic refit')
    folder.mkdir(parents=True,exist_ok=True);save(folder/'started.json',identity)
    data={kind:{} for kind in ['raw','projected','uncertainty']};details={};started=time.perf_counter()
    project=callbacks.get('projection') or model.common.fixed_projection
    for name in EXTRA:
        with threadpool_limits(limits=1):
            raw,unc,meta=(external_spectral().predict(safe,name,int(seed),callbacks) if custom else standard().predict(safe,name,int(seed)))
            projected=model._call(project,safe,raw)
        projected[safe.fixed_mask]=safe.data.model_values[safe.fixed_mask]
        for kind,a in [('raw',raw),('projected',projected),('uncertainty',unc)]:
            if a.shape!=safe.fixed_mask.shape or not np.isfinite(a).all() or (kind=='uncertainty' and np.any(a<0)):raise ArithmeticError('Spectral candidate invalid')
            data[kind][name]=a
        if raw[safe.fixed_mask].tobytes()!=safe.data.model_values[safe.fixed_mask].tobytes() or projected[safe.fixed_mask].tobytes()!=safe.data.model_values[safe.fixed_mask].tobytes():raise ArithmeticError('Spectral fit changed known values')
        details[name]=meta
    if signature(safe)!=before:raise RuntimeError('Spectral fitting changed its safe input')
    np.savez_compressed(payload,**{f'{kind}_{i}':data[kind][name] for kind in data for i,name in enumerate(EXTRA)})
    d={'status':'own_fit_spectral_candidates_committed','identity':identity,'array_payload_sha256':sha(payload),'typed_arrays':{k:{n:array_sha(a) for n,a in v.items()} for k,v in data.items()},'implementations':details,'fit_and_native_seconds':time.perf_counter()-started,'new_reference_method_calls':2,'outer_labels_accessed':False,'original_nine_bank_modified':False}
    save(receipt,d);return data,d,True
def extend_cache(safe,cache,seed,*,model_module,callbacks,include_full=False,workdir):
    model=model_module;signature=callbacks['signature_fn']
    if cache['seed']!=int(seed) or cache['model_input_signature']!=signature(safe):raise RuntimeError('Base library identity differs')
    if cache.get('candidate_head_names') not in [None,list(ORIGINAL)]:raise RuntimeError('Library already extended or has undeclared heads')
    views=model._meta_views(safe,cache,callbacks['fold_factory'],callbacks['sanitizer'],signature)
    selected=[(v['cache']['name'],v['safe'],v['cache']) for v in views]
    if include_full:
        if 'full' not in cache:raise ValueError('Formal full library missing')
        selected=[('full',safe,cache['full'])]+selected
    all_receipts={};new_banks={}
    for label,own,bank in selected:
        if any(set(bank[k])!=set(ORIGINAL) for k in ['raw','projected','uncertainty']):raise RuntimeError('Original nine-library differs')
        original_hash={kind:{n:array_sha(a) for n,a in bank[kind].items()} for kind in ['raw','projected','uncertainty']}
        data,receipt,fresh=_view(own,seed,Path(workdir)/label,model,callbacks)
        updated=dict(bank)
        for kind in ['raw','projected','uncertainty']:
            updated[kind]=dict(bank[kind])|data[kind]
            if any(array_sha(bank[kind][n])!=h for n,h in original_hash[kind].items()):raise RuntimeError('Original nine arrays changed')
        new_banks[label]=updated;all_receipts[label]={'record_path':rel(Path(workdir)/label/'record.json'),'record_sha256':sha(Path(workdir)/label/'record.json'),'array_path':rel(Path(workdir)/label/'arrays.npz'),'array_sha256':sha(Path(workdir)/label/'arrays.npz'),'new_reference_method_calls':receipt['new_reference_method_calls'] if fresh else 0,'reference_candidates_consumed':2,'sidecar_reused':not fresh,'original_fit_and_native_seconds':receipt['fit_and_native_seconds']}
    extended=dict(cache);extended['metas']=[new_banks[v['cache']['name']] for v in views]
    if include_full:extended['full']=new_banks['full']
    extended['candidate_head_names']=list(ORIGINAL+EXTRA)
    receipt={'candidate_heads':list(ORIGINAL+EXTRA),'include_full':bool(include_full),'view_receipts':all_receipts,'new_reference_method_calls':sum(r['new_reference_method_calls'] for r in all_receipts.values()),'reference_candidates_consumed':2*len(selected),'original_nine_arrays_unchanged':True,'new_outer_evaluations':0,'source_sha256':source_hashes()}
    extended['candidate_extension_receipts']=receipt
    return extended,receipt
