"""Read-only historical meta-bank input for adaptive-router development.

No fitter, extension constructor, native solver, formal25 mask or outcome is
called/read. The historical source workbook is decoded by its frozen canonical
factory, then only each old parent's permitted responses survive sanitization.
No evaluator/SourceView or unmasked source schema is returned or retained.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys, time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/adaptive_revision_20261205/data_inventory'
OLD=ROOT/'outputs/simplified_ablation_20261205'
DEV=ROOT/'outputs/nrmse_revision_20261205/dev_v4'
NINE=('reference_consensus','l2','missforest','extratrees','extratrees_asinh','source_balanced_extratrees','knn','median','overlap_knn')
EXTRA=('Reference-SoftImpute-r18','Reference-SoftImpute-r30')
_RT=None

def configure():
    tmp=OUT/'tmp';tmp.mkdir(parents=True,exist_ok=True)
    for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','XDG_CONFIG_HOME','JOBLIB_TEMP_FOLDER','NUMBA_CACHE_DIR']:os.environ[k]=str(tmp)
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
    for p in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps']:
        if str(p) not in sys.path:sys.path.insert(0,str(p))
configure()
import numpy as np
from threadpoolctl import threadpool_limits

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def array_sha(a):
    a=np.asarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def _read(path,pins):
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT):raise PermissionError('Historical inputs must stay in E workspace')
    pins[rel(p)]=sha(p);return json.loads(p.read_text('utf-8-sig'))
def _load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);configure();return m
def _runtime():
    global _RT
    if _RT is None:
        cr=_load(ROOT/'code/confirmation_20261204/runner.py','_adaptive_historical_canonical_runtime')
        rt=cr.runtime()
        core=_load(ROOT/'code/nrmse_revision_20261205/routing_core.py','_adaptive_readonly_training_core')
        _RT=(cr,rt,core)
    configure();return _RT

def list_tasks():
    p=json.loads((OLD/'protocol.json').read_text('utf-8-sig'))
    if p['task_count']!=15 or p['required_outcomes']!=90:raise ValueError('Expected exact historical15 task registry')
    return [dict(t) for t in p['tasks']]

def _registered(task):
    stem=task if isinstance(task,str) else task['stem']
    selected=[t for t in list_tasks() if t['stem']==stem]
    if len(selected)!=1 or (not isinstance(task,str) and task!=selected[0]):raise ValueError('Exact historical task required; no arbitrary mask')
    return selected[0]

def _decode_meta(directory,pins):
    tree=_read(directory/'trace.json',pins);payload=directory/'arrays.npz'
    if sha(payload)!=tree['array_payload_sha256']:raise ValueError('Saved meta payload commitment differs')
    pins[rel(payload)]=sha(payload);accessed=[]
    with np.load(payload,allow_pickle=False) as z:
        def decode(v):
            if isinstance(v,dict) and 'npz' in v:
                key=v['npz']
                if not key.startswith('trace.metas.'):raise PermissionError('Only trace.metas NPZ members may be decoded')
                a=z[key].copy();accessed.append(key)
                if list(a.shape)!=v['shape'] or str(a.dtype)!=v['dtype'] or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=v['sha256']:raise ValueError('Meta scientific array commitment differs')
                return a
            if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
            if isinstance(v,list):return [decode(x) for x in v]
            return v
        cache={k:tree[k] for k in ['seed','model_input_signature','outer_transforms']}
        cache['metas']=decode(tree['metas'])
        for k in ['availability_policy','availability_fit_ledger']:
            if k in tree:cache[k]=tree[k]
    return cache,accessed

def _sidecars(safe,cache,task,rt,callbacks,pins):
    receipt=_read(DEV/'tasks'/task['stem']/'sidecar_receipt.json',pins)
    if receipt['include_full'] is not False or receipt['candidate_heads']!=list(NINE+EXTRA):raise ValueError('Historical own-meta11 library required')
    views=rt.ser.model._meta_views(safe,cache,callbacks['fold_factory'],callbacks['sanitizer'],callbacks['signature_fn'])
    metas=[];consumed=0
    for view in views:
        old=view['cache'];label=old['name'];q=receipt['view_receipts'][label]
        rp=ROOT/q['record_path'];ap=ROOT/q['array_path']
        expected=DEV/'sidecars'/task['stem']/label
        if rp.resolve()!=expected/'record.json' or ap.resolve()!=expected/'arrays.npz' or sha(rp)!=q['record_sha256'] or sha(ap)!=q['array_sha256']:raise ValueError('Sidecar path/commitment differs')
        d=_read(rp,pins);pins[rel(ap)]=sha(ap);ident=d['identity'];own=view['safe']
        if d['status']!='own_fit_spectral_candidates_committed' or ident['seed']!=task['model_seed'] or ident['fixed_mask_sha256']!=array_sha(own.fixed_mask) or ident['model_input_signature']!=callbacks['signature_fn'](own) or ident['own_transforms']!=own.transforms.to_dict('records') or ident['heads']!=list(EXTRA):raise ValueError('Sidecar own-coordinate/seed identity differs')
        changed=dict(old)
        with np.load(ap,allow_pickle=False) as z:
            if set(z.files)!={f'{kind}_{i}' for kind in ['raw','projected','uncertainty'] for i in range(2)}:raise ValueError('Sidecar array set differs')
            for kind in ['raw','projected','uncertainty']:
                if set(old[kind])!=set(NINE):raise ValueError('Nine-head bank identity differs')
                changed[kind]=dict(old[kind])
                for i,name in enumerate(EXTRA):
                    a=z[f'{kind}_{i}'].copy()
                    if a.shape!=own.fixed_mask.shape or a.dtype!=np.float64 or not np.isfinite(a).all() or array_sha(a)!=d['typed_arrays'][kind][name] or (kind=='uncertainty' and np.any(a<0)):raise ValueError('Spectral typed array invalid')
                    if kind!='uncertainty' and a[own.fixed_mask].tobytes()!=own.data.model_values[own.fixed_mask].tobytes():raise ValueError('Spectral candidate changed known coordinates')
                    changed[kind][name]=a
        metas.append(changed);consumed+=2
    out=dict(cache);out['metas']=metas;out['candidate_head_names']=list(NINE+EXTRA)
    return out,consumed

def load_problem(task,H=11):
    """Return the original core problem enriched with folds/state/provenance.

    Keys X,y,row,field,group,view,contexts,safe are unchanged. event_warm is
    defined by each event's own-view safe.fixed_mask.any(axis=1), not protocol.
    parent_row_warm records the actual inference input availability separately.
    Only H=9/11 is registered. No candidate fits/native calls occur here.
    """
    began=time.perf_counter();task=_registered(task)
    if type(H) is not int or H not in (9,11):raise ValueError('Registered head count is9 or11')
    pins={rel(Path(__file__)):sha(__file__)}
    _read(OLD/'protocol.json',pins)
    complete=_read(DEV/'tasks'/task['stem']/'complete.json',pins)
    if complete['status']!='complete_meta_library_prior_CV' or complete['new_outer_score_calls']!=0 or complete['full_bank_arrays_loaded']!=0:raise ValueError('Complete historical meta-only development receipt required')
    availability=_read(DEV/'tasks'/task['stem']/'availability_receipt.json',pins)
    for name in ['availability_receipt.json','sidecar_receipt.json']:
        p=DEV/'tasks'/task['stem']/name
        if complete['artifact_sha256'][rel(p)]!=sha(p):raise ValueError('Historical task input receipt changed')
    bank=_read(OLD/'banks'/task['stem']/'record.json',pins)
    if bank['status']!='fresh_three_bank_fit_committed' or bank['protocol_sha256']!=sha(OLD/'protocol.json'):raise ValueError('Original bank provenance differs')
    mask=ROOT/task['mask_path'];pins[rel(mask)]=sha(mask)
    if sha(mask)!=task['mask_file_sha256']:raise ValueError('Historical mask file changed')
    with np.load(mask,allow_pickle=False) as z:test=z['test'].copy();fixed=z['train'].copy()
    cr,rt,core=_runtime();configure()
    if core.array_sha(test)!=task['test_array_sha256_typed'] or core.array_sha(fixed)!=task['fixed_array_sha256_typed']:raise ValueError('Historical typed response roles changed')
    with threadpool_limits(limits=1):
        # The frozen source reader reconstructs the shared source workbook.
        # Its evaluator and SourceView are discarded immediately after the
        # exact old-parent K is applied. No formal25 masks/scores are read.
        schema,source_view=cr.source_setup()
        evaluation=rt.f.unit.canonical_split(schema,test,fit_mask=fixed)
        safe=rt.f.unit.canonical_sanitize(evaluation)
        del schema,source_view,evaluation
        callbacks=cr.callbacks(rt);rt.f.guard.assert_sanitized(safe)
        changed=availability['actual_fit_ledger']['new_bank_batches']>0
        directory=(ROOT/'outputs/model_revision_20261203_units/formal/nrmse_revision/development/dev_v4'/task['stem']) if changed else ROOT/bank['bank_path']
        cache,accessed=_decode_meta(directory,pins)
        if cache['seed']!=task['model_seed'] or cache['model_input_signature']!=callbacks['signature_fn'](safe) or cache['outer_transforms']!=safe.transforms.to_dict('records'):raise ValueError('Parent safe/cache own-fit coordinates differ')
        if changed:
            s=availability['serialization']
            if s['status']!='canonical_roundtrip_exact' or rt.ser.pooled._cache_signature(cache)!=s['canonical_typed_hash'] or rt.ser.base.trace_signature(cache)!=s['semantic_signature']:raise ValueError('Upgraded country meta serialization commitment differs')
        else:
            for p in [directory/'trace.json',directory/'arrays.npz']:
                if bank['artifact_sha256'].get(rel(p))!=sha(p):raise ValueError('Original saved meta source drift')
        if len(cache['metas'])!=2 or [m['name'] for m in cache['metas']]!=['pattern_matched','source_family']:raise ValueError('Exactly the two original view slots required')
        rt.ser.model._meta_views(safe,cache,callbacks['fold_factory'],callbacks['sanitizer'],callbacks['signature_fn'])
        consumed=0
        if H==11:cache,consumed=_sidecars(safe,cache,task,rt,callbacks,pins)
        else:cache=dict(cache);cache['candidate_head_names']=list(NINE)
        problem=core.make_training_problem(safe,cache,model_module=rt.ser.model,head_names=cache['candidate_head_names'],**callbacks)
    configure()
    folds=core.row_folds(task['stem'],problem['n_rows'])
    row_warm=np.stack([c['view']['safe'].fixed_mask.any(axis=1) for c in problem['contexts']])
    event_warm=row_warm[problem['view'],problem['row']]
    if not np.all(safe.fixed_mask[problem['row'],problem['field']]) or not np.isfinite(problem['y']).all():raise AssertionError('Routing target escaped historical permitted responses')
    problem.update(cache=cache,callbacks=callbacks,model_module=rt.ser.model,core_module=core,
        task=dict(task),folds=folds,row_warm_by_view=row_warm,event_warm=event_warm,event_cold=~event_warm,
        parent_row_warm=safe.fixed_mask.any(axis=1),inference_availability_backoff=bool((~safe.fixed_mask.any(axis=1)).any()))
    audit={'status':'loaded_historical_meta_problem_no_new_fit','stem':task['stem'],'H':H,'views':problem['views'],'shape':list(problem['X'].shape),
        'events':len(problem['y']),'warm_events':int(event_warm.sum()),'cold_events':int((~event_warm).sum()),'row_folds_sha256':array_sha(folds),
        'source_workbook_decoded_by_frozen_factory':True,'response_labels_exposed_to_optimizer':'only exact historical parent fixed cells; no unmasked evaluator or SourceView retained',
        'formal25_masks_or_outcome_files_read':0,'outer_score_files_read':0,'full_bank_NPZ_members_decoded':0,'meta_NPZ_member_count':len(accessed),
        'meta_NPZ_members_decoded':accessed,'country_upgraded_meta_reused':changed,'reference_candidates_consumed':consumed,
        'new_reference_fits':0,'new_original_bank_fits':0,'native_projection_or_solver_calls':0,'source_sha256':pins,'seconds':time.perf_counter()-began}
    problem['audit']=audit
    return problem

def audit(problem):return dict(problem['audit'])
def pins(problem):return dict(problem['audit']['source_sha256'])
def inventory():
    rows=[]
    for task in list_tasks():
        p=DEV/'tasks'/task['stem']/'availability_receipt.json';d=json.loads(p.read_text('utf-8-sig'))
        rows.append({'stem':task['stem'],'protocol':task['protocol'],'model_seed':task['model_seed'],
          'availability_receipt':rel(p),'availability_receipt_sha256':sha(p),'upgraded_meta':d['actual_fit_ledger']['new_bank_batches']>0,
          'bank_path':str((ROOT/'outputs/model_revision_20261203_units/formal/nrmse_revision/development/dev_v4'/task['stem']) if d['actual_fit_ledger']['new_bank_batches'] else (ROOT/json.loads((OLD/'banks'/task['stem']/'record.json').read_text())['bank_path'])).replace('\\','/'),
          'sidecar_root':rel(DEV/'sidecars'/task['stem'])})
    return {'status':'historical15_input_inventory_only','tasks':rows,'task_count':len(rows),'upgraded_country_tasks':sum(r['upgraded_meta'] for r in rows),'heads_menu':[9,11],'new_fits':0,'formal25_artifacts_read':0}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',action='store_true');p.add_argument('--task');p.add_argument('--heads',type=int,default=11);a=p.parse_args()
    d=inventory() if a.inventory else audit(load_problem(a.task,a.heads))
    target=OUT/('inventory.json' if a.inventory else a.task+f'_H{a.heads}_load.json')
    with target.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in d.items() if k not in ['source_sha256','meta_NPZ_members_decoded','tasks']}))
