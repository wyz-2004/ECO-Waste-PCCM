"""New-formal producer: normalize original3 BEFORE a new Coverage commitment.

This is not the old-study recovery decoder and never rewrites an existing H0.
Only pinned logger numpy.str_ values may become JSON strings. Every other lossy
type conversion is rejected; all scientific array dtype/shape/bytes stay exact.
"""
from pathlib import Path
import hashlib,importlib.util,json,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
PROOF=ROOT/'outputs/model_revision_20261203_units/formal/serialization_preflight.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
PROVIDER=HERE/'development_runner.py';PROVIDER_SHA='14c4b8463ad8fc89f944ea0e5c453755b29e7b2a4941e62af166f5b3475fb30c'
if sha(PROVIDER)!=PROVIDER_SHA:raise RuntimeError('Frozen protocol provider changed')
base=load(PROVIDER,'_formal_serialization_readonly_provider');np=base.np
COVERAGE=ROOT/'code/model_revision_20261203_coverage/model.py';COVERAGE_SHA='1c7d5804b5614388162a3a6165407392ef15a83ce291eb11e8e4cc838f498c82'
if sha(COVERAGE)!=COVERAGE_SHA:raise RuntimeError('Frozen Coverage source changed')
coverage=load(COVERAGE,'_formal_normalized_coverage_library');model=coverage._model();pooled=coverage._pooled()
NEEDS5={'coverage_typed_consensus','coverage_stable_bagged_consensus','role_shared_consensus','role_granularity_stable_consensus','transported_coverage_consensus','redescending_consensus'}
STAGES={'inner_group_gate','outer_stack'}
def source_hashes():
    pins=coverage.source_hashes();pins.update({str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [Path(__file__),PROVIDER,HERE/'protocol.py',HERE/'codec.py']});return pins
def contract():
    if not PROOF.is_file():raise PermissionError('Actual frozen-library invented serialization preflight required')
    proof=json.loads(PROOF.read_text('utf-8-sig'))
    if proof['status']!='passed' or not all(c['passed'] for c in proof['checks']) or proof['source_sha256'].get(str(Path(__file__).relative_to(ROOT)).replace('\\','/'))!=sha(__file__):raise PermissionError('Current serialization IO certificate required')
    for p,h in proof['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Serialization proof source changed')
    if sha(ROOT/proof['script'])!=proof['script_sha256']:raise RuntimeError('Serialization test certificate script changed')
    return {'status':'certified','arrays_unchanged':True,'saved_cache_revalidated':True,'source_sha256':source_hashes()|{str(PROOF.relative_to(ROOT)).replace('\\','/'):sha(PROOF),proof['script']:proof['script_sha256']},
      'scope':'Engineering IO and failclosed checks with artificial fitted banks; not scientific performance or actual formal fits.'}
def _allowed_group(path,parent):
    if not path or path[-1]!='group' or not isinstance(parent,dict) or parent.get('stage') not in STAGES:return False
    q=path[:-1]
    if q[0]=='full':tail=q[1:]
    elif len(q)>1 and q[0] in ('metas','coverage_metas') and isinstance(q[1],int):
        if q[1] not in (range(2) if q[0]=='metas' else range(5)):return False
        tail=q[2:]
    else:return False
    return len(tail)==3 and tail[:2] in [('metadata','core_selection'),('core_trace','l2_selection')] and isinstance(tail[2],int)
def _compare(before,after,path=(),parent=None,stats=None):
    if stats is None:stats={'arrays':0,'log_strings_normalized':[]}
    if isinstance(before,np.ndarray):
        if not isinstance(after,np.ndarray) or before.dtype!=after.dtype or before.shape!=after.shape or before.tobytes()!=after.tobytes():raise RuntimeError('Scientific array dtype/shape/bytes changed at '+str(path))
        stats['arrays']+=1
    elif isinstance(before,dict):
        if type(after) is not dict or list(before)!=list(after) or any(type(k) is not str for k in before):raise RuntimeError('Dictionary key/type/order changed')
        for k in before:_compare(before[k],after[k],path+(k,),before,stats)
    elif isinstance(before,(list,tuple)):
        if type(before)!=type(after) or len(before)!=len(after):raise RuntimeError('Sequence type/order changed; no generic tuple conversion')
        for i,(x,y) in enumerate(zip(before,after)):_compare(x,y,path+(i,),before,stats)
    elif type(before)!=type(after):
        if type(before) is not np.str_ or type(after) is not str or str(before)!=after or not _allowed_group(path,parent):raise RuntimeError('Nonwhitelisted metadata type conversion at '+str(path))
        stats['log_strings_normalized'].append(list(path))
    elif before!=after and not (isinstance(before,float) and np.isnan(before) and np.isnan(after)):raise RuntimeError('Scalar value changed')
    return stats
def canonical_roundtrip(cache,directory):
    directory=Path(directory).resolve();allowed=ROOT/'outputs/model_revision_20261203_units/formal'
    if not directory.is_relative_to(allowed):raise PermissionError('New-formal IO boundary only; old unit cache cannot be overwritten')
    if directory.exists() and any(directory.iterdir()):raise RuntimeError('Existing serialization attempt requires explicit review; no quiet refit/overwrite')
    before=base.trace_signature(cache);typed_before=pooled._cache_signature(cache)
    rng=np.random.get_state();base.suite_core.save_trace(directory,cache);loaded=base.load_trace(directory)
    stats=_compare(cache,loaded)
    if base.trace_signature(cache)!=before or base.trace_signature(loaded)!=before or pooled._cache_signature(cache)!=typed_before:raise RuntimeError('Roundtrip mutated source or numerical/semantic state')
    current=np.random.get_state()
    if rng[0]!=current[0] or not np.array_equal(rng[1],current[1]) or rng[2:]!=current[2:]:raise RuntimeError('Serialization consumed NumPy RNG')
    return loaded,{'status':'canonical_roundtrip_exact','semantic_signature':before,'source_typed_hash':typed_before,'canonical_typed_hash':pooled._cache_signature(loaded),
      'scientific_arrays_checked':stats['arrays'],'allowed_group_types_normalized':stats['log_strings_normalized'],'arrays_dtype_shape_bytes_unchanged':True,'source_cache_unchanged':True,'rng_unchanged':True}
def validate_saved_cache(safe,cache,callbacks,needs5):
    kwargs=callbacks
    if kwargs.get('projection') is not None or not callable(kwargs.get('fold_factory')) or not callable(kwargs.get('sanitizer')) or not callable(kwargs.get('signature_fn')):raise ValueError('Explicit canonical callbacks and City default projection required')
    factory,sanitize,signature=kwargs['fold_factory'],kwargs['sanitizer'],kwargs['signature_fn']
    if cache['model_input_signature']!=signature(safe) or cache['outer_transforms']!=safe.transforms.to_dict('records') or len(cache['metas'])!=2:raise RuntimeError('Saved original3 bank input/units mismatch')
    if needs5:
        views,original,_,eligible=coverage._views(safe,cache,**kwargs)
        if len(views)!=(5 if eligible.any() else 0):raise RuntimeError('Coverage validation ledger differs')
    else:original=cache
    model._meta_views(safe,original,factory,sanitize,signature)
    return {'status':'saved_cache_revalidated','needs_Coverage5':bool(needs5),'parent_H0_matches':not needs5 or pooled._cache_signature(original)==cache['coverage_definition']['old_cache_signature']}

def _callback_contract(callbacks):
    factory,sanitize,signature=(callbacks.get(k) for k in ['fold_factory','sanitizer','signature_fn'])
    if callbacks.get('projection') is not None or not all(callable(x) for x in [factory,sanitize,signature]):raise ValueError('Explicit canonical callbacks and City default projection required')
    if factory.__name__!='canonical_split' or sanitize.__name__!='canonical_sanitize' or factory.__globals__ is not sanitize.__globals__ or Path(factory.__globals__['__file__']).resolve()!=HERE/'protocol.py':raise ValueError('One canonical protocol registry must own both callbacks')
    if signature.__name__!='view_signature' or Path(signature.__globals__['__file__']).resolve()!=ROOT/'code/model_revision_20261203/protocol_guard.py':raise ValueError('Frozen strict guard signature required')
def predict_selected(safe,seed,*,operator_source,operator_fixed_kwargs,callbacks,workdir):
    contract();base.guard.assert_sanitized(safe)
    candidate=operator_fixed_kwargs.get('candidate','semantic_global_minimax')
    if candidate not in base.IDS or candidate=='reference_consensus':raise ValueError('Unique registered selected ID required')
    expected=ROOT/'code'/base.MODULES[base.ENTRY[candidate]]
    if Path(operator_source).resolve()!=expected.resolve() or operator_fixed_kwargs!=({} if candidate=='semantic_global_minimax' else {'candidate':candidate}):raise ValueError('Frozen selected source/kwargs differ')
    _callback_contract(callbacks)
    before=callbacks['signature_fn'](safe);directory=Path(workdir).resolve()
    if not directory.is_relative_to(ROOT/'outputs/model_revision_20261203_units/formal') or (directory.exists() and any(directory.iterdir())):raise PermissionError('Fresh new-formal serialization workdir required before fitting')
    original=model.fit_cache(safe,seed,**callbacks)
    original,first=canonical_roundtrip(original,directory/'original3')
    needs5=candidate in NEEDS5
    if needs5:
        cache=coverage.extend_cache(safe,original,seed,**callbacks);cache,second=canonical_roundtrip(cache,directory/'complete')
    else:cache=original;second={'status':'original3_is_complete_no_augmentation','additional_trace_written':False}
    validation=validate_saved_cache(safe,cache,callbacks,needs5)
    cache_before=pooled._cache_signature(cache)
    selected=load(expected,'_formal_normalized_selected_operator')
    raw,unc,logs,trace=(selected.apply_cached(safe,cache,**callbacks) if candidate=='semantic_global_minimax' else selected.apply_cached(safe,cache,candidate=candidate,**callbacks))
    if callbacks['signature_fn'](safe)!=before or pooled._cache_signature(cache)!=cache_before:raise RuntimeError('Formal producer changed safe input or fitted cache')
    return raw,unc,logs,{'operator':trace,'fitted_cache':cache,'serialization_receipt':{'original3':first,'complete':second,'validation':validation,'retained_staging_cache_count':2 if needs5 else 1,
      'final_formal_state_two_readbacks_required':True,'original3_roundtrip_precedes_new_H0':True,'old_H0_rewritten':False},
      'fresh_original_bank_batches':3,'fresh_Coverage_bank_batches':len(cache.get('coverage_metas',[])),'source_sha256':source_hashes()}
