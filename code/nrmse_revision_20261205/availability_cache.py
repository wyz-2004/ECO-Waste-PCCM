"""Build or upgrade a three-bank library with the Boolean availability policy.

The same frozen candidate generator fits each bank. Replacing a saved meta
bank creates a new cache and a separately counted fit, never an old-file edit.
"""
from pathlib import Path
import sys,time,hashlib
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
from availability_masks import np,validation_masks,array_sha
from threadpoolctl import threadpool_limits
def masks_for(safe,seed,model):return validation_masks(safe,seed,model.validation.validation_masks(safe,seed))
def _meta(parent,name,mask,seed,model,callbacks,validate):
    factory=callbacks['fold_factory'];sanitize=callbacks['sanitizer'];signature=callbacks['signature_fn'];apply=callbacks.get('projection') or model.common.fixed_projection
    if mask.dtype!=bool or mask.shape!=parent.fixed_mask.shape or np.any(mask&~parent.fixed_mask):raise ValueError('Availability meta target is not permitted')
    known=parent.fixed_mask&~mask;e=factory(parent.schema,parent.test_mask,fit_mask=known);safe=sanitize(e);validate(safe)
    if not np.array_equal(safe.fixed_mask,known) or not safe.transforms.equals(e.transforms):raise RuntimeError('Availability sanitizer changed fitting roles/coordinates')
    before=signature(safe);start=time.perf_counter();print('AVAILABILITY_META_START '+name+' labels='+str(mask.sum()),flush=True)
    with threadpool_limits(limits=1):heads=model._heads(safe,int(seed),apply,factory)
    if signature(safe)!=before:raise RuntimeError('Availability generator changed sanitized input')
    result={'name':name,'validation':mask.copy(),'fit_mask':known.copy(),'transforms':e.transforms.to_dict('records'),'model_input_signature':before,**heads}
    receipt={'name':name,'validation_sha256':array_sha(mask),'fit_mask_sha256':array_sha(known),'validation_target_events':int(mask.sum()),'validation_rows':int(mask.any(axis=1).sum()),'whole_response_validation_rows':int((mask.any(axis=1)&~known.any(axis=1)).sum()),'zero_fit_columns':np.flatnonzero(known.sum(axis=0)==0).tolist(),'model_input_signature':before,'new_bank_batches':1,'fit_seconds':time.perf_counter()-start}
    print('AVAILABILITY_META_DONE '+name,flush=True);return result,receipt
def fit_cache(safe,seed,*,model,callbacks,validate):
    validate(safe);signature=callbacks['signature_fn'];before=signature(safe);start=time.perf_counter();masks,policy=masks_for(safe,seed,model)
    if policy['first_view']=='original_pattern_matched':
        cache=model.fit_cache(safe,seed,**callbacks)
        cache=dict(cache);cache['availability_policy']=policy
        cache['availability_fit_ledger']={'new_bank_batches':3,'retained_bank_batches':0,'matched_meta_replaced':False}
        return cache
    metas=[];receipts=[]
    for name,mask in masks:
        meta,receipt=_meta(safe,name,mask,seed,model,callbacks,validate);metas.append(meta);receipts.append(receipt)
    apply=callbacks.get('projection') or model.common.fixed_projection
    with threadpool_limits(limits=1):full=model._heads(safe,int(seed),apply,callbacks['fold_factory'])
    if signature(safe)!=before:raise RuntimeError('Availability full fit changed input')
    return {'version':model.VERSION+'+availability_v1','seed':int(seed),'model_input_signature':before,'outer_transforms':safe.transforms.to_dict('records'),'metas':metas,'full':full,'reference_raw':full['raw']['reference_consensus'].copy(),'reference_uncertainty':full['uncertainty']['reference_consensus'].copy(),'availability_policy':policy,'availability_fit_ledger':{'new_bank_batches':3,'retained_bank_batches':0,'matched_meta_replaced':True,'meta_receipts':receipts},'validation_diagnostics':{'policy':policy,'folds':receipts,'whole_row_view_has_no_min18_column_cap':True},'elapsed_seconds':time.perf_counter()-start,'label_storage':'No evaluator truth arrays stored','native_projection_required':True}
def upgrade_cache(safe,cache,seed,*,model,callbacks,validate):
    """Only mismatched meta views are refitted; full/source banks stay intact."""
    validate(safe);signature=callbacks['signature_fn'];before=signature(safe)
    if cache['seed']!=int(seed) or cache['model_input_signature']!=before:raise ValueError('Saved library input or seed differs')
    if cache['outer_transforms']!=safe.transforms.to_dict('records'):raise ValueError('Saved outer coordinates differ')
    retained_views=model._meta_views(safe,cache,callbacks['fold_factory'],callbacks['sanitizer'],signature)
    for view in retained_views:validate(view['safe'])
    expected,policy=masks_for(safe,seed,model)
    if [m['name'] for m in cache['metas']]!=[name for name,_ in expected]:raise ValueError('Saved two-meta order differs')
    metas=[];receipts=[];new=0
    for old,(name,mask) in zip(cache['metas'],expected):
        if np.array_equal(old['validation'],mask) and np.array_equal(old['fit_mask'],safe.fixed_mask&~mask):
            metas.append(old);receipts.append({'name':name,'validation_sha256':array_sha(mask),'new_bank_batches':0,'retained_bank_unchanged':True})
        else:
            fresh,receipt=_meta(safe,name,mask,seed,model,callbacks,validate);metas.append(fresh);receipts.append(receipt);new+=1
    if signature(safe)!=before:raise RuntimeError('Availability upgrade changed input')
    out=dict(cache);out['metas']=metas;out['availability_policy']=policy
    out['availability_fit_ledger']={'new_bank_batches':new,'retained_bank_batches':len(metas)-new+int('full' in cache),'matched_meta_replaced':bool(new),'meta_receipts':receipts}
    return out,out['availability_fit_ledger']
