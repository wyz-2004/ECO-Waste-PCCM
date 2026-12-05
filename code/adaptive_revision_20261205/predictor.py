"""Authority-locked candidate predictor: reference-relax continuous + old MSE code.

This file provides real fresh-fit/cached-apply entrypoints, but no selection
authority is created here. Absent independently verified dual-risk selection,
all actual fit/apply entrypoints fail before opening candidate arrays or fitting.
"""
from pathlib import Path
import hashlib,importlib.util,json,os,sys
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/adaptive_revision_20261205/final_candidate'
AUTHORITY=ROOT/'outputs/adaptive_revision_20261205/FINAL_PREDICTOR_SELECTION.json'
PARENT=ROOT/'code/model_revision_20261203_round2/model.py'
PARENT_SHA='370a9baf4b6ac22c2b423c3c2a6b66442a860dddf9d45678b8265b649fe18893'
OLD_ENCODED=ROOT/'code/nrmse_revision_20261205/model.py'
HEADS=('reference_consensus','l2','missforest','extratrees','extratrees_asinh','source_balanced_extratrees','knn','median','overlap_knn','Reference-SoftImpute-r18','Reference-SoftImpute-r30')
VERSION='reference_relaxation_authority_selected_v1'
def configure():
    p=OUT/'tmp';p.mkdir(parents=True,exist_ok=True)
    for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER','NUMBA_CACHE_DIR']:os.environ[k]=str(p)
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    sys.dont_write_bytecode=True
configure()
for p in [HERE,ROOT/'code/nrmse_revision_20261205',ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps']:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import numpy as np
import relaxation_controls as controls
IDS=controls.IDS
def need(v,m):
    if not bool(v):raise PermissionError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def _sources():
    names=[Path(__file__),HERE/'relaxation.py',HERE/'relaxation_controls.py',HERE/'router.py',HERE/'defra_relax.py',HERE/'external_relax.py',HERE/'external_adapter.py',HERE/'training_data.py',HERE/'encoded_selector.py',PARENT,OLD_ENCODED,
      ROOT/'code/nrmse_revision_20261205/routing_core.py',ROOT/'code/nrmse_revision_20261205/external_routing.py',ROOT/'code/nrmse_revision_20261205/external_interface.py',
      ROOT/'code/nrmse_revision_20261205/library_extension.py',ROOT/'code/nrmse_revision_20261205/external_spectral.py',ROOT/'code/nrmse_revision_20261205/availability_cache.py',ROOT/'code/nrmse_revision_20261205/availability_masks.py',
      ROOT/'code/supplemental_20261030/common.py',ROOT/'code/model_revision_20261203/domain_adapters/staging.py',ROOT/'code/rerun_20261202/defra.py']
    return {rel(p):sha(p) for p in names}
def contract():
    return {'status':'authority_locked_predictor_scaffold','model':'risk_protected_reference_relaxation','candidate_heads':list(HEADS),
      'source_sha256':_sources(),'proposal_lambda_menu':[0.,1.],'fit_view_policy_menu':['both','auto'],
      'encoded':'literal old2e75 MSE-simplex head recomputed on both own-fit views + actual Pcat; no copied final predictions',
      'uncertainty':'effective per-row/per-group weighted full-head uncertainty plus0.5*sqrt(weighted normalized candidate spread), floor1e-4, uncalibrated',
      'authority_path':rel(AUTHORITY),'authority_created_by_this_module':False,
      'external':'CEADs one global vector/scalaralpha per complete matrix; certified Defra row-local disjoint native groups + singleton proposals, global R0; both use actual fullmatrix source-unit bridge',
      'variants':controls.contract(),'IDS':list(IDS),
      'no_new_experiment_started':True}

def _selection_binding(d,summary,proof):
    need(proof.get('task_count')==15 and proof.get('candidate_count')==4 and proof.get('metric_rows')==90 and proof.get('scalar_risks_recomputed')==270 and proof.get('reference_previous_byte_exact_tasks')==15,'Complete independent15task/fourcandidate/90row audit required')
    selected=proof.get('provisional_selection');need(isinstance(selected,dict) and selected.get('tasks')==15,'Independent training choice must be non-null')
    chosen=summary.get('provisional_selection');need(isinstance(chosen,dict) and chosen.get('name')==selected['name'] and chosen.get('tasks')==15,'Summary and independently recomputed selection differ')
    name='lambda'+str(float(d['proposal_lambda']))+'_'+d['fit_views'];need(name==selected['name'],'Authority configuration was not the actual training-selected candidate')
    for metric in ['mean_MAE','mean_MSE','mean_RMSE']:
        need(chosen[metric]==selected[metric],'Summary/independent selected risk differs')
    reference=summary.get('reference');need(isinstance(reference,dict) and reference.get('tasks')==15 and reference.get('name')=='reference','Exact training reference summary required')
    mapping={'candidate_macro_MAE':selected['mean_MAE'],'candidate_mean_RMSE':selected['mean_RMSE'],'reference_macro_MAE':reference['mean_MAE'],'reference_mean_RMSE':reference['mean_RMSE']}
    need(d['selection_metrics']==mapping,'Authority metrics must equal saved independent/summary evidence, not self-reported improvements')
    pins=proof.get('source_sha256',{});need(pins.get(d['training_evidence_path'])==d['training_evidence_sha256'],'Independent audit must bind the exact training summary')
    for filename in ['relaxation.py','router.py','training_data.py','develop_relaxation.py']:
        q=HERE/filename;need(pins.get(rel(q))==sha(q),'Independent audit training-source pin differs: '+filename)
def _authority(path=None):
    p=Path(path or AUTHORITY).resolve()
    need(p.is_relative_to(ROOT) and p.is_file(),'Final training-selected authority absent; fit/apply remain closed')
    d=json.loads(p.read_text('utf-8-sig'))
    need(d.get('status')=='approved_training_selected_reference_relaxation' and d.get('H')==11 and d.get('proposal_lambda') in (0.,1.) and d.get('fit_views') in ('both','auto') and d.get('encoded_head')=='literal_old_mse','Exact final candidate configuration required')
    sources=d.get('source_sha256',{});need(bool(sources),'Complete final source registry required')
    required=_sources();need(all(sources.get(k)==v for k,v in required.items()),'Final authority does not bind current complete predictor source')
    for f,h in sources.items():
        q=(ROOT/f).resolve();need(q.is_relative_to(ROOT) and sha(q)==h,'Final authority source drift: '+f)
    for role in ['training_evidence','independent_numeric_audit']:
        q=(ROOT/d[role+'_path']).resolve();need(q.is_relative_to(ROOT) and sha(q)==d[role+'_sha256'],'Final selection evidence commitment differs')
    proof=json.loads((ROOT/d['independent_numeric_audit_path']).read_text('utf-8-sig'))
    need(proof['status']=='passed' and proof.get('checks') and all(c['passed'] is True for c in proof['checks']),'Independent numeric PASS is required before final fit/apply')
    summary=json.loads((ROOT/d['training_evidence_path']).read_text('utf-8-sig'));_selection_binding(d,summary,proof)
    metrics=d['selection_metrics']
    for k in ['candidate_macro_MAE','reference_macro_MAE','candidate_mean_RMSE','reference_mean_RMSE']:need(np.isfinite(metrics[k]) and metrics[k]>=0,'Finite training-only selection metrics')
    need(metrics['candidate_macro_MAE']<=metrics['reference_macro_MAE']+1e-12*max(1.,abs(metrics['reference_macro_MAE'])) and
         metrics['candidate_mean_RMSE']<=metrics['reference_mean_RMSE']+1e-12*max(1.,abs(metrics['reference_mean_RMSE'])),'No dual-noninferior selected City candidate; final authority cannot open')
    return d,p

def source_hashes():return _sources()
def require_final_selection(path=None):return _authority(path)[0]
def _load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);configure();return m
_MODULES=None
def _modules():
    global _MODULES
    if _MODULES is None:
        need(sha(PARENT)==PARENT_SHA,'Frozen candidate provider changed')
        model=_load(PARENT,'_adaptive_final_frozen_candidate_provider')
        core=_load(ROOT/'code/nrmse_revision_20261205/routing_core.py','_adaptive_final_common_training_core')
        import relaxation,external_relax,encoded_selector
        availability=_load(ROOT/'code/nrmse_revision_20261205/availability_cache.py','_adaptive_final_availability_banks')
        _MODULES=(model,core,relaxation,external_relax,encoded_selector,availability)
    configure();return _MODULES
def _callbacks(bundle,projection,fold_factory,sanitizer,signature_fn,model):
    need(all(callable(x) for x in [fold_factory,sanitizer,signature_fn]),'Explicit original fold/sanitizer/signature callbacks required')
    if projection is None:model.guard.assert_sanitized(bundle)
    else:
        need(callable(projection),'Explicit custom native projection required')
        from external_routing import _assert_safe
        _assert_safe(bundle);rebuilt=sanitizer(bundle);_assert_safe(rebuilt)
        need(signature_fn(rebuilt)==signature_fn(bundle),'Custom input differs from its exact public-domain sanitizer')
    return {'projection':projection,'fold_factory':fold_factory,'sanitizer':sanitizer,'signature_fn':signature_fn}
def fit_cache(bundle,seed,projection=None,fold_factory=None,sanitizer=None,signature_fn=None,extension_workdir=None,authority_path=None):
    authority,path=_authority(authority_path)
    model,core,relax,ext,encoded,availability=_modules()
    callbacks=_callbacks(bundle,projection,fold_factory,sanitizer,signature_fn,model)
    need(extension_workdir is not None,'An explicit unique new output directory is required before eleven-head fitting')
    directory=Path(extension_workdir).resolve();need(directory.is_relative_to(ROOT/'outputs/adaptive_revision_20261205'),'Candidate extensions must use the new adaptive namespace')
    cache=availability.fit_cache(bundle,int(seed),model=model,callbacks=callbacks,
      validate=lambda s:_callbacks(s,projection,fold_factory,sanitizer,signature_fn,model))
    lib=_load(ROOT/'code/nrmse_revision_20261205/library_extension.py','_adaptive_final_private_spectral_library')
    lib.OUT=ROOT/'outputs/adaptive_revision_20261205';lib.standard()
    spectral=_load(ROOT/'code/nrmse_revision_20261205/external_spectral.py','_adaptive_final_private_external_spectral')
    spectral.TMP=OUT/'tmp/external_spectral';spectral.standard();spectral.configure()
    lib.external_spectral=lambda:spectral
    cache,receipt=lib.extend_cache(bundle,cache,int(seed),model_module=model,callbacks=callbacks,include_full=True,workdir=directory)
    cache['adaptive_fit_authority_sha256']=sha(path);cache['adaptive_candidate_library_receipt']=receipt
    configure();return cache
def _problem(bundle,cache,callbacks,domain,routing_key,model,core,availability):
    need(isinstance(routing_key,str) and bool(routing_key),'Explicit stable opaque routing_key is required')
    need(tuple(cache.get('candidate_head_names',()))==HEADS,'Same ordered eleven-head candidate library required')
    need(cache['model_input_signature']==callbacks['signature_fn'](bundle) and cache['outer_transforms']==bundle.transforms.to_dict('records'),'Saved library input/outer-coordinate identity differs')
    expected,_=availability.masks_for(bundle,cache['seed'],model)
    need(len(cache['metas'])==2 and [v['name'] for v in cache['metas']]==[name for name,_ in expected] and all(
      np.array_equal(v['validation'],mask) and np.array_equal(v['fit_mask'],bundle.fixed_mask&~mask) for v,(_,mask) in zip(cache['metas'],expected)),
      'Saved three-bank library does not follow the exact current Boolean availability masks')
    if callbacks['projection'] is None:p=core.make_training_problem(bundle,cache,model_module=model,head_names=HEADS,**callbacks)
    else:
        need(domain in ('defra','ceads'),'Explicit registered external domain required')
        import external_adapter
        p=external_adapter.make_problem(bundle,cache,domain=domain,model_module=model,head_names=HEADS,**callbacks)
    p['core_module']=core;p['folds']=core.row_folds(routing_key,p['n_rows']);p['parent_row_warm']=bundle.fixed_mask.any(axis=1)
    rowwarm=np.stack([c['view']['safe'].fixed_mask.any(axis=1) for c in p['contexts']]);p['event_warm']=rowwarm[p['view'],p['row']]
    return p
def apply_cached(bundle,cache,variant='Full',projection=None,fold_factory=None,sanitizer=None,signature_fn=None,model_module=None,domain=None,routing_key=None,authority_path=None):
    authority,authority_file=_authority(authority_path)
    need(variant in IDS,'Registered predeclared reference-relax ablation required')
    model,core,relax,ext,encoded,availability=_modules()
    if model_module is not None:need(Path(model_module.__file__).resolve()==PARENT and sha(model_module.__file__)==PARENT_SHA,'Caller candidate provider differs')
    callbacks=_callbacks(bundle,projection,fold_factory,sanitizer,signature_fn,model)
    before=signature_fn(bundle);problem=_problem(bundle,cache,callbacks,domain,routing_key,model,core,availability)
    lam=float(authority['proposal_lambda']);vp=authority['fit_views'];allrows=np.arange(problem['n_rows'])
    if projection is None:
        routed_problem,choice=controls.city_route(relax,problem,lam,vp,variant)
        effective=[];warm=bundle.fixed_mask.any(axis=1)
        if variant=='no_availability_backoff':warm=np.ones(len(warm),bool)
        for g in range(len(routed_problem['groups'])):
            w=np.broadcast_to(choice['reference']['weights'][g],(len(warm),len(HEADS))).copy()
            w[warm]+=float(choice['alpha'][g])*(choice['proposal']['weights'][g]-choice['reference']['weights'][g])
            effective.append(w)
    elif domain=='defra':
        import defra_relax
        routed_problem,choice=defra_relax.fit(problem,lam,vp,variant)
        effective=[];warm=bundle.fixed_mask.any(axis=1)
        if variant=='no_availability_backoff':warm=np.ones(len(warm),bool)
        for g in range(len(routed_problem['groups'])):
            w=np.broadcast_to(choice['reference']['weights'][g],(len(warm),len(HEADS))).copy()
            w[warm]+=float(choice['alpha'][g])*(choice['proposal']['weights'][g]-choice['reference']['weights'][g]);effective.append(w)
    else:
        routed_problem=controls.problem_for(problem,variant);em=controls.module_for(ext,variant,external=True)
        if variant in ('uniform_weights','no_relaxation'):
            ref=({'weights':np.full((1,len(HEADS)),1/len(HEADS))} if variant=='uniform_weights' else em.reference(routed_problem,allrows))
            choice={'weights':ref['weights'],'reference':ref,'proposal':ref,'alpha':0.,'chosen_view':None,'forced_'+variant:True}
        else:choice=em.fit(routed_problem,lam,vp)
        effective=[np.broadcast_to(choice['weights'][0],(problem['n_rows'],len(HEADS))).copy()]
    full=cache['full'];need(all(set(full[k])==set(HEADS) for k in ['raw','projected','uncertainty']),'Complete same-library full bank required')
    for kind in ('raw','projected','uncertainty'):
        for name,a in full[kind].items():
            need(isinstance(a,np.ndarray) and a.shape==bundle.fixed_mask.shape and np.isfinite(a).all() and (kind!='uncertainty' or np.min(a)>=0),'Invalid complete candidate matrix: '+kind+'/'+name)
            if kind=='projected':need(a[bundle.fixed_mask].tobytes()==bundle.data.model_values[bundle.fixed_mask].tobytes(),'Projected candidate changed fixed normalized values: '+name)
    common=[];events=[]
    for head in HEADS:
        if projection is None:z,ev,_=core.transport_to_common(bundle,bundle,full['projected'][head],model)
        else:
            from external_routing import transport_to_common
            z,ev,_=transport_to_common(bundle,bundle,full['projected'][head],domain)
        common.append(z);events.extend([{'head':head,**e} for e in ev])
    common=np.stack(common);raw=common[0].copy();unc=full['uncertainty']['reference_consensus'].copy()
    for g,cols in enumerate(routed_problem['columns']):
        w=effective[g];mixed=np.einsum('rh,hrc->rc',w,common[:,:,cols]);raw[:,cols]=mixed
        U=np.stack([full['uncertainty'][h][:,cols] for h in HEADS]);spread=np.einsum('rh,hrc->rc',w,(common[:,:,cols]-mixed[None,:,:])**2)
        unc[:,cols]=np.einsum('rh,hrc->rc',w,U)+.5*np.sqrt(np.maximum(spread,0.))
    raw[bundle.fixed_mask]=bundle.data.model_values[bundle.fixed_mask]
    def native(s,z):
        out=model._call(model.common.fixed_projection,s,z) if projection is None else problem['bridge'].project(s,z)[0]
        need(out[s.fixed_mask].tobytes()==s.data.model_values[s.fixed_mask].tobytes(),'Known normalized values changed by native')
        return out
    def typed(s,z):
        value=native(s,z)
        return value if variant=='no_Pcat' else model.encoded_projection.project(s,value)[0]
    out=native(bundle,raw);encoded_trace=[]
    binary=~model.continuous(bundle)
    if binary.any():
        need(projection is None,'Current external schemas must remain explicitly all-continuous')
        # Old MSE head always sees BOTH views irrespective of continuous vp.
        selector=encoded
        if variant=='no_Pcat':
            def native_only(p,s,z):
                value=native(s,np.array(z,copy=True));p['native_calls']+=1
                need(value[s.fixed_mask].tobytes()==s.data.model_values[s.fixed_mask].tobytes(),'Native-only encoded candidate changed known values')
                return value
            selector=controls._clone(encoded,{'_typed':native_only})
        ep=selector.make_problem(problem);old=selector.select(ep,allrows,'base' if variant=='no_conditional_head' else 'old_mse')
        base_full=typed(bundle,raw);options={'base':base_full}
        for head in ('soft','hard'):
            z=base_full.copy();z[:,binary]=full['encoded']['raw'][head][:,binary];options[head]=typed(bundle,z)
        out=base_full.copy()
        for g,(name,cols) in enumerate(ep['groups']):
            w=old['weights'][g];out[:,cols]=sum(a*options[h][:,cols] for h,a in zip(('base','soft','hard'),w))
            us={'base':full['uncertainty']['reference_consensus'],**full['encoded']['uncertainty']}
            unc[:,cols]=sum(a*us[h][:,cols] for h,a in zip(('base','soft','hard'),w))
        out=typed(bundle,out);encoded_trace=old['records']
    need(out[bundle.fixed_mask].tobytes()==bundle.data.model_values[bundle.fixed_mask].tobytes(),'Final known normalized values changed')
    need(np.isfinite(out).all() and np.isfinite(unc).all() and np.min(unc)>=0,'Finite final point and nonnegative uncertainty required')
    need(signature_fn(bundle)==before,'Predictor mutated safe input')
    logs=[{'stage':'reference_protected_relaxation','domain':domain or 'city','choice':choice}]
    logs.extend({'stage':'literal_old_encoded_MSE','record':q} for q in encoded_trace)
    trace={'model':'risk_protected_reference_relaxation','variant':variant,'authority_sha256':sha(authority_file),'source_sha256':authority['source_sha256'],
      'candidate_heads':list(HEADS),'routing_key':routing_key,'proposal_lambda':lam,'fit_views':vp,
      'encoded_views':['pattern_matched','source_family'],'encoded_head':'literal_old_mse','old_final_predictions_copied':False,
      'candidate_banks_consumed':3,'new_fits_in_apply':0,'effective_continuous_weights':effective,'continuous_choice':choice,
      'full_domain_events':events,'uncertainty_calibrated':False,'known_normalized_bytes_exact':True,
      'continuous_groups':routed_problem['groups'],'variant_definition':controls.contract()[variant],
      'encoded_uncertainty':'literal old selected weighted head U; continuous U additionally includes candidate spread',
      'source_delivery_scope':'Caller must use original source codec and readback to certify exact original-unit fixed cells; normalized identity alone is not a source-file certificate.'}
    return out,np.maximum(unc,1e-4),logs,trace
def predict(bundle,seed,variant='Full',**kwargs):
    cache=fit_cache(bundle,seed,**{k:v for k,v in kwargs.items() if k not in ('domain','routing_key','model_module')})
    return apply_cached(bundle,cache,variant=variant,**{k:v for k,v in kwargs.items() if k!='extension_workdir'})
