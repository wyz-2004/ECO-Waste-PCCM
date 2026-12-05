"""Prospective calibration-only review ranker; no fitting occurs on import.

Primary selection objective is global absolute-error capture. The evidence cue
remains unavailable; field priority is an input, never a utility-weighted loss.
Real fit() is closed until an explicit source/menu authority is supplied.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np

CUE_NAMES=('uncertainty','missingness','constraint_impact','city_risk')
MENU=('uncertainty','legacy_nn_ridge4','depth2_tree')
EPS=1e-12
def need(v,message):
    if not bool(v):raise ValueError(message)
def source_sha256():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def array_sha(value):
    a=np.ascontiguousarray(value);return hashlib.sha256(str(a.shape).encode()+a.dtype.str.encode()+a.tobytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def menu_contract():
    return {'version':1,'cues':list(CUE_NAMES),'candidates':list(MENU),'primary_objective':'global_absolute_error_capture',
      'field_weighted_utility_primary':False,'evidence_enabled':False,'NoEvidence_role':'honest null control when identical; no evidence-feature efficacy claim',
      'legacy_ridge':{'ridge':.05,'iterations':1200,'stop_weight_norm':1e-9,'nonnegative':True,'normalization':'training min/max X and y; normalize nonnegative weights to sum1'},
      'tree':{'criterion':'squared_error','max_depth':2,'min_samples_leaf':'max(12,ceil(.05*n_train))','parameter_search':False},
      'calibration_outer':'20% of calibration cities reserved before all inner CV. Outer holdout is used for a prespecified acceptance choice against uncertainty; it is not an unbiased final performance estimate.',
      'inner_CV':'five city-row folds on development calibration rows, all target columns of each city held together',
      'capture_quota':'ceil((review_budget/review_pool_size)*heldout_calibration_cells),at least1 and at most heldout size',
      'inner_selection':'sum heldout captured absolute error /sum heldout absolute error over all5 folds; ties within1e-12 prefer uncertainty,then legacy,then tree',
      'outer_acceptance':'selected candidate must exceed uncertainty capture fraction by1e-12; otherwise uncertainty. No other tuning on holdout.',
      'final_refit':'Refit only the chosen candidate on all allowed calibration labels after outer decision. Outer score belongs to the earlier dev fit, not this final refit.',
      'formal_scope':'A future predictor freeze and fresh five review seeds are still required. Previously unblinded reveal outcomes are excluded from selection.'}
def _validate_cues(cues):
    x=np.asarray(cues,dtype=np.float64)
    need(x.ndim==2 and x.shape[1]==4 and np.isfinite(x).all(),'Finite n-by4 cues required')
    need((x[:,0]>=0).all() and ((x[:,1]>=0)&(x[:,1]<=1)).all() and (x[:,2]>=0).all() and ((x[:,3]>=0)&(x[:,3]<=1)).all(),'Cue domain differs')
    return x
def _validate_calibration(batch):
    keys={'cues','absolute_error','city_rows','feature_indices','calibration_mask','point_training_mask','review_reference_mask','identity'}
    need(isinstance(batch,dict) and set(batch)==keys,'Only flat calibration labels/cues and Boolean roles are accepted; evaluator/audit/reveal arrays forbidden')
    x=_validate_cues(batch['cues']);y=np.asarray(batch['absolute_error'],dtype=np.float64)
    rows=np.asarray(batch['city_rows']);cols=np.asarray(batch['feature_indices'])
    need(rows.dtype.kind in 'iu' and cols.dtype.kind in 'iu','Integer source row/feature indices required')
    masks=[np.asarray(batch[k]) for k in ['calibration_mask','point_training_mask','review_reference_mask']]
    need(all(m.dtype==bool and m.ndim==2 and m.shape==masks[0].shape for m in masks),'Exact same-shape Boolean role masks required')
    cal,train,review=masks;need(not (cal&train).any() and not (cal&review).any() and not (train&review).any(),'Calibration/point-training/review roles overlap')
    rr,cc=np.where(cal)
    need(np.array_equal(rows,rr) and np.array_equal(cols,cc),'All calibration targets must appear exactly once in row-major order')
    need(y.shape==(len(x),) and rows.shape==y.shape and np.isfinite(y).all() and (y>=0).all() and len(y)>0,'Finite nonnegative calibration absolute errors required')
    identity=batch['identity']
    required={'point_model_source_sha256','point_prediction_sha256','calibration_mask_sha256','point_training_mask_sha256','review_reference_mask_sha256','point_excluded_calibration_labels'}
    need(isinstance(identity,dict) and required.issubset(identity),'Calibration lineage identity required')
    need(identity['point_excluded_calibration_labels'] is True,'Point predictor must exclude calibration labels')
    for name,mask in zip(['calibration_mask','point_training_mask','review_reference_mask'],masks):need(identity[name+'_sha256']==array_sha(mask),'Role-mask identity differs')
    for name in ['point_model_source_sha256','point_prediction_sha256']:need(isinstance(identity[name],str) and len(identity[name])==64,'Source/prediction digest required')
    return x,y,rows.astype(int),cols.astype(int),identity
def _city_split(rows,seed):
    cities=np.unique(rows);need(len(cities)>=10,'At least10 calibration cities for outer+fivefold development split')
    shuffled=np.random.default_rng(int(seed)+60101).permutation(cities)
    n=min(len(cities)-5,max(1,int(math.ceil(.2*len(cities)))))
    holdout=shuffled[:n];development=shuffled[n:]
    folds=np.array_split(np.random.default_rng(int(seed)+60113).permutation(development),5)
    need(all(len(f)>0 for f in folds),'Five nonempty development city folds')
    return development,holdout,folds
def _capture(scores,y,rate):
    scores=np.asarray(scores,float);y=np.asarray(y,float)
    need(scores.shape==y.shape and len(y)>0 and np.isfinite(scores).all() and np.isfinite(y).all() and (y>=0).all(),'Capture vectors invalid')
    k=min(len(y),max(1,int(math.ceil(rate*len(y)))));order=np.argsort(-scores,kind='stable')[:k]
    total=float(y.sum());captured=float(y[order].sum())
    return {'captured_error':captured,'total_error':total,'capture':captured/total if total>0 else 0.,'zero_total_error':total==0,'selected_cells':k,'cells':len(y)}
def _fit_candidate(kind,x,y,seed):
    if kind=='uncertainty':return {'kind':kind,'fitted_model_calls':0}
    if kind=='legacy_nn_ridge4':
        low=x.min(axis=0);scale=np.maximum(x.max(axis=0)-low,EPS);z=(x-low)/scale
        target=(y-y.min())/max(float(y.max()-y.min()),EPS)
        w=np.full(4,.25);step=1/max(2*float(np.linalg.norm(z,ord=2)**2)/len(y)+.1,EPS)
        for _ in range(1200):
            updated=np.maximum(0,w-step*(2*z.T@(z@w-target)/len(y)+.1*w))
            if np.linalg.norm(updated-w)<1e-9:w=updated;break
            w=updated
        w=w/w.sum() if w.sum()>EPS else np.full(4,.25)
        return {'kind':kind,'low':low.tolist(),'scale':scale.tolist(),'weights':w.tolist(),'fitted_model_calls':1}
    need(kind=='depth2_tree','Unknown candidate')
    # Imported only after the fit authority and roles have passed.
    from sklearn.tree import DecisionTreeRegressor
    tree=DecisionTreeRegressor(criterion='squared_error',max_depth=2,min_samples_leaf=max(12,int(math.ceil(.05*len(y)))),random_state=int(seed))
    tree.fit(x,y);t=tree.tree_
    return {'kind':kind,'children_left':t.children_left.tolist(),'children_right':t.children_right.tolist(),'feature':t.feature.tolist(),
      'threshold':t.threshold.tolist(),'value':t.value[:,0,0].tolist(),'fitted_model_calls':1,'training_cells':len(y),'min_samples_leaf':max(12,int(math.ceil(.05*len(y))))}
def _score_candidate(x,model):
    kind=model['kind']
    if kind=='uncertainty':return x[:,0].copy()
    if kind=='legacy_nn_ridge4':
        low=np.asarray(model['low'],float);scale=np.asarray(model['scale'],float);w=np.asarray(model['weights'],float)
        need(low.shape==scale.shape==w.shape==(4,) and (scale>0).all() and np.isfinite(scale).all() and np.isfinite(low).all() and np.isfinite(w).all() and (w>=0).all() and abs(w.sum()-1)<=1e-12,'Cached ridge shape/domain')
        return ((x-low)/scale)@w
    need(kind=='depth2_tree','Unknown cached candidate')
    keys=['children_left','children_right','feature','threshold','value'];need(len({len(model[k]) for k in keys})==1 and len(model['value'])<=7,'Cached depth2 tree inventory')
    out=np.empty(len(x),float)
    for i,row in enumerate(x):
        node=0
        for depth in range(3):
            left=int(model['children_left'][node]);right=int(model['children_right'][node])
            if left==-1 and right==-1:out[i]=float(model['value'][node]);break
            f=int(model['feature'][node]);need(0<=f<4 and 0<=left<len(model['value']) and 0<=right<len(model['value']),'Cached tree node')
            node=left if row[f]<=model['threshold'][node] else right
        else:raise ValueError('Cached tree exceeded depth2')
    need(np.isfinite(out).all(),'Cached scores nonfinite');return out

class ReviewRanker:
    def __init__(self,authority,seed,review_budget=60,review_pool_size=None):
        self.authority=Path(authority);self.seed=int(seed);self.budget=int(review_budget);self.pool_size=review_pool_size;self.cache=None
    def _authority(self):
        need(self.authority.is_file(),'Real fit is closed: explicit frozen source/menu authority required')
        d=json.loads(self.authority.read_text('utf-8-sig'))
        need(d.get('status')=='frozen_review_ranker_menu_before_calibration_fit' and d.get('fit_allowed') is True,'Frozen menu fit authorization required')
        need(d.get('review_ranker_source_sha256')==source_sha256() and d.get('menu_sha256')==digest(menu_contract()),'Source/menu identity differs')
        need(d.get('evidence_enabled') is False and d.get('primary_objective')=='global_absolute_error_capture','No manufactured evidence/weighted primary')
        need(isinstance(self.pool_size,int) and self.pool_size>0 and 0<self.budget<=self.pool_size,'Boolean review-pool size and budget required')
        return d
    def fit(self,calibration):
        authority=self._authority()  # Closed before consuming labels or importing an estimator.
        x,y,rows,cols,identity=_validate_calibration(calibration)
        need(identity['point_model_source_sha256']==authority['point_model_source_sha256'],'Wrong new frozen point')
        rate=self.budget/self.pool_size;need(self.cache is None,'Do not refit an existing ranker silently')
        if len(np.unique(rows))<10 or not (y>0).any():
            selected='uncertainty';models={'kind':'uncertainty','fitted_model_calls':0};selection={'reason':'insufficient_city_or_error_support','CV':[],'holdout_used_for_acceptance':False};fits=0
        else:
            development,holdout,folds=_city_split(rows,self.seed);dev=np.isin(rows,development);outer=np.isin(rows,holdout)
            cv=[];fits=0
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                for kind in MENU:
                    captured=total=0.;records=[]
                    for index,held in enumerate(folds):
                        validation=np.isin(rows,held);training=dev&~validation
                        need(not np.intersect1d(rows[training],rows[validation]).size and not np.intersect1d(rows[training],rows[outer]).size,'City grouping isolation failed')
                        model=_fit_candidate(kind,x[training],y[training],self.seed+index);fits+=model['fitted_model_calls']
                        result=_capture(_score_candidate(x[validation],model),y[validation],rate);captured+=result['captured_error'];total+=result['total_error']
                        records.append({'fold':index,'training_cities':np.unique(rows[training]).tolist(),'held_cities':held.tolist(),**result})
                    cv.append({'candidate':kind,'capture':captured/total if total>0 else 0.,'folds':records})
                best=max(q['capture'] for q in cv);proposed=next(q['candidate'] for q in cv if q['capture']>=best-EPS)
                model=_fit_candidate(proposed,x[dev],y[dev],self.seed+61101);fits+=model['fitted_model_calls']
                candidate=_capture(_score_candidate(x[outer],model),y[outer],rate);baseline=_capture(x[outer,0],y[outer],rate)
                accepted=proposed=='uncertainty' or candidate['capture']>baseline['capture']+EPS
                selected=proposed if accepted else 'uncertainty'
                models=_fit_candidate(selected,x,y,self.seed+61119);fits+=models['fitted_model_calls']
            selection={'reason':'prespecified_inner_selection_outer_acceptance','CV':cv,'development_cities':development.tolist(),'holdout_cities':holdout.tolist(),
              'inner_selected':proposed,'outer_candidate':candidate,'outer_uncertainty':baseline,'outer_accepted':accepted,
              'holdout_used_for_acceptance':True,'outer_is_independent_final_performance_estimate':False,'final_refit_uses_all_calibration':True}
        self.cache={'cache_version':1,'source_sha256':source_sha256(),'menu_sha256':digest(menu_contract()),'authority_sha256':hashlib.sha256(self.authority.read_bytes()).hexdigest(),
          'cue_names':list(CUE_NAMES),'primary_objective':'global_absolute_error_capture','evidence_enabled':False,'selected_candidate':selected,'model':models,
          'seed':self.seed,'review_budget':self.budget,'review_pool_size':self.pool_size,'capture_rate':rate,'calibration_identity':identity,
          'calibration_cue_sha256':array_sha(x),'calibration_error_sha256':array_sha(y),'calibration_cells':len(y),'calibration_cities':len(np.unique(rows)),
          'selection':selection,'ranker_model_fit_calls':fits,'raw_calibration_labels_stored':False,'audit_reveal_labels_consumed':False}
        return self
    def score(self,cues):
        need(isinstance(self.cache,dict),'Ranker cache required before scoring');x=_validate_cues(cues)
        need(self.cache['source_sha256']==source_sha256() and self.cache['menu_sha256']==digest(menu_contract()) and self.cache['evidence_enabled'] is False,'Cache source/menu or evidence flag differs')
        result=_score_candidate(x,self.cache['model']);need(np.isfinite(result).all(),'Score nonfinite');return result
    def to_cache(self):
        need(self.cache is not None,'No fitted/cache state');return json.loads(json.dumps(self.cache,allow_nan=False))
    @classmethod
    def from_cache(cls,cache):
        obj=cls('__scoring_only_no_fit_authority__',cache['seed'],cache['review_budget'],cache['review_pool_size']);obj.cache=json.loads(json.dumps(cache,allow_nan=False));return obj
