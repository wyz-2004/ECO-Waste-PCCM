"""Prepared discrete dual-risk encoded selector on fixed historical banks.

Both own-fit views always participate. Only per-family selector weights change;
base/soft/hard and all expert fits are reused. No continuous router is imported.
"""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,sys
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
import training_data as data
np=data.np
TOL=1e-12
HEADS=('base','soft','hard')
GRID=tuple((b/4,s/4,(4-b-s)/4) for b in range(4,-1,-1) for s in range(4-b,-1,-1))
OLD_SOURCE=data.ROOT/'code/nrmse_revision_20261205/model.py'
OLD_SHA='2e75fc1298df6adbfd06c8e3104b393099616b4b9059ddf14da56332353bee3e'
def need(v,m):
    if not bool(v):raise ValueError(m)
def risk(y,p):
    need(len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all(),'Supported finite encoded risk')
    e=p-y;s=e*e;need(np.isfinite(s).all(),'Finite encoded squared error')
    return {'n':len(y),'MAE':float(np.mean(abs(e))),'MSE':float(np.mean(s)),'RMSE':float(np.sqrt(np.mean(s)))}
def dual(value,base):return all(value[k]<=base[k]+TOL*max(1.,abs(base[k])) for k in ('MAE','MSE'))
def balanced(value,base):return .5*value['MAE']/max(base['MAE'],1e-12)+.5*value['RMSE']/max(base['RMSE'],1e-12)
def contract():
    return {'status':'prepared_encoded_training_comparison_not_adopted','candidates':list(HEADS),'grid':[list(w) for w in GRID],
      'grid_step':.25,'weights_nonnegative_sum1':True,'views':['pattern_matched','source_family'],'fit_view_selection':False,
      'coordinate':'one common outer-permitted training coordinate system for new dual-risk selection and all held-row evaluation',
      'new_guard':'MAE and MSE each no worse than correctedBase; relative numerical tolerance1e-12',
      'eligibility':'each view training subset has at least one target, one physical0 and one physical1; otherwise exactBase',
      'selection':'minimum half relative MAE + half relative RMSE among passing15grid candidates; relative1e-12 ties prefer largerBase, fewer nonzero entries, then largerSoft',
      'old_comparator':'literal frozen2e75 _encoded_fit512-step own-coordinate/equal-view MSE simplex, original own-MSE postprojection guard, retrained only on routing-training rows',
      'CV':'five shared held-row folds; other4folds select/guard; held rows only evaluate. Fixed expert banks/scales make this conditional routing CV.',
      'adoption':'after all15tasks, macro mean MAE and mean task RMSE each no worse than old MSE head on identical both-view pool; otherwise retainold',
      'new_expert_fits':0,'new_neural_heads':0,'formal25_results_used':False,'old_comparator_source_sha256':OLD_SHA}

def _typed(p,safe,z):
    model=p['model'];known=safe.data.model_values[safe.fixed_mask].copy()
    out=model._call(model.common.fixed_projection,safe,np.array(z,copy=True));p['native_calls']+=1
    out=model.encoded_projection.project(safe,out)[0];p['Pcat_calls']+=1
    need(out[safe.fixed_mask].tobytes()==known.tobytes(),'Typed head changed fixed observations')
    return out
def make_problem(problem):
    safe=problem['safe'];model=problem['model'];views=[c['view'] for c in problem['contexts']]
    need(problem['views']==['pattern_matched','source_family'],'Both original views required for encoded selection')
    groups=model._binary_groups(safe);binary=~model.continuous(safe)
    need(groups and np.array_equal(np.logical_or.reduce([x[1] for x in groups]),binary),'Complete encoded group partition')
    stack=np.stack([x[1] for x in groups]);need(np.max(stack.sum(axis=0))==1,'Disjoint encoded families required')
    closure={j for cols in model.common.closure_groups(safe.data.features).values() for j in cols}
    need(not any(binary[j] for j in closure),'Encoded intervention cannot alter an accounting group')
    p={'parent':problem,'safe':safe,'model':model,'views':views,'groups':groups,'binary':binary,'native_calls':0,'Pcat_calls':0,'contexts':[],
       'n_rows':len(safe.fixed_mask),'folds':problem['folds'].copy(),'base_common_truth':model.common.to_normalized(safe,safe.original_values)}
    allrows=[];allfields=[];allviews=[];allgroups=[];ally=[];physical=[];owny=[];ownX=[];commonX=[]
    group_of=np.full(len(binary),-1,int)
    for i,(_,cols) in enumerate(groups):group_of[cols]=i
    for vi,v in enumerate(views):
        base=_typed(p,v['safe'],v['cache']['projected']['reference_consensus']);states=[base]
        for head in ('soft','hard'):
            z=base.copy();z[:,binary]=v['cache']['encoded']['raw'][head][:,binary]
            states.append(_typed(p,v['safe'],z))
        common=np.stack([model.common.to_normalized(safe,model.common.to_physical(v['safe'],z)) for z in states])
        validation=v['validation']&binary[None,:];rows,fields=np.where(validation)
        need(len(rows)>0 and np.all(safe.fixed_mask[rows,fields]),'Encoded meta events must belong to historical parent fixed labels')
        y=p['base_common_truth'][rows,fields];phys=safe.original_values[rows,fields]
        need(np.isfinite(y).all() and np.isin(phys,[0.,1.]).all(),'Binary permitted labels required')
        allrows.append(rows);allfields.append(fields);allviews.append(np.full(len(rows),vi));allgroups.append(group_of[fields]);ally.append(y);physical.append(phys)
        commonX.append(common[:,rows,fields].T);ownX.append(np.stack(states)[:,rows,fields].T);owny.append(v['evaluation'].truth_norm[rows,fields])
        p['contexts'].append({'view':v,'own_states':np.stack(states),'common_states':common,'rows':rows,'fields':fields})
    for key,parts in [('row',allrows),('field',allfields),('view',allviews),('group',allgroups),('y',ally),('physical_y',physical),('X',commonX),('own_X',ownX),('own_y',owny)]:p[key]=np.concatenate(parts)
    need(np.isfinite(p['X']).all() and np.isfinite(p['own_X']).all(),'Finite typed candidate coordinates')
    return p

def coverage(p,g,training_rows):
    mask=np.isin(p['row'],training_rows)&(p['group']==g);cov=[]
    for vi in range(2):
        q=mask&(p['view']==vi);y=p['physical_y'][q]
        cov.append({'targets':int(q.sum()),'positive':int((y==1).sum()),'negative':int((y==0).sum())})
    return mask,cov,all(c['targets']>0 and c['positive']>0 and c['negative']>0 for c in cov)
def choose_grid(X,y):
    baseline=risk(y,X[:,0]);passing=[]
    for w in GRID:
        value=risk(y,X@np.asarray(w));score=balanced(value,baseline)
        if dual(value,baseline):passing.append((score,w,value))
    need(bool(passing),'Base must remain a feasible grid candidate')
    best=min(x[0] for x in passing);ties=[x for x in passing if abs(x[0]-best)<=TOL*max(1.,abs(best),abs(x[0]))]
    selected=min(ties,key=lambda x:(-x[1][0],sum(v>0 for v in x[1]),-x[1][1]))
    return np.asarray(selected[1]),selected[2],baseline
def _old_fit(p,samples):
    need(data.sha(OLD_SOURCE)==OLD_SHA,'Frozen old encoded comparator source changed')
    tree=ast.parse(OLD_SOURCE.read_text('utf-8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_encoded_fit')
    ns={'np':np,'core':p['parent']['core_module']};exec(compile(ast.Module(body=[node],type_ignores=[]),str(OLD_SOURCE)+'::literal_encoded_fit_only','exec'),ns)
    return ns['_encoded_fit'](samples)
def apply_weights(p,weights):
    need(weights.shape==(len(p['groups']),3) and np.isfinite(weights).all() and np.min(weights)>=0 and np.allclose(weights.sum(axis=1),1.,rtol=0,atol=TOL),'Encoded simplex weights')
    states=[];common_events=[];own_events=[]
    for context in p['contexts']:
        v=context['view'];raw=context['own_states'][0].copy()
        for g,(_,cols) in enumerate(p['groups']):raw[:,cols]=np.tensordot(weights[g],context['own_states'][:,:,cols],axes=(0,0))
        out=_typed(p,v['safe'],raw);common=p['model'].common.to_normalized(p['safe'],p['model'].common.to_physical(v['safe'],out))
        rows,fields=context['rows'],context['fields'];states.append(out);common_events.append(common[rows,fields]);own_events.append(out[rows,fields])
    return np.concatenate(common_events),np.concatenate(own_events),states
def _old_risk(p,pred,mask):return float(np.mean([np.mean((pred[mask&(p['view']==v)]-p['own_y'][mask&(p['view']==v)])**2) for v in range(2)]))
def select(p,training_rows,method):
    need(method in ('grid_dual','old_mse','base'),'Encoded comparator registry')
    weights=np.zeros((len(p['groups']),3));weights[:,0]=1.;records=[]
    for g,(name,_) in enumerate(p['groups']):
        mask,cov,eligible=coverage(p,g,training_rows);w=weights[g]
        if eligible and method=='grid_dual':w,_,_=choose_grid(p['X'][mask],p['y'][mask])
        if eligible and method=='old_mse':
            samples=[(p['own_X'][mask&(p['view']==v)],p['own_y'][mask&(p['view']==v)]) for v in range(2)]
            w=_old_fit(p,samples)
        weights[g]=w;records.append({'source':name,'eligible':eligible,'coverage':cov,'weights_before_actual_guard':w.tolist()})
    prediction,own_prediction,states=apply_weights(p,weights);rejected=[]
    for g,record in enumerate(records):
        mask,_,eligible=coverage(p,g,training_rows)
        if not eligible or method=='base':continue
        base=risk(p['y'][mask],p['X'][mask,0]);actual=risk(p['y'][mask],prediction[mask])
        ok=dual(actual,base) if method=='grid_dual' else _old_risk(p,own_prediction,mask)<=_old_risk(p,p['own_X'][:,0],mask)+TOL*max(1.,abs(_old_risk(p,p['own_X'][:,0],mask)))
        record.update(actual_common_risk=actual,baseline_common_risk=base,actual_guard_pass=bool(ok))
        if not ok:weights[g]=[1.,0.,0.];rejected.append(g)
    if rejected:prediction,own_prediction,states=apply_weights(p,weights)
    for g in range(len(records)):
        mask,_,eligible=coverage(p,g,training_rows)
        if eligible and method=='grid_dual':need(dual(risk(p['y'][mask],prediction[mask]),risk(p['y'][mask],p['X'][mask,0])),'Final actual encoded dual-risk guard')
        if eligible and method=='old_mse':need(_old_risk(p,own_prediction,mask)<=_old_risk(p,p['own_X'][:,0],mask)+TOL*max(1.,abs(_old_risk(p,p['own_X'][:,0],mask))),'Final old-head MSE guard')
    for g,record in enumerate(records):record['weights']=weights[g].tolist();record['fallback_base']=bool(weights[g,0]==1.)
    return {'weights':weights,'prediction':prediction,'own_prediction':own_prediction,'states':states,'records':records,'actual_rejected_groups':rejected,'method':method}

def evaluate(p):
    output={};routes={};events_fold=p['folds'][p['row']]
    for method in ('base','old_mse','grid_dual'):
        pred=np.full(len(p['y']),np.nan);details={}
        for f in sorted(set(p['folds'].tolist())):
            train=np.flatnonzero(p['folds']!=f);r=select(p,train,method);held=events_fold==f;pred[held]=r['prediction'][held]
            details[int(f)]={k:v for k,v in r.items() if k not in ('prediction','own_prediction','states')}
        need(np.isfinite(pred).all(),'All encoded held-row predictions required')
        final=select(p,np.arange(p['n_rows']),method)
        routes[method]={'folds':details,'final_all_meta':{k:v for k,v in final.items() if k not in ('prediction','own_prediction','states')}}
        output[method]={'prediction':pred,'risk':risk(p['y'],pred),'final_prediction':final['prediction']}
    return output,routes
