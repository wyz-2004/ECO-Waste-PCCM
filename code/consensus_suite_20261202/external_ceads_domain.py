"""CEADs source schema and immutable-observation accounting projection adapter."""
from pathlib import Path
import os,sys,json,hashlib,time,argparse,copy,warnings
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/consensus_suite_20261202/ceads'
for d in ['tmp','source','records','workbooks','protocol','diagnostics','tables','audit']:(OUT/d).mkdir(parents=True,exist_ok=True)
for k in ['TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER']:os.environ[k]=str(OUT/'tmp')
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'outputs/rerun_20261202/ceads/deps'),str(ROOT/'tools/supplemental_pydeps'),str(ROOT/'code/supplemental_20261030'),str(ROOT/'code')]
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse
import clarabel
from threadpoolctl import threadpool_limits
import common,models
from common import base
import run_experiment as legacy
import run_ceads_nonwaste_validation as old
old.CLEAN_DIR=OUT/'source';old.TABLE_DIR=OUT/'source';old.PROTOCOL_DIR=OUT/'protocol';old.OUT_DIR=OUT
SEEDS=[11,23,37,53,71]
METHODS=['Median','KNN','MICE','MissForest','SoftImpute','SoftImpute-rank30','Temporal trend','Ours-L1','Ours-L2']
_plans={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=True),encoding='utf8')
def sources():
    ps=[Path(__file__),ROOT/'code/run_ceads_nonwaste_validation.py',ROOT/'code/ecowaste_core.py',ROOT/'code/run_experiment.py']
    ps +=[ROOT/'code/supplemental_20261030'/f for f in ['common.py','models.py']]
    ps +=list((ROOT/'data/raw/ceads').glob('*.xlsx'))
    return {str(p.relative_to(ROOT)):sha(p) for p in ps}

ENERGY_ALIASES={old.norm_key(k):old.norm_key(v) for k,v in [
 ('Farming, Forestry, Animal Husbandry, Fishery & Water Conservancy','Farming, Forestry, Animal Husbandry, Fishery and Water Conservancy'),
 ('Petroleum and Naturl Gas Extraction','Petroleum and Natural Gas Extraction'),
 ('Timber Processing, Bamboo, Cane, Palm & Straw Products','Timber Processing, Bamboo, Cane, Palm Fiber & Straw Products'),
 ('Equipment for Special Purpose','Equipment for Special Purposes'),
 ('Electric Power, Steam and Hot Water Production and Supply','Production and Supply of Electric Power, Steam and Hot Water'),
 ('Gas Production and Supply','Production and Supply of Gas'),
 ('Tap Water Production and Supply','Production and Supply of Tap Water'),
 ('Transport, Storage, Postal & Telecommunications Services','Transportation, Storage, Post and Telecommunication Services'),
 ('Wholesale, Retail Trade and Catering Service','Wholesale, Retail Trade and Catering Services'),
 ('Other','Others')]}

def load():
    """Rebuild physical Scope-1 schema from frozen source XLSX, never legacy sums."""
    carbon,ct=old.load_sectoral_workbook(old.CARBON_XLSX,'carbon')
    energy,et=old.load_sectoral_workbook(old.ENERGY_XLSX,'energy')
    excluded=[]
    for name,frame in [('carbon',carbon),('energy',energy)]:
        bad=frame.sector.isna()|frame.sector.astype(str).str.strip().str.lower().isin(['','nan','none','null'])
        for idx,row in frame.loc[bad].iterrows():
            excluded.append({'source':name,'parsed_row':int(idx),'year':int(row.year),'sector':row.sector,'reason':'missing_sector_label_before_merge'})
        if name=='carbon':carbon=frame.loc[~bad].copy()
        else:energy=frame.loc[~bad].copy()
    assert len(carbon)==26*47 and not carbon.duplicated(['year','sector_key']).any()
    energy['source_sector_key']=energy.sector_key
    energy['sector_key']=energy.sector_key.replace(ENERGY_ALIASES)
    sectors=set(carbon.sector_key)
    for idx,row in energy.loc[~energy.sector_key.isin(sectors)].iterrows():
        excluded.append({'source':'energy','parsed_row':int(idx),'year':int(row.year),'sector':row.sector,'reason':'not_a_corresponding_scope1_sector'})
    energy=energy.loc[energy.sector_key.isin(sectors)].copy()
    assert len(energy)==len(carbon) and not energy.duplicated(['year','sector_key']).any(),('energy_alignment',len(energy),len(carbon))
    pd.DataFrame(excluded).to_csv(OUT/'source/excluded_source_rows.csv',index=False)
    energy[['year','sector','source_sector_key','sector_key']].to_csv(OUT/'source/energy_sector_mapping.csv',index=False)
    aggregate='carbon__scope_1_total'
    components=[f for f in carbon if f.startswith('carbon__') and f!=aggregate and not f.startswith('carbon__scope_2') and carbon[f].abs().sum()>0]
    assert len(components)==18
    carbon['carbon_total']=carbon[aggregate]
    assert np.max(abs(carbon[components].sum(axis=1)-carbon.carbon_total))<1e-8
    energy_cols=[f for f in energy if f.startswith('energy__')]
    energy['energy_activity_proxy']=energy[energy_cols].sum(axis=1,min_count=1)
    common_energy=sorted(set(f.removeprefix('energy__') for f in energy_cols)&set(f.removeprefix('carbon__') for f in components))
    totals={f:float(energy['energy__'+f].abs().sum()) for f in common_energy}
    top=[f for f,_ in sorted(totals.items(),key=lambda x:x[1],reverse=True)[:10]]
    keep=['year','sector_key','energy_activity_proxy']+['energy__'+f for f in top]
    workbook=carbon[['year','sector','sector_key',*components,'carbon_total']].merge(energy[keep],on=['year','sector_key'],how='left',validate='one_to_one')
    workbook=workbook.merge(old.load_apparent_totals(old.APPARENT_XLSX),on='year',how='left',validate='many_to_one')
    national=ct[['year',*components,aggregate]].rename(columns={f:'national_'+f for f in components+[aggregate]})
    national['national_carbon_total']=national['national_'+aggregate]
    workbook=workbook.merge(national,on='year',how='left',validate='many_to_one')
    workbook['sector_share_emissions']=workbook.carbon_total/workbook.national_carbon_total.replace(0,np.nan)
    workbook['sectoral_to_apparent_gap']=(workbook.national_carbon_total-workbook.apparent_total_emissions)/workbook.apparent_total_emissions.replace(0,np.nan)
    workbook['emission_intensity_proxy']=workbook.carbon_total/workbook.energy_activity_proxy.replace(0,np.nan)
    for f in components:workbook['carbon_share__'+f.removeprefix('carbon__')]=workbook[f]/workbook.carbon_total.replace(0,np.nan)
    workbook['row_id']=workbook.year.astype(str)+'::'+workbook.sector_key
    features=components+['carbon_total','sector_share_emissions']+['carbon_share__'+f.removeprefix('carbon__') for f in components]+keep[2:]+['emission_intensity_proxy','sectoral_to_apparent_gap']
    features=[f for f in features if workbook[f].notna().mean()>=.8 and workbook[f].nunique(dropna=True)>1]
    assert all(f in features for f in components+['carbon_total']) and aggregate not in features
    meta=['row_id','year','sector','sector_key','national_carbon_total','apparent_total_emissions']+['national_'+f for f in components]+['national_'+aggregate]
    modeled=workbook[meta+features].reset_index(drop=True);assert modeled.row_id.is_unique
    modeled.to_csv(OUT/'source/ceads_sector_year_constrained_workbook.csv',index=False,float_format='%.17g')
    dictionary=pd.DataFrame([{'feature':f,'family':old.feature_family(f),'note':'Scope-1 process component' if f=='carbon__process' else ('heterogeneous-unit auxiliary proxy; not a physical intensity' if 'proxy' in f else '')} for f in features])
    dictionary.to_csv(OUT/'source/ceads_feature_dictionary.csv',index=False)
    checks=[]
    for year,group in modeled.groupby('year'):
        fuel_error=max(abs(group[f].sum()-group['national_'+f].iloc[0]) for f in components)
        row_error=float(np.max(abs(group[components].sum(axis=1)-group.carbon_total)))
        total_error=abs(group.carbon_total.sum()-group.national_carbon_total.iloc[0])
        assert max(fuel_error,row_error,total_error)<1e-7
        checks.append({'year':int(year),'rows':len(group),'component_count':len(components),'source_national_scope1':float(group.national_carbon_total.iloc[0]),'max_component_national_error':fuel_error,'max_row_total_error':row_error,'national_total_error':total_error})
    pd.DataFrame(checks).to_csv(OUT/'source/source_accounting_checks.csv',index=False)
    dump(OUT/'source/schema_corrections.json',{'status':'passed','rows':len(modeled),'features':len(features),'components':components,
         'total_source':'Source Scope_1_Total; not summed again as a component','excluded_parsed_source_rows':len(excluded),
         'energy_aliases':ENERGY_ALIASES,'scope':'17 fuel components plus industrial process emissions; energy features are auxiliary mixed-unit measures.',
         'legacy_invalid_trials':'superseded_schema_trials/legacy_doublecount_20261202'})
    values=modeled[features].to_numpy(float);n,p=values.shape;reliability=np.full((n,p),.55)
    evidence=np.zeros((n,p,len(base.EVIDENCE_FEATURE_NAMES)));evidence[:]=base.evidence_feature_vector(None)[None,None,:]
    context=modeled[['year','sector_key']].copy();context['sector_group']=context.sector_key.str[:8]
    return base.PreparedData(city=modeled[meta].rename(columns={'row_id':'city_code'}),codebook=dictionary,features=features,
          percent_features={f for f in features if f.startswith('carbon_share__') or f=='sector_share_emissions'},binary_features=set(),
          raw_values=modeled[features].copy(),model_values=values.copy(),observed_mask=np.isfinite(values),feature_mean=np.zeros(p),feature_scale=np.ones(p),
          static_reliability=reliability.copy(),reliability=reliability,evidence_features=evidence,evidence_feature_names=base.EVIDENCE_FEATURE_NAMES.copy(),
          evidence_calibration_weights=pd.DataFrame(),evidence_calibration_diagnostics=pd.DataFrame(),context=context)

def bundle(schema,test,fixed=None):
    b=common.split_data(schema,test,fit_mask=fixed)
    # These are public time/group identifiers, never numerical target columns.
    for col in ['year','sector_key','sector']:
        b.data.city[col]=schema.city[col].to_numpy()
    return b

def plan_projection(b):
    key=hashlib.sha256(b.fixed_mask.tobytes()+b.original_values[b.fixed_mask].tobytes()).hexdigest()
    if key in _plans:return _plans[key]
    feats=b.data.features;fuels=[j for j,f in enumerate(feats) if f.startswith('carbon__')]
    tj=feats.index('carbon_total');cols=fuels+[tj];years=b.schema.city.year.to_numpy();plans=[]
    for year in sorted(set(years)):
        rows=np.flatnonzero(years==year);nr=len(rows);nf=len(fuels);k=len(cols)
        fixed=b.fixed_mask[np.ix_(rows,cols)].ravel();known=b.physical[np.ix_(rows,cols)].ravel()
        free=np.flatnonzero(~fixed);equations=[];rhs=[]
        def add(indices,weights,target):
            a=np.zeros(nr*k);a[indices]=weights;equations.append(a);rhs.append(float(target))
        for i,row in enumerate(rows):
            add(np.arange(i*k,(i+1)*k),[1.]*nf+[-1.],0.)
            for q,j in enumerate(fuels):
                share='carbon_share__'+feats[j].removeprefix('carbon__')
                if share in feats:
                    sj=feats.index(share)
                    if b.fixed_mask[row,sj]:add([i*k+q,i*k+nf],[1.,-b.physical[row,sj]],0.)
            if 'sector_share_emissions' in feats:
                sj=feats.index('sector_share_emissions')
                if b.fixed_mask[row,sj]:
                    target=float(b.schema.city.iloc[row].national_carbon_total)*b.physical[row,sj]
                    add([i*k+nf],[1.],target)
        for q,j in enumerate(fuels):
            national='national_'+feats[j]
            target=float(b.schema.city.iloc[rows[0]][national])
            if np.isfinite(target):add(np.arange(q,nr*k,k),np.ones(nr),target)
        A=np.array(equations);rhs=np.array(rhs);br=rhs-A[:,fixed]@known[fixed]
        Af=A[:,free]
        # Feature scales use visible source units; they only set the projection metric.
        scales=[]
        for j in cols:
            v=b.physical[b.fixed_mask[:,j],j]
            scales.append(max(float(np.std(v)) if len(v) else 1.,float(np.median(abs(v))) if len(v) else 1.,1.))
        scale=np.tile(scales,nr)[free]
        Af=Af*scale[None,:]
        rownorm=np.maximum(np.linalg.norm(Af,axis=1),1.)
        An=Af/rownorm[:,None];bn=br/rownorm
        if np.any(known[fixed]<-1e-9):
            feasible=False;reason='negative_fixed_carbon_value';lp=None
        elif not len(free):
            feasible=bool(np.max(abs(bn),initial=0)<1e-7);reason='' if feasible else 'all_fixed_accounting_conflict';lp=None
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                lp=linprog(np.zeros(len(free)),A_eq=An,b_eq=bn,bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8,'threads':1})
            feasible=bool(lp.success and np.max(abs(An@lp.x-bn),initial=0)<1e-6)
            reason='' if feasible else 'fixed_observations_incompatible_with_accounting_equalities'
        P={ 'year':int(year),'rows':rows,'cols':cols,'fixed':fixed,'known':known,'free':free,'scale':scale,
             'A':A,'rhs':rhs,'An':An,'bn':bn,'feasible':feasible,'reason':reason,'basis':None,
             'feasible_point':lp.x if feasible and lp is not None else None }
        if feasible and len(free):
            u,s,vt=np.linalg.svd(An,full_matrices=An.shape[0]<An.shape[1]);assert vt.shape[0]==len(free)
            rank=int((s>max(An.shape)*np.finfo(float).eps*s[0]).sum())
            P['basis']=vt[:rank];P['target']=(u[:,:rank].T@bn)/s[:rank]
            V=P['basis'];target=P['target'];n=len(free)
            # Eliminate equality constraints exactly: x = particular + null @ w.
            # This avoids slow ill-conditioned ADMM on redundant accounting rows.
            # An exactly nonnegative feasible origin avoids numerical false
            # infeasibility in zero-carbon faces; its equality residual was checked.
            P['particular']=P['feasible_point'].copy();P['null']=vt[rank:].T
            if rank<n:
                N=P['null'];u0=P['particular'];norm=np.linalg.norm(N,axis=1);active=norm>1e-9
                assert np.min(u0[~active],initial=0)>-1e-7
                P['qp_A']=sparse.csc_matrix(-N[active]/norm[active,None])
                P['qp_b']=u0[active]/norm[active];P['active']=active
        plans.append(P)
    if len(_plans)>8:_plans.clear()
    _plans[key]=plans;return plans

def project(b,pred,return_diagnostics=True):
    physical=common.to_physical(b,pred);fallback=common.to_physical(b,np.zeros_like(pred))
    physical=np.where(np.isfinite(physical),physical,fallback)
    feats=b.data.features;fixed=b.fixed_mask
    nonneg=[j for j,f in enumerate(feats) if f.startswith(('carbon__','energy__')) or f in {'carbon_total','energy_activity_proxy','emission_intensity_proxy'}]
    for j in nonneg:physical[~fixed[:,j],j]=np.maximum(physical[~fixed[:,j],j],0)
    for j,f in enumerate(feats):
        if f in b.data.percent_features:physical[~fixed[:,j],j]=np.clip(physical[~fixed[:,j],j],0,1)
    physical[fixed]=b.physical[fixed];diagnostics=[]
    for P in plan_projection(b):
        rows,cols=P['rows'],P['cols'];block=physical[np.ix_(rows,cols)].ravel().copy();solver_iterations=0
        qp_status='unique_feasible_or_no_free_variables';qp_primal=qp_dual=qp_gap=0.;qp_attempts=0
        if P['feasible'] and len(P['free']):
            z=block[P['free']]/P['scale'];V=P['basis'];target=P['target']
            if V.shape[0]==len(z):x=P['feasible_point'].copy()
            else:
                N=P['null'];u0=P['particular'];st=clarabel.DefaultSettings();st.verbose=False
                st.tol_gap_abs=1e-10;st.tol_gap_rel=1e-10;st.tol_feas=1e-10;st.max_iter=250;st.max_threads=1
                for attempt in range(2):
                    # Retry only numerical nonconvergence, keeping the same QP,
                    # tolerances and accepted solution unchanged for normal cases.
                    if attempt:
                        st.static_regularization_constant=1e-14;st.dynamic_regularization_delta=1e-14
                        st.min_terminate_step_length=1e-9;st.iterative_refinement_max_iter=20
                    solver=clarabel.DefaultSolver(sparse.eye(N.shape[1],format='csc'),-(N.T@(z-u0)),P['qp_A'],P['qp_b'],
                                                 [clarabel.NonnegativeConeT(int(P['active'].sum()))],st)
                    result=solver.solve();qp_attempts=attempt+1
                    qp_status=str(result.status);qp_primal=float(result.r_prim);qp_dual=float(result.r_dual)
                    qp_gap=abs(float(result.obj_val-result.obj_val_dual))/max(1.,abs(result.obj_val))
                    if qp_status in {'Solved','AlmostSolved'} and max(qp_primal,qp_dual,qp_gap)<=1e-7:break
                if qp_status not in {'Solved','AlmostSolved'} or max(qp_primal,qp_dual,qp_gap)>1e-7:
                    raise RuntimeError((P['year'],qp_status,qp_primal,qp_dual,qp_gap))
                x=np.maximum(u0+N@np.array(result.x),0);solver_iterations=int(result.iterations)
            block[P['free']]=x*P['scale'];block[P['fixed']]=P['known'][P['fixed']]
            physical[np.ix_(rows,cols)]=block.reshape(len(rows),len(cols))
        residual=P['A']@block-P['rhs'];relative=float(np.max(abs(residual)/np.maximum(abs(P['rhs']),1),initial=0))
        diagnostics.append({'year':P['year'],'feasible':P['feasible'],'reason':P['reason'],
                            'max_relative_linear_residual':relative,'qp_iterations':solver_iterations,
                            'qp_status':qp_status,'qp_attempts':qp_attempts,'qp_primal_residual':qp_primal,'qp_dual_residual':qp_dual,'qp_relative_objective_gap':qp_gap,
                            'free_fuel_total_cells':len(P['free'])})
    tj=feats.index('carbon_total');fuels=[j for j,f in enumerate(feats) if f.startswith('carbon__')]
    for j in fuels:
        name='carbon_share__'+feats[j].removeprefix('carbon__')
        if name in feats:
            sj=feats.index(name);free=~fixed[:,sj]
            ratio=np.divide(physical[:,j],physical[:,tj],out=np.zeros(len(physical)),where=physical[:,tj]>1e-12)
            physical[free,sj]=np.clip(ratio[free],0,1)
    if 'sector_share_emissions' in feats:
        sj=feats.index('sector_share_emissions');free=~fixed[:,sj]
        totals=b.schema.city.national_carbon_total.to_numpy(float)
        physical[free,sj]=np.clip(physical[free,tj]/np.maximum(totals[free],1e-12),0,1)
    if 'emission_intensity_proxy' in feats and 'energy_activity_proxy' in feats:
        sj=feats.index('emission_intensity_proxy');ej=feats.index('energy_activity_proxy');free=~fixed[:,sj]
        values=np.divide(physical[:,tj],physical[:,ej],out=np.zeros(len(physical)),where=physical[:,ej]>1e-12)
        physical[free,sj]=np.maximum(values[free],0)
    physical[fixed]=b.physical[fixed]
    norm=common.to_normalized(b,physical);norm[fixed]=b.truth_norm[fixed]
    return norm,pd.DataFrame(diagnostics)

