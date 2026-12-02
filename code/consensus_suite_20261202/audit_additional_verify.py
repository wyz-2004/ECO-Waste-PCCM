"""Additional read-only checks of fixed fusion and calibration-only ranking."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'code/supplemental_20261030'))
import numpy as np,pandas as pd
import common,verify_results as coordinates
OUT=ROOT/'outputs/consensus_suite_20261202/audit'
CHECKS=[]
def check(ok,where,what):CHECKS.append({'passed':bool(ok),'context':where,'detail':what})
def close(a,b,c,d):check(np.allclose(a,b,rtol=2e-11,atol=2e-11,equal_nan=True),c,d)
def solve(x,y):
    if len(y)<max(12,x.shape[1]+3):return np.ones(x.shape[1])/x.shape[1]
    y=(y-y.min())/max(float(y.max()-y.min()),1e-12)
    w=np.ones(x.shape[1])/x.shape[1];step=1/max(2*float(np.linalg.norm(x,ord=2)**2)/len(y)+.1,1e-12)
    for _ in range(1200):
      updated=np.maximum(0,w-step*(2*x.T@(x@w-y)/len(y)+.1*w))
      if np.linalg.norm(updated-w)<1e-9:w=updated;break
      w=updated
    return w/w.sum() if w.sum()>1e-12 else np.ones_like(w)/len(w)
def main():
    schema=common.load_schema();cont=np.array(['::' not in f and f not in schema.binary_features for f in schema.features])
    consensus=0;ipr=0
    for seed in [11,23,37,53,71]:
      folder=OUT/f'seed_{seed}'
      for f in (folder/'fits').iterdir():
        if not (f/'trace.json').exists():continue
        with np.load(f/'prediction.npz') as p:
          if 'raw_l2' not in p.files:ipr+=1;continue
          with np.load(f/'model_trace/arrays.npz') as t:
            l2=t['trace.components.raw_l2'];mf=t['trace.components.raw_mf']
            pl2=t['trace.components.projected_l2'];pmf=t['trace.components.projected_mf']
            u2=t['trace.components.uncertainty_l2'];um=t['trace.components.uncertainty_mf']
            raw=l2.copy();raw[:,cont]=.5*pl2[:,cont]+.5*pmf[:,cont]
            unc=u2.copy();unc[:,cont]=(.5*u2+.5*um+.5*np.abs(pl2-pmf))[:,cont];unc=np.maximum(unc,1e-4)
            check(np.array_equal(raw,p['raw_prediction']),str(f.relative_to(OUT)),'all raw Consensus cells equal archived fixed project-then-average formula bitwise')
            check(np.array_equal(unc,p['uncertainty']),str(f.relative_to(OUT)),'all uncertainty cells equal uncalibrated fixed formula bitwise')
            check(np.array_equal(l2,p['raw_l2']) and np.array_equal(mf,p['raw_missforest']),str(f.relative_to(OUT)),'trace and expert archive identical')
        consensus+=1
      with np.load(folder/'masks.npz') as z:train=z['train'].copy();cal=z['calibration'].copy()
      f=folder/'fits/initial_Consensus';p=pd.read_csv(f/'completed.csv.gz',float_precision='round_trip')[schema.features].to_numpy(float)
      coord=coordinates.coordinates(schema.raw_values.to_numpy(float),train,schema.features,schema.percent_features)
      pred,physical=coordinates.normalized(p,coord)
      with np.load(f/'prediction.npz') as z:unc=z['uncertainty'].copy()
      risk={'waste_treatment_open_dumpsite_percent':1,'waste_uncollected_percent':1,'waste_treatment_unaccounted_for_percent':1,
        'waste_collection_coverage_total_percent_of_population':-1,'waste_collection_coverage_total_percent_of_waste':-1,
        'waste_treatment_recycling_percent':-1,'waste_treatment_compost_percent':-1}
      terms=[np.clip(physical[:,j],0,1) if risk[x]>0 else 1-np.clip(physical[:,j],0,1) for j,x in enumerate(schema.features) if x in risk]
      city=pd.Series(np.mean(terms,axis=0)).rank(method='average',pct=True).to_numpy()
      gap=1-np.clip(np.nan_to_num(schema.static_reliability,nan=.35),0,1)
      impact=np.broadcast_to(np.array([1. if common.base.group_id(x) in ['composition','treatment','separation'] else .25 for x in schema.features]),pred.shape)
      arrays=[unc,gap,np.broadcast_to(1-train.mean(axis=0),pred.shape),impact,np.broadcast_to(city[:,None],pred.shape),unc*gap]
      x=np.column_stack([a[cal] for a in arrays]);y=np.abs(pred[cal]-coord['truth'][cal])
      low=x.min(axis=0);scale=np.maximum(x.max(axis=0)-low,1e-12);z=np.nan_to_num((x-low)/scale)
      ranker=json.loads((folder/'ranker.json').read_text(encoding='utf-8'))
      for actual,expected,name in [(ranker['low'],low,'low'),(ranker['scale'],scale,'scale'),(ranker['calibration_y'],y,'calibration_y'),
          (ranker['full_weights'],solve(z,y),'full_weights'),(ranker['no_weights'],solve(z[:,[0,2,3,4]],y),'no_weights')]:
        close(actual,expected,f'seed{seed}','independent calibration-only reconstruction '+name)
    check(consensus==95,'all','all95 actual Consensus fits exist')
    check(ipr==20,'all','all20 independent IPR fits exist')
    result={'status':'passed' if all(x['passed'] for x in CHECKS) else 'failed','checks':len(CHECKS),'failures':[x for x in CHECKS if not x['passed']],
      'consensus_fits_checked':consensus,'independent_ipr_fits':ipr,'ranker_seeds_checked':5,
      'scope':'lossless component formula identity across every actual Consensus fit; ranker normalization/labels/weights independently reconstructed only from initial calibration pool'}
    (OUT/'additional_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    if result['status']!='passed':raise AssertionError('Additional checks failed')
if __name__=='__main__':main()
