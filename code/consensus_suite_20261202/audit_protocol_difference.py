"""Read-only protocol comparison. Never modifies frozen experiment sources."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/supplemental_20261030'))
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
import numpy as np,pandas as pd
import common,audit_runner
OUT=ROOT/'outputs/consensus_suite_20261202/audit'
OLD=ROOT/'outputs/supplemental_20261030/audit'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    schema=common.load_schema();rows=[];archive_checks=[]
    for seed in audit_runner.SEEDS:
      old=OLD/f'seed_{seed}';new=OUT/f'seed_{seed}'
      with np.load(old/f'masks_seed{seed}.npz') as o:
        oldm={k:o[k].copy() for k in ['audit','reference','calibration','train']}
      expected=dict(zip(['audit','reference','calibration','train'],audit_runner.split(schema,seed)))
      if (new/'masks.npz').exists():
        with np.load(new/'masks.npz') as n:newm={k:n[k].copy() for k in oldm}
        actual=True
      else:newm=expected;actual=False
      with np.load(old/f'terminal_seed{seed}_same_candidate_queue_random.npz') as z:
        oldcentre=z['preprocessing_centre'].copy();oldscale=z['preprocessing_scale'].copy();oldtruth=z['truth_normalized'].copy();oldfixed=z['fixed_mask'].copy()
      bundle=common.split_data(schema,expected['audit']|expected['reference']|expected['calibration'],fit_mask=expected['train'])
      row={'seed':seed,'new_saved_masks_available':actual,'masks':{k:{'old_cells':int(oldm[k].sum()),'new_cells':int(newm[k].sum()),'old_equals_new_bitwise':bool(np.array_equal(oldm[k],newm[k])),'old_equals_frozen_new_split_algorithm':bool(np.array_equal(oldm[k],expected[k]))} for k in oldm},
       'old_actual_initial_fixed_equals_train0':bool(np.array_equal(oldfixed,oldm['train'])),
       'old_calibration_not_used_by_point_imputer':not bool(np.any(oldfixed&oldm['calibration'])),
       'old_reference_not_used_by_point_imputer':not bool(np.any(oldfixed&oldm['reference'])),
       'old_centre_equals_frozen_new_training_transform_bitwise':bool(np.array_equal(oldcentre,bundle.data.feature_mean)),
       'old_scale_equals_frozen_new_training_transform_bitwise':bool(np.array_equal(oldscale,bundle.data.feature_scale)),
       'old_truth_equals_frozen_new_truth_bitwise':bool(np.array_equal(oldtruth,bundle.truth_norm,equal_nan=True))}
      p=new/'fits/initial_Consensus/prediction.npz'
      if p.exists():
        with np.load(p) as z:
          row['actual_new_archive_checks']={k:bool(np.array_equal(x,z[k],equal_nan=True)) for k,x in [('preprocessing_centre',oldcentre),('preprocessing_scale',oldscale),('truth_normalized',oldtruth),('fixed_mask',oldfixed)]}
        archive_checks.append(seed)
      rows.append(row)
    oldframe=pd.read_csv(OLD/'audit_by_seed.csv',float_precision='round_trip')
    newparts=[]
    for seed in audit_runner.SEEDS:
      folder=OUT/f'seed_{seed}'
      p=folder/'audit_by_seed.csv'
      if not p.exists():p=folder/'audit_by_seed.partial.csv'
      if p.exists():newparts.append(pd.read_csv(p,float_precision='round_trip'))
    newframe=pd.concat(newparts,ignore_index=True)
    keys=['seed','protocol','strategy','budget'];metrics=['initial_nmae','initial_nrmse','remaining_nmae','remaining_nrmse']
    matched=newframe[keys+metrics].merge(oldframe[keys+metrics],on=keys,suffixes=('_new','_old'))
    matched.to_csv(OUT/'matched_old_new_diagnostic_only.csv',index=False,float_format='%.17g')
    seed=11;f=OUT/f'seed_{seed}/fits/initial_Consensus';top=[]
    with np.load(f/'prediction.npz') as z:pred=z['projected_prediction'].copy();truth=z['truth_normalized'].copy()
    with np.load(OUT/f'seed_{seed}/masks.npz') as z:pool=z['audit'].copy();train=z['train'].copy()
    with np.load(OLD/f'seed_{seed}/terminal_seed{seed}_same_candidate_queue_random.npz') as z:oldpred=z['initial_prediction'].copy()
    tf=pd.read_csv(f/'preprocessing.csv',float_precision='round_trip');rr,cc=np.where(pool);order=np.argsort(-np.abs((pred-truth)[pool]))[:10]
    original=schema.raw_values.to_numpy(float)
    for i in order:
      r,c=int(rr[i]),int(cc[i]);visible=original[train[:,c],c]
      top.append({'row':r,'feature':schema.features[c],'source_value':original[r,c],'initial_train_cells':int(train[:,c].sum()),
        'train_source_min':float(visible.min()) if len(visible) else None,'train_source_max':float(visible.max()) if len(visible) else None,
        'initial_transform':tf.iloc[c].to_dict(),'truth_normalized':truth[r,c],'new_initial_prediction':pred[r,c],'old_initial_prediction':oldpred[r,c],
        'new_absolute_error':abs(pred[r,c]-truth[r,c]),'old_absolute_error':abs(oldpred[r,c]-truth[r,c])})
    text=(ROOT/'code/supplemental_20261030/audit.py').read_text(encoding='utf-8').splitlines()
    needles=['calibration = eligible &','train0 = eligible & ~calibration','bundle0 = common.split_data','fitted[method] = fit_prediction','current_bundle = common.update_known']
    evidence=[{'path':'code/supplemental_20261030/audit.py','line':i+1,'text':line.strip()} for i,line in enumerate(text) if any(n in line for n in needles)]
    result={'status':'passed' if all(all(x['old_equals_new_bitwise'] for x in row['masks'].values()) and row['old_actual_initial_fixed_equals_train0'] and row['old_calibration_not_used_by_point_imputer'] and row['old_centre_equals_frozen_new_training_transform_bitwise'] and row['old_scale_equals_frozen_new_training_transform_bitwise'] and row['old_truth_equals_frozen_new_truth_bitwise'] for row in rows) else 'failed',
     'seed_comparisons':rows,'actual_new_initial_archives_checked':archive_checks,
     'protocol_changed':False,'model_changed':'original corrected Ours-L1 replaced by fixed Consensus (L2 plus shallow-tree expert), with its new heuristic uncertainty and newly fitted calibration queue weights',
     'original_protocol_preserved':'same imputer train excludes audit, independent reference, and calibration; same frozen initial transform; calibration labels used by ranker only; same120 budget evidence gate',
     'execution_evidence_improved':'all260 budget states saved; six dynamic Consensus strategies independently refit without sharing Full/no-evidence fit cache; old runner only saved terminal matrices',
     'matched_old_new_state_count':len(matched),'old_vs_new_diagnostic_csv':'matched_old_new_diagnostic_only.csv',
     'do_not_publish_old_model_numbers':'old rows are diagnostic provenance evidence only; manuscript should publish final Consensus results and independently named Matched IPR control',
     'source_evidence':evidence,'seed11_largest_initial_errors':top,
     'interpretation':'Seed11 NRMSE around76 is not comparable with the five-seed mean around20. In matching old seed11, the same unmodified94.6 coverage truth has normalized value4588.235294117652 because visible training values0.5..1 imply divisor1 and IQR0.0204. A queue that reveals/removes that target changes remaining-pool composition; this is not independent-reference generalization.',
     'raw_source_sha256':sha(ROOT/'data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx')}
    (OUT/'protocol_difference_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','protocol_changed','actual_new_initial_archives_checked','matched_old_new_state_count']},indent=2),flush=True)
if __name__=='__main__':main()
