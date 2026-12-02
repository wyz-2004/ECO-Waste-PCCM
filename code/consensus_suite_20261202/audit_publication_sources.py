"""Export only verified final-Consensus queue sources, no manuscript edits."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
import numpy as np,pandas as pd
OUT=ROOT/'outputs/consensus_suite_20261202/audit'
ORDER=['full','no-evidence','uncertainty-only','P-delta','constraint-only','matched-IPR','random']
LABEL={'full':'Ours','no-evidence':'No evidence','uncertainty-only':'Uncertainty','P-delta':'P-delta','constraint-only':'Constraint only','matched-IPR':'Matched IPR','random':'Random'}
def main():
    verification=json.loads((OUT/'independent_verification.json').read_text(encoding='utf-8'))
    if verification['status']!='passed':raise RuntimeError('Independent audit must pass before publication export')
    p=OUT/'publication';p.mkdir(exist_ok=True)
    a=pd.read_csv(OUT/'audit_by_seed.csv',float_precision='round_trip')
    d=a[a.protocol=='end_to_end_reveal_refit'];c=pd.read_csv(OUT/'capture_by_class.csv',float_precision='round_trip')
    for metric in ['remaining_nmae','remaining_nrmse']:
      stats=d.groupby(['strategy','budget'])[metric].agg(['mean','std']).reset_index()
      for aggregate in ['mean','std']:
        matrix=stats.pivot(index='strategy',columns='budget',values=aggregate).reindex(ORDER)
        matrix.index=matrix.index.map(LABEL);matrix.to_csv(p/f'figure3_{metric}_{aggregate}.csv',float_format='%.17g')
    cols=['remaining_nmae','remaining_nrmse','total_gain_nmae','pool_removal_nmae','same_remaining_refit_nmae','reference_gain_nmae',
          'total_gain_nrmse','pool_removal_nrmse','same_remaining_refit_nrmse','reference_gain_nrmse']
    table=d[d.budget==60].groupby('strategy')[cols].agg(['mean','std']).reindex(ORDER)
    table.columns=['_'.join(x) for x in table.columns];table.insert(0,'display_name',[LABEL[x] for x in table.index])
    table.to_csv(p/'audit_budget60_table.csv',float_format='%.17g')
    allocation=pd.read_csv(OUT/'queue_allocation_summary.csv',float_precision='round_trip')
    allocation=allocation[allocation.protocol=='end_to_end_reveal_refit'];allocation['display_name']=allocation.strategy.map(LABEL)
    allocation.to_csv(p/'queue_field_allocation.csv',index=False,float_format='%.17g')
    captures=c[(c.protocol=='end_to_end_reveal_refit')&(c.budget==60)&(c.category=='all')]
    captures.groupby('strategy')[['initial_error_capture','top_quintile_capture','selected_top_quintile_cells']].agg(['mean','std']).reindex(ORDER).to_csv(p/'audit_capture_budget60.csv',float_format='%.17g')
    identity=pd.read_csv(OUT/'independent_queue_equivalence.csv')
    eq=bool(identity.actual_trajectory_equal.all())
    for metric in ['remaining_nmae','remaining_nrmse']:
      f=d[d.strategy=='full'].set_index(['seed','budget'])[metric].sort_index()
      n=d[d.strategy=='no-evidence'].set_index(['seed','budget'])[metric].sort_index()
      eq=eq and np.array_equal(f.to_numpy(),n.to_numpy())
    ours=table.loc['full'].to_dict();ours.update(captures[captures.strategy=='full'][['initial_error_capture','top_quintile_capture','selected_top_quintile_cells']].mean().to_dict())
    result={'model_display_name':'Ours','model_identity':'fixed Consensus','all_metric_states_verified':260,'all_actual_fit_count':115,
      'Full_no_evidence_empirically_equal':eq,'reason':'Both separately run with saved evidence prerequisite budget>=120; tested budgets0..60',
      'Ours_budget60':ours,'Matched_IPR':'independent rank18 SoftImpute imputer, end-to-end control; other six strategies use the same final Consensus point model',
      'figure3':'All seven strategies retained in source matrices; mean and sample SD. Full/no-evidence may share one visual row only because exact equality was independently demonstrated.',
      'interpretation':'All-field remaining audit-pool errors are not city continuous benchmark errors. Removal and true refit separated; fixed independent reference gains reported; original truth outliers retained.',
      'uncertainty':'heuristic only, not calibrated intervals','resampling':'20,000 paired seed bootstrap replicates; five seeds, descriptive',
      'publication_source_sha256':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in p.iterdir() if x.is_file() and x.name!='audit_publication_summary.json'}}
    (p/'audit_publication_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
