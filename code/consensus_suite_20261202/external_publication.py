"""Build source-linked publication numbers from verified Consensus suites."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
for k in ['TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER']:os.environ[k]=str(ROOT/'tmp/consensus_suite_20261202/external')
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'tools/supplemental_pydeps')]
import argparse,hashlib,json
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(domain):
    out=ROOT/'outputs/consensus_suite_20261202'/domain
    checks=[out/'verification/independent_rescore.json',out/'verification/independent_algorithm_audit.json',out/'verification/immutable_controls.json']
    for p in checks:assert json.loads(p.read_text())['status']=='passed'
    path=out/'tables/summary.csv';table=pd.read_csv(path,float_precision='round_trip');rows=[]
    for protocol,part in table.groupby('protocol'):
        ours=part[part.method.eq('Ours-L2-Consensus')];assert len(ours)==1
        ours=ours.iloc[0];base=part[~part.method.eq('Ours-L2-Consensus')]
        best_mae=base.loc[base.mae_norm_mean.idxmin()];best_rmse=base.loc[base.rmse_norm_mean.idxmin()]
        rows.append(dict(domain=domain,protocol=protocol,final_primary='Ours-L2-Consensus',display_name='Ours',seeds=int(ours.seeds),
          ours_nmae=float(ours.mae_norm_mean),ours_nmae_std=float(ours.mae_norm_std),ours_nrmse=float(ours.rmse_norm_mean),ours_nrmse_std=float(ours.rmse_norm_std),
          best_baseline_nmae=float(best_mae.mae_norm_mean),best_baseline_nmae_method=best_mae.method,nmae_gap=float(ours.mae_norm_mean-best_mae.mae_norm_mean),
          best_baseline_nrmse=float(best_rmse.rmse_norm_mean),best_baseline_nrmse_method=best_rmse.method,nrmse_gap=float(ours.rmse_norm_mean-best_rmse.rmse_norm_mean),
          source_summary=str(path.relative_to(ROOT)),source_summary_sha256=sha(path),complete_control_comparisons=len(base)))
    pd.DataFrame(rows).to_csv(out/'tables/publication_comparison.csv',index=False,float_format='%.17g')
    payload=dict(status='verified_publication_source',domain=domain,final_primary='Ours-L2-Consensus',display_name='Ours',
      rows=rows,verification={str(p.relative_to(ROOT)):sha(p) for p in checks},input_plan_sha256=sha(out/'protocol/frozen_plan.json'),
      controls='Authoritative mathematically identical baseline outputs independently rescored; old Ours heads excluded from publication rows.',
      targets='Full heldout normalized target values, no clipping and no test-dependent exclusions.',builder_sha256=sha(__file__))
    (out/'tables/publication_numbers.json').write_text(json.dumps(payload,indent=2),encoding='utf8')
    print('PUBLICATION SOURCE BUILT',domain,len(rows),'protocols',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--domain',choices=['defra','ceads'],required=True);args=ap.parse_args();build(args.domain)
