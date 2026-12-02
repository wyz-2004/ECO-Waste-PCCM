"""Real city identity and hidden-target perturbation checks, without new scores."""
from pathlib import Path
import copy
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/consensus_suite_20261202/protocol/core_probe'
TMP=ROOT/'tmp/consensus_suite_20261202/core_probe'
for p in [OUT,TMP]:p.mkdir(parents=True,exist_ok=True)
for key in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER','XDG_CACHE_HOME']:os.environ[key]=str(TMP)
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'tools/supplemental_pydeps'),str(ROOT/'code/supplemental_20261030'),str(ROOT/'code/model_improvement_20261202/nrmse_v5')]
import numpy as np
import pandas as pd
import suite_core as core
import common
import newconsensus as old_consensus


def main():
    started=time.perf_counter()
    schema=common.load_schema()
    mask=common.base.make_random_mask(schema,.20,11)
    b=common.split_data(schema,mask)
    print('Core real identity probe: original',flush=True)
    raw,unc,logs,trace=core.predict(b,28)
    reference,reference_unc,_=old_consensus.predict(b,trace['components']['raw_l2'],trace['components']['raw_mf'],
              trace['components']['uncertainty_l2'],trace['components']['uncertainty_mf'])
    altered=copy.copy(schema)
    vals=schema.raw_values.to_numpy(float).copy()
    vals[mask]=123456.75+np.arange(int(mask.sum()))
    altered.raw_values=pd.DataFrame(vals,columns=schema.features)
    poisoned=common.split_data(altered,mask)
    print('Core real identity probe: altered outer targets',flush=True)
    pp,uu,ll,tt=core.predict(poisoned,28)
    checks={
        'full_raw_bit_identical_to_frozen_consensus_operator':np.array_equal(raw,reference),
        'full_uncertainty_bit_identical_to_frozen_consensus_operator':np.array_equal(unc,reference_unc),
        'outer_target_change_does_not_change_raw_prediction':np.array_equal(raw,pp),
        'outer_target_change_does_not_change_uncertainty':np.array_equal(unc,uu),
        'outer_target_change_does_not_change_l2_selection':logs==ll,
        'permitted_inputs_identical':np.array_equal(b.data.model_values,poisoned.data.model_values,equal_nan=True),
        'all_nested_validation_excludes_outer_targets':all(not bool(np.any(e['validation']&mask)) for e in trace['validation_events']),
        'all_nested_fits_exclude_outer_targets':all(not bool(np.any(e['fit']&mask)) for e in trace['validation_events']),
        'projection_hook_restored':common.fixed_projection.__module__=='common',
    }
    projected,diag=core.project(b,raw)
    path=OUT/'delivered.csv.gz'
    common.export_frame(b,projected).to_csv(path,index=False,float_format='%.17g',compression='gzip')
    saved=pd.read_csv(path,float_precision='round_trip')[schema.features].to_numpy(float)
    checks['all_visible_values_preserved_after_actual_csv_readback']=np.array_equal(saved[b.fixed_mask],b.original_values[b.fixed_mask])
    checks['saved_values_finite']=bool(np.isfinite(saved).all())
    checks['feasible_groups_pass']=bool((common.audit_export(b,path).query('feasible').status=='pass').all())
    checks['components_ignore_outer_targets']=all(np.array_equal(v,tt['components'][k]) for k,v in trace['components'].items())
    trace_files=core.save_trace(OUT/'trace',trace)
    report={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'outer_test_metrics_computed':False,
            'elapsed_seconds':time.perf_counter()-started,'source_hashes':core.source_hashes(),'trace_files':trace_files}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    if not all(checks.values()):raise AssertionError('Core probe failed')


if __name__=='__main__':main()
