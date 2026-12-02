"""Run the final fixed Consensus operator with repository-local outputs."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx')
    parser.add_argument('--task', choices=['complete','single-mask'], default='single-mask')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--max-rows', type=int, help='Smoke-only row subset; never a manuscript benchmark.')
    parser.add_argument('--output', type=Path, help='Must stay inside this repository; defaults to outputs/consensus_entry/.')
    parser.add_argument('--preflight', action='store_true', help='Check imports/input only; do not fit.')
    args = parser.parse_args()
    config = json.loads((ROOT / 'config/consensus.json').read_text(encoding='utf-8'))
    seed = config['seed'] if args.seed is None else args.seed
    out = (args.output or ROOT / 'outputs/consensus_entry' / args.task / f'seed_{seed}').resolve()
    if not out.is_relative_to(ROOT) or out == ROOT:
        parser.error('--output must be a subdirectory of the repository')
    if args.max_rows is not None and args.max_rows < 20:
        parser.error('--max-rows must be at least 20')
    tmp = ROOT / 'tmp/consensus_entry'
    tmp.mkdir(parents=True, exist_ok=True)
    for key in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER']:
        os.environ[key] = str(tmp)
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['ECOWASTE_PROJECT_ROOT'] = str(ROOT)
    sys.path[:0] = [str(ROOT / 'code/consensus_suite_20261202'),
                    str(ROOT / 'code/supplemental_20261030'), str(ROOT / 'code')]
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    import common
    import suite_core
    import fields
    input_path = args.input.resolve()
    if not input_path.is_file():
        parser.error('Input workbook missing. Acquire it from the publisher; see data/README.md.')
    common.base.XLSX_PATH = input_path
    local_modules = {name: str(Path(sys.modules[name].__file__).relative_to(ROOT)).replace('\\','/')
                     for name in ['common','models','suite_core','ecowaste_core','run_experiment','run_topvenue_method_comparison']}
    if args.preflight:
        print(json.dumps({'status':'preflight_passed','fit_count':0,'input_sha256':digest(input_path),
                          'modules':local_modules}, ensure_ascii=False, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        schema = common.load_schema()
        n_original = len(schema.city)
        if args.max_rows is not None:
            schema = copy.copy(schema)
            for name, value in vars(schema).items():
                if isinstance(value, pd.DataFrame) and len(value) == n_original and name != 'codebook':
                    setattr(schema, name, value.iloc[:args.max_rows].copy().reset_index(drop=True))
                elif isinstance(value, np.ndarray) and value.ndim and value.shape[0] == n_original:
                    setattr(schema, name, value[:args.max_rows].copy())
        test = (common.base.make_random_mask(schema, config['test_rate'], seed)
                if args.task == 'single-mask' else np.zeros_like(schema.observed_mask, dtype=bool))
        bundle = common.split_data(schema, test)
        model_seed = seed + config['single_mask_model_seed_offset']
        raw, uncertainty, logs, trace = suite_core.predict(bundle, model_seed, variant='full')
        projected, diagnostics = suite_core.project(bundle, raw, variant='full')
        csv = out / 'completed_source_units.csv'
        common.export_frame(bundle, projected).to_csv(csv, index=False, float_format='%.17g')
        reread = pd.read_csv(csv, float_precision='round_trip')
        physical = reread[schema.features].to_numpy(float) / bundle.transforms.percent_divisor.to_numpy()[None,:]
        normalized = common.to_normalized(bundle, physical)
        fixed_error = float(np.max(np.abs(reread[schema.features].to_numpy(float)[bundle.fixed_mask]
                                      - bundle.original_values[bundle.fixed_mask]), initial=0.0))
        if fixed_error != 0.0:
            raise AssertionError('Export changed a fixed observation')
        scores = fields.evaluate_strata(bundle.truth_norm, normalized, test, schema.features,
                                       schema.binary_features, truth_physical=bundle.physical,
                                       pred_physical=physical) if test.any() else []
        pd.DataFrame(scores).to_csv(out/'readback_metrics.csv',index=False)
        common.audit_export(bundle,reread).to_csv(out/'readback_accounting_checks.csv',index=False)
        bundle.transforms.to_csv(out/'preprocessing.csv',index=False,float_format='%.17g')
        np.savez_compressed(out/'prediction.npz',test_mask=test,fixed_mask=bundle.fixed_mask,
                            raw=raw,projected=projected,uncertainty=uncertainty)
        suite_core.save_trace(out/'trace',trace)
    summary = {'status':'completed','task':args.task,'variant':'full','seed':seed,'model_seed':model_seed,
               'rows':len(schema.city),'fields':len(schema.features),'test_cells':int(test.sum()),
               'fixed_observation_max_change':fixed_error,'elapsed_seconds':time.perf_counter()-started,
               'smoke_only':args.max_rows is not None,'manuscript_mean_reproduced':False,
               'scope':'A fresh execution of the final operator; this does not recreate a multi-mask manuscript mean.',
               'input_sha256':digest(input_path),'source_sha256':suite_core.source_hashes(),
               'modules':local_modules,'workbook_sha256':digest(csv)}
    (out/'run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
