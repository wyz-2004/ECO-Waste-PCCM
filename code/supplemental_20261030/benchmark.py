"""E1/E2 corrected, serialized-workbook benchmark; all outputs stay in E:\\waste."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for key in ["TEMP", "TMP", "MPLCONFIGDIR", "JOBLIB_TEMP_FOLDER", "XDG_CACHE_HOME"]:
    os.environ[key] = str(ROOT / "tmp" / "supplemental")
for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools" / "supplemental_pydeps"))
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import common
import fields
import models

OUT = ROOT / "outputs" / "supplemental_20261030"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    sources = [HERE / p for p in ["common.py", "models.py", "fields.py", "benchmark.py"]]
    sources += [ROOT / "code" / p for p in ["ecowaste_core.py", "run_experiment.py", "run_topvenue_method_comparison.py"]]
    return {str(p.relative_to(ROOT)): digest(p) for p in sources}


def _metrics(p, y, mask):
    e = p[mask] - y[mask]
    return {"mae_norm": float(np.mean(abs(e))), "rmse_norm": float(np.sqrt(np.mean(e**2))), "n_cells": int(mask.sum())}


def run(protocols, seeds, methods):
    for name in ["workbooks", "predictions", "diagnostics", "flags", "protocol", "records"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    schema = common.load_schema()
    version = provenance()
    (OUT / "protocol" / "source_hashes.json").write_text(json.dumps(version, indent=2), encoding="utf-8")
    fields.feature_manifest(schema.features, schema.binary_features).to_csv(OUT / "protocol" / "features.csv", index=False)
    for protocol in protocols:
        for seed in seeds:
            mask = (common.base.make_random_mask(schema, .20, seed) if protocol == "legacy_cells"
                    else fields.grouped_mask(schema, .20, seed))
            b = common.split_data(schema, mask)
            np.savez_compressed(OUT / "protocol" / f"{protocol}_{seed}_masks.npz", test=mask, train=b.fixed_mask)
            b.transforms.to_csv(OUT / "protocol" / f"{protocol}_{seed}_preprocessing.csv", index=False)
            manifest = common.preprocessing_manifest(b)
            manifest.update(protocol=protocol, seed=seed, methods=methods)
            (OUT / "protocol" / f"{protocol}_{seed}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            for method in methods:
                slug = method.lower().replace(" ", "_")
                stem = f"{protocol}_{seed}_{slug}"
                record_path = OUT / "records" / f"{stem}.json"
                if record_path.exists():
                    previous = json.loads(record_path.read_text(encoding="utf-8"))
                    if previous.get("source_hashes") == version and previous.get("status") == "complete":
                        print(f"SKIP {stem}", flush=True)
                        continue
                start = time.perf_counter()
                raw, unc, logs = models.predict(b, method, seed + 17)
                projected, _ = common.fixed_projection(b, raw)
                path = OUT / "workbooks" / f"{stem}.csv.gz"
                common.export_frame(b, projected).to_csv(path, index=False, float_format="%.17g", compression="gzip")
                # All reported metrics and closure checks use the actual saved file.
                delivered = pd.read_csv(path, float_precision="round_trip")
                values = delivered[schema.features].to_numpy(float)
                physical = values / b.transforms.percent_divisor.to_numpy()[None, :]
                pred = common.to_normalized(b, physical)
                diag = common.audit_export(b, path)
                diag.to_csv(OUT / "diagnostics" / f"{stem}.csv", index=False)
                delta = float(np.max(np.abs(values[b.fixed_mask] - b.original_values[b.fixed_mask])))
                feasible = diag[diag.feasible]
                if delta != 0 or (feasible.status != "pass").any() or not np.isfinite(pred).all():
                    raise AssertionError(f"Export failed fixed/closure/finiteness checks: {stem}, delta={delta}")
                rows = fields.evaluate_strata(b.truth_norm, pred, mask, schema.features, schema.binary_features,
                                              truth_physical=b.physical, pred_physical=physical)
                groups = fields.evaluate_categories(b.physical, physical, mask, schema.features)
                # Quantify review routing without removing these cells from primary scores.
                review_mask = np.zeros_like(mask)
                for group, js in common.closure_groups(schema.features).items():
                    bad_rows = diag[(diag.group == group) & (diag.status == "review")].row.to_numpy(int)
                    review_mask[np.ix_(bad_rows, js)] = True
                for j, f in enumerate(schema.features):
                    if f in schema.percent_features:
                        review_mask[:, j] |= (physical[:, j] < -common.TOL) | (physical[:, j] > 1 + common.TOL)
                safe = mask & ~review_mask
                metric = _metrics(pred, b.truth_norm, mask)
                metric.update({"review_test_cells": int((mask & review_mask).sum()),
                               "coverage": float(safe.sum() / mask.sum()),
                               "review_rate": float((mask & review_mask).sum() / mask.sum()),
                               "max_fixed_change_source_units": delta,
                               "feasible_groups": int(diag.feasible.sum()),
                               "infeasible_groups": int((~diag.feasible).sum()),
                               "feasible_failures": int(((diag.status != "pass") & diag.feasible).sum()),
                               "max_feasible_closure_error": float(feasible.closure_error.max()),
                               "all_group_mean_closure_error": float(diag.closure_error.mean())})
                for k, value in _metrics(pred, b.truth_norm, safe).items():
                    metric["common_feasible_" + k] = value
                capped = _metrics(np.clip(pred, -8, 8), np.clip(b.truth_norm, -8, 8), mask)
                metric.update({"capped8_sensitivity_"+k:v for k,v in capped.items()})
                percent = mask & np.array([f in schema.percent_features and f not in schema.binary_features for f in schema.features])[None,:]
                metric["continuous_percent_mae_points"] = float(100 * np.mean(abs(pred * 0 + physical - b.physical)[percent]))
                np.savez_compressed(OUT / "predictions" / f"{stem}.npz", raw=raw, delivered=pred, uncertainty=unc)
                if method == "Ours-L2":
                    common.cell_flags(b, pred, diagnostics=diag).to_csv(OUT / "flags" / f"{stem}.csv.gz", index=False, compression="gzip")
                result = dict(status="complete", protocol=protocol, seed=seed, method=method,
                              source_hashes=version, workbook=str(path.relative_to(ROOT)), workbook_sha256=digest(path),
                              elapsed_seconds=time.perf_counter()-start, metrics=metric, strata=rows,
                              categories=groups, selection=logs)
                record_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
                print(f"DONE {stem} {result['elapsed_seconds']:.1f}s NMAE={metric['mae_norm']:.6f} NRMSE={metric['rmse_norm']:.6f} infeasible={metric['infeasible_groups']}", flush=True)
    summarize()


def summarize():
    records = [json.loads(p.read_text(encoding="utf-8")) for p in (OUT / "records").glob("*.json")]
    main, strata, cats, logs = [], [], [], []
    for r in records:
        if r.get("status") != "complete":
            continue
        key = {k:r[k] for k in ["protocol", "seed", "method"]}
        main.append({**key, **r["metrics"], "elapsed_seconds":r["elapsed_seconds"]})
        strata.extend([{**key, **s} for s in r["strata"]])
        cats.extend([{**key, **s} for s in r["categories"]])
        logs.extend([{**key, **s} for s in r["selection"]])
    tables = OUT / "tables"
    tables.mkdir(exist_ok=True)
    for name, rows in [("main",main),("strata",strata),("categories",cats)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(tables / f"{name}_by_seed.csv", index=False)
        if frame.empty:
            continue
        keys = ["protocol", "method"] + (["stratum"] if name=="strata" else ["original_field"] if name=="categories" else [])
        fields.summarize_strata(frame, keys).to_csv(tables / f"{name}_summary.csv", index=False)
    (tables / "selection_logs.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    frame = pd.DataFrame(strata)
    paired = []
    rng = np.random.default_rng(20261030)
    for protocol in frame.protocol.unique():
        for stratum in ["all", "continuous", "binary"]:
            subset = frame[(frame.protocol==protocol)&(frame.stratum==stratum)]
            for ours in ["Ours-L1", "Ours-L2"]:
                for baseline in models.METHODS:
                    if baseline.startswith("Ours"):
                        continue
                    for metric in ["mae_norm", "rmse_norm", "macro_mae_norm", "macro_rmse_norm"]:
                        a = subset[subset.method==ours].set_index("seed")[metric]
                        other = subset[subset.method==baseline].set_index("seed")[metric]
                        p = pd.concat([a.rename("ours"),other.rename("baseline")],axis=1).dropna()
                        if p.empty:
                            continue
                        diff = (p.ours-p.baseline).to_numpy()
                        boot = rng.choice(diff,size=(5000,len(diff)),replace=True).mean(axis=1)
                        paired.append(dict(protocol=protocol,stratum=stratum,ours=ours,baseline=baseline,metric=metric,
                                           seeds=len(diff),mean_difference=float(diff.mean()),ci95_low=float(np.quantile(boot,.025)),
                                           ci95_high=float(np.quantile(boot,.975)),wins=int((diff<0).sum()),losses=int((diff>0).sum()),ties=int((diff==0).sum()),
                                           bootstrap_unit="shared masking seed; dependent same-city draws; descriptive interval, no multiplicity-adjusted significance claim"))
    pd.DataFrame(paired).to_csv(tables / "paired_differences.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["legacy_cells","source_grouped","both"],default="both")
    parser.add_argument("--seed-count", type=int,default=10)
    parser.add_argument("--methods", nargs="*",default=models.METHODS)
    parser.add_argument("--summarize-only",action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        summarize()
    else:
        run(["legacy_cells","source_grouped"] if args.protocol=="both" else [args.protocol],common.SEEDS[:args.seed_count],args.methods)
