"""Frozen Consensus city-component and cross-mechanism reruns.

Historical comparator exports are retained with exact source/hash provenance;
every Full/Consensus result is newly fitted and exported in this suite.
"""
from __future__ import annotations
from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "tmp/consensus_suite_20261202/city"
TMP.mkdir(parents=True, exist_ok=True)
for k in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "JOBLIB_TEMP_FOLDER"):
    os.environ[k] = str(TMP)
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "tools/supplemental_pydeps"), str(ROOT / "tools/ems_figure_pydeps"),
               str(ROOT / "code/supplemental_20261030"), str(ROOT / "code")]
import argparse, copy, hashlib, json, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import common, models, fields
import run_topvenue_method_comparison as old
import suite_core as core
from ablation_controls import VARIANT_DEFINITIONS, assert_log_intervention

SEEDS = [11, 23, 37, 53, 71]
BASELINES = ["GAIN-style", "MIWAE-style", "VIME-style", "XGBoost-adapter", "LightGBM-adapter",
             "NGBoost-adapter", "DeepForest-style", "SAITS-style", "TabImpute (2025)"]
BASE = ROOT / "outputs/consensus_suite_20261202"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def sources():
    paths = [Path(__file__), Path(core.__file__), Path(__file__).with_name("ablation_controls.py"),
             ROOT / "code/model_improvement_20261202/nrmse_v5/newconsensus.py",
             ROOT / "code/ecowaste_core.py", ROOT / "code/run_experiment.py",
             ROOT / "code/run_topvenue_method_comparison.py"]
    paths += [ROOT / "code/supplemental_20261030" / x for x in ("common.py", "models.py", "fields.py")]
    paths += [ROOT / "data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def settings(task):
    if task == "ablation":
        return [(f"seed_{seed}", seed, None, None) for seed in SEEDS]
    return [(f"{mech}_{split}_{seed}", seed, mech, split)
            for seed in SEEDS for mech in ("MNAR", "MCAR", "MAR") for split in ("IS", "OOS")]


def get_mask(schema, task, seed, mechanism, split):
    if task == "ablation":
        return common.base.make_random_mask(schema, .20, seed)
    return old.mechanism_mask(schema, mechanism, split, seed)


def baseline_paths(stem, method):
    if method == "TabImpute (2025)":
        base = ROOT / "outputs/recent_models_20261202/tabimpute_ranking"
        return base / "records" / f"{stem}.json", base / "workbooks" / f"{stem}_tabimpute.csv.gz"
    base = ROOT / "outputs/rerun_20261202/ranking"
    slug = method.lower().replace(" ", "_")
    return base / "records" / f"{stem}_{slug}.json", base / "workbooks" / f"{stem}_{slug}.csv.gz"


def prepare(task):
    out = BASE / task
    for name in ("protocol", "predictions", "workbooks", "diagnostics", "records", "tables", "validation"):
        (out / name).mkdir(parents=True, exist_ok=True)
    if (out / "protocol/frozen_plan.json").exists():
        check_plan(task)
        return
    schema = common.load_schema()
    manifest = []
    for stem, seed, mechanism, split in settings(task):
        mask = get_mask(schema, task, seed, mechanism, split)
        b = common.split_data(schema, mask)
        prior = (ROOT / f"outputs/supplemental_20261030/protocol/legacy_cells_{seed}_masks.npz"
                 if task == "ablation" else ROOT / f"outputs/rerun_20261202/ranking/protocol/{stem}.npz")
        old_masks = np.load(prior)
        assert np.array_equal(mask, old_masks["test" if task == "ablation" else "test_mask"])
        path = out / "protocol" / f"{stem}.npz"
        np.savez_compressed(path, test_mask=mask, fixed_mask=b.fixed_mask)
        tr = out / "protocol" / f"{stem}_transforms.csv"
        b.transforms.to_csv(tr, index=False, float_format="%.17g")
        manifest.extend({"path": str(x.relative_to(ROOT)), "sha256": sha(x)} for x in (path, tr))
        if task == "ranking":
            for method in BASELINES:
                rec, wb = baseline_paths(stem, method)
                manifest.extend({"path": str(x.relative_to(ROOT)), "sha256": sha(x),
                                 "role": "unchanged comparator reference", "method": method} for x in (rec, wb))
    plan = {"task": task, "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": SEEDS, "variants": VARIANT_DEFINITIONS if task == "ablation" else {"full": VARIANT_DEFINITIONS["full"]},
            "comparators": [] if task == "ablation" else BASELINES,
            "source_hashes": sources(), "input_manifest": manifest,
            "expected_new_runs": 45 if task == "ablation" else 30,
            "expected_competition_exports": 45 if task == "ablation" else 300,
            "model_seed_offset": 17, "fixed_fusion_weight": .5, "truth_clipping": False,
            "metric_primary": "continuous pooled NMAE and NRMSE; all-encoded measures preserved separately",
            "ranking_report": "Original all-cell rank for comparison; continuous rank separately; ten-method rank sum 55",
            "no_test_tuning": True, "same_mask_as_historical_comparators": True,
            "scope": "OOS is the original partial row-targeted stress mask, not completely unseen cities.",
            "old_ours_rows": "excluded: only newly fitted Full Consensus is reported as Ours",
            "no_si_rank30": "omitted entirely; alpha fixed to one, zero SoftImpute executions"}
    dump(out / "protocol/frozen_plan.json", plan)
    (out / "protocol/frozen_plan.sha256").write_text(sha(out / "protocol/frozen_plan.json"), encoding="ascii")
    print(f"FROZEN {task}: {plan['expected_new_runs']} new runs", flush=True)


def check_plan(task):
    out = BASE / task
    path = out / "protocol/frozen_plan.json"
    assert sha(path) == (out / "protocol/frozen_plan.sha256").read_text()
    plan = json.loads(path.read_text(encoding="utf8"))
    assert plan["source_hashes"] == sources(), "Frozen source changed"
    for row in plan["input_manifest"]:
        assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    return plan


def score(bundle, values, diag):
    physical = values / bundle.transforms.percent_divisor.to_numpy()[None, :]
    pred = common.to_normalized(bundle, physical)
    assert np.isfinite(pred).all()
    rows = fields.evaluate_strata(bundle.truth_norm, pred, bundle.test_mask, bundle.data.features,
                                 bundle.data.binary_features, truth_physical=bundle.physical,
                                 pred_physical=physical)
    allrow = next(x for x in rows if x["stratum"] == "all")
    cont = next(x for x in rows if x["stratum"] == "continuous")
    feasible = diag[diag.feasible]
    metrics = {"nmae": allrow["mae_norm"], "nrmse": allrow["rmse_norm"], "n_cells": allrow["n_cells"],
               "continuous_nmae": cont["mae_norm"], "continuous_nrmse": cont["rmse_norm"],
               "continuous_cells": cont["n_cells"], "feasible_groups": int(diag.feasible.sum()),
               "infeasible_groups": int((~diag.feasible).sum()),
               "feasible_failures": int(((diag.status != "pass") & diag.feasible).sum()),
               "max_feasible_closure_error": float(feasible.closure_error.max()),
               "mean_all_group_closure_error": float(diag.closure_error.mean()),
               "max_fixed_change_source_units": float(np.max(abs(values[bundle.fixed_mask] - bundle.original_values[bundle.fixed_mask])))}
    return pred, metrics, rows


def save_events(path, events):
    arrays, meta = {}, []
    for i, event in enumerate(events):
        meta.append({k: v for k, v in event.items() if k not in ("validation", "fit", "heldout_test")})
        for name in ("validation", "fit", "heldout_test"):
            arrays[f"fold_{i}_{name}"] = event[name]
    np.savez_compressed(path, **arrays)
    return meta


def _predict(bundle, variant, seed):
    # suite_core returns a normalized pre-final-project prediction and an audit
    # trace. The final projection always goes through its variant-aware API.
    result = core.predict(bundle, seed, variant=variant)
    if isinstance(result, dict):
        return result["raw"], result["uncertainty"], result["logs"], result["events"], result.get("arrays", {})
    if len(result) == 5:
        return result
    raw, unc, logs, trace = result
    if isinstance(trace, dict):
        return raw, unc, logs, trace["validation_events"], trace
    return raw, unc, logs, trace, {}


def run(task, selected_seeds=None):
    plan = check_plan(task)
    out, schema = BASE / task, common.load_schema()
    variants = list(VARIANT_DEFINITIONS) if task == "ablation" else ["full"]
    for stem, seed, mechanism, split in settings(task):
        if selected_seeds is not None and seed not in selected_seeds:
            continue
        mask = np.load(out / "protocol" / f"{stem}.npz")["test_mask"]
        b = common.split_data(schema, mask)
        for variant in variants:
            key = stem + "_" + variant
            rp = out / "records" / f"{key}.json"
            if rp.exists():
                r = json.loads(rp.read_text(encoding="utf8"))
                assert r["source_hashes"] == plan["source_hashes"]
                for asset in r["artifacts"]:
                    assert sha(ROOT / asset["path"]) == asset["sha256"]
                continue
            start = time.perf_counter()
            raw, unc, logs, events, trace = _predict(b, variant, seed+17)
            assert np.isfinite(raw).all() and np.isfinite(unc).all()
            assert_log_intervention(variant, logs)
            projected, _ = core.project(b, raw, variant=variant)
            wp = out / "workbooks" / f"{key}.csv.gz"
            common.export_frame(b, projected).to_csv(wp, index=False, float_format="%.17g", compression="gzip")
            saved = pd.read_csv(wp, float_precision="round_trip")
            values = saved[schema.features].to_numpy(float)
            diag = common.audit_export(b, wp)
            dp = out / "diagnostics" / f"{key}.csv"
            diag.to_csv(dp, index=False)
            pred, metrics, strata = score(b, values, diag)
            assert metrics["max_fixed_change_source_units"] == 0
            assert variant == "no_joint_projection" or metrics["feasible_failures"] == 0
            pp = out / "predictions" / f"{key}.npz"
            np.savez_compressed(pp, raw=raw, delivered=pred, uncertainty=unc,
                                **trace.get("components", {}))
            saved_trace = core.save_trace(out / "traces" / key, trace)
            ep = out / "protocol" / f"{key}_internal_splits.npz"
            eventmeta = save_events(ep, events)
            r = {"status": "complete", "seed": seed, "model_seed": seed+17, "variant": variant,
                 "method": "Ours" if variant == "full" else variant, "mechanism": mechanism, "split": split,
                 "definition": VARIANT_DEFINITIONS[variant], "metrics": metrics, "strata": strata,
                 "selection": logs, "internal_splits": eventmeta, "source_hashes": plan["source_hashes"],
                 "workbook": str(wp.relative_to(ROOT)), "elapsed_seconds": time.perf_counter()-start,
                 "artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in (wp, pp, ep, dp)] + list(saved_trace.values()),
                 "new_model_fit": True, "expected_closure_failures": variant == "no_joint_projection"}
            dump(rp, r)
            print(f"DONE {task} {key} {r['elapsed_seconds']:.2f}s continuous={metrics['continuous_nmae']:.6f}/{metrics['continuous_nrmse']:.6f} feasible_fail={metrics['feasible_failures']}", flush=True)
    if all((out / "records" / f"{stem}_{variant}.json").exists()
           for stem, _, _, _ in settings(task) for variant in variants):
        verify(task)


def verify(task):
    plan = check_plan(task)
    out, schema = BASE / task, common.load_schema()
    variants = list(VARIANT_DEFINITIONS) if task == "ablation" else ["full"]
    records, checks, maxdiff = [], [], 0.
    for stem, seed, mechanism, split in settings(task):
        mask = np.load(out / "protocol" / f"{stem}.npz")["test_mask"]
        b = common.split_data(schema, mask)
        for variant in variants:
            key = stem + "_" + variant
            rp = out / "records" / f"{key}.json"
            r = json.loads(rp.read_text(encoding="utf8"))
            assert r["source_hashes"] == plan["source_hashes"] and r["new_model_fit"] is True
            for asset in r["artifacts"]:
                assert sha(ROOT / asset["path"]) == asset["sha256"]
            values = pd.read_csv(ROOT / r["workbook"], float_precision="round_trip")[schema.features].to_numpy(float)
            diag = common.audit_export(b, ROOT / r["workbook"])
            pred, metrics, strata = score(b, values, diag)
            delta = max(abs(metrics[k] - r["metrics"][k]) for k in metrics)
            maxdiff = max(maxdiff, delta)
            assert delta < 1e-11 and metrics["max_fixed_change_source_units"] == 0
            assert variant == "no_joint_projection" or metrics["feasible_failures"] == 0
            z = np.load(out / "predictions" / f"{key}.npz")
            assert np.array_equal(z["delivered"], pred)
            folds = np.load(out / "protocol" / f"{key}_internal_splits.npz")
            for i in range(len(r["internal_splits"])):
                train, val, test = [folds[f"fold_{i}_{x}"] for x in ("fit", "validation", "heldout_test")]
                assert not np.any(train & test) and not np.any(val & test)
                assert np.all(train[val]) if variant == "no_crossfit" else not np.any(train & val)
            assert_log_intervention(variant, r["selection"])
            records.append(r)
            checks.append({"key": key, "metric_max_absolute_error": delta,
                           "saved_csv_exact": True, "outer_fit_overlap": 0,
                           "feasible_failures": metrics["feasible_failures"]})
        if task == "ranking":
            for method in BASELINES:
                rp, wb = baseline_paths(stem, method)
                r = json.loads(rp.read_text(encoding="utf8"))
                expected = r["workbook_sha256"]
                assert sha(wb) == expected
                values = pd.read_csv(wb, float_precision="round_trip")[schema.features].to_numpy(float)
                diag = common.audit_export(b, wb)
                pred, metrics, strata = score(b, values, diag)
                previous_all = next(x for x in r["strata"] if x["stratum"] == "all")
                assert abs(metrics["nmae"]-previous_all["mae_norm"]) < 1e-11
                assert abs(metrics["nrmse"]-previous_all["rmse_norm"]) < 1e-11
                assert metrics["max_fixed_change_source_units"] == 0 and metrics["feasible_failures"] == 0
                records.append({"method": method, "seed": seed, "mechanism": mechanism, "split": split,
                                "metrics": metrics, "variant": "unchanged_comparator",
                                "source_record": str(rp.relative_to(ROOT)), "source_record_sha256": sha(rp),
                                "workbook": str(wb.relative_to(ROOT)), "workbook_sha256": sha(wb), "strata": strata})
    if task == "ablation":
        frame = pd.DataFrame([{"seed": r["seed"], "variant": r["variant"], **r["metrics"]} for r in records])
        frame.to_csv(out / "tables/by_seed.csv", index=False)
        agg = frame.groupby("variant").agg(["mean", "std"])
        agg.columns = [f"{x}_{y}" for x, y in agg.columns]
        agg.to_csv(out / "tables/summary.csv")
        full = frame[frame.variant == "full"].set_index("seed")
        paired = []
        for variant in variants:
            if variant == "full":
                continue
            v = frame[frame.variant == variant].set_index("seed")
            for metric in ("nmae", "nrmse", "continuous_nmae", "continuous_nrmse"):
                diff = v[metric]-full[metric]
                paired.append({"variant": variant, "metric": metric, "difference_variant_minus_full": float(diff.mean()),
                               "seeds": len(diff), "full_lower_seeds": int((diff > 0).sum()),
                               "full_higher_seeds": int((diff < 0).sum())})
        pd.DataFrame(paired).to_csv(out / "tables/paired_differences.csv", index=False)
    else:
        dump(out / "tables/verified_comparison_records.json", records)
        frame = pd.DataFrame([{"seed": r["seed"], "method": r["method"], "mechanism": r["mechanism"],
                               "split": r["split"], **r["metrics"]} for r in records])
        assert len(frame) == 300 and set(frame.method) == set(BASELINES+["Ours"])
        frame.to_csv(out / "tables/by_seed.csv", index=False)
        metrics = ["nmae", "nrmse", "continuous_nmae", "continuous_nrmse"]
        grouped = frame.groupby(["method", "mechanism", "split"], as_index=False)[metrics].mean()
        grouped.to_csv(out / "tables/setting_summary.csv", index=False)
        ranks = []
        for (mech, split), g in grouped.groupby(["mechanism", "split"]):
            assert len(g) == 10
            for metric in metrics:
                rr = rankdata(g[metric].to_numpy(), method="average")
                assert rr.sum() == 55
                ranks.extend({"mechanism": mech, "split": split, "metric": metric, "method": m, "rank": float(r)}
                             for m, r in zip(g.method, rr))
        rf = pd.DataFrame(ranks)
        rf.to_csv(out / "tables/ranks_by_setting.csv", index=False)
        average = grouped.groupby("method")[metrics].mean()
        for tag, ms in (("all", ["nmae", "nrmse"]), ("continuous", ["continuous_nmae", "continuous_nrmse"])):
            av = average.copy()
            av["rank"] = rf[rf.metric.isin(ms)].groupby("method")["rank"].mean()
            assert np.isclose(av["rank"].sum(), 55)
            av.sort_values("rank").to_csv(out / "tables" / f"aggregate_ranking_{tag}.csv")
        seedranks = []
        for (mech, split, seed), g in frame.groupby(["mechanism", "split", "seed"]):
            assert len(g) == 10
            for metric in metrics:
                rr = rankdata(g[metric].to_numpy(), method="average")
                assert rr.sum() == 55
                seedranks.extend({"mechanism": mech, "split": split, "seed": int(seed), "metric": metric,
                                  "method": m, "rank": float(r)} for m, r in zip(g.method, rr))
        pd.DataFrame(seedranks).to_csv(out / "tables/ranks_by_seed.csv", index=False)
    result = {"status": "passed", "newly_fitted_exports": len(checks),
              "expected_newly_fitted_exports": plan["expected_new_runs"],
              "total_comparison_records": len(records), "max_metric_absolute_error": maxdiff,
              "checks": checks, "source_hashes": plan["source_hashes"],
              "old_ours_rows_present": False, "all_new_consensus_full": True,
              "raw_and_uncertainty_saved": True, "truth_clipped": False,
              "all_controlled_paths_under_workspace": True}
    dump(out / "validation/final_verification.json", result)
    print(f"VERIFIED {task} {len(checks)} new fits; {len(records)} comparison records", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["ablation", "ranking"])
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.prepare:
            prepare(args.task)
        elif args.verify:
            verify(args.task)
        else:
            run(args.task, args.seeds)
