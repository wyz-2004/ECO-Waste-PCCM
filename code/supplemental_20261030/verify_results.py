"""Independent read-back verification of E1/E2 and E3 result artifacts.

Does not call the experiment's scoring, projection or masking functions. The
frozen legacy schema loader is reused only to recover original numeric cells and
column identities. All metrics are recomputed from serialized CSV outputs.
Incomplete runs are reported as pending, never as successful complete runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "supplemental_20261030"
for key in ["TEMP", "TMP", "MPLCONFIGDIR", "JOBLIB_TEMP_FOLDER", "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX"]:
    os.environ[key] = str(ROOT / "tmp" / "supplemental_verification")
for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import common

SEEDS = [11, 23, 37, 53, 71, 89, 107, 131, 149, 173]
METHODS = ["Median", "KNN", "MICE", "MissForest", "SoftImpute", "SoftImpute-rank30",
           "Low-rank SVD", "GAIN-style", "DeepForest-style", "SAITS-style", "Tuned DAE", "Ours-L1", "Ours-L2"]
QUEUES = ["random", "uncertainty-only", "P-delta", "constraint-only", "no-evidence", "full"]
TOL = 1e-10
FAILURES: list[dict] = []
PENDING: list[dict] = []
COUNTERS: dict[str, int] = {}


def check(condition, context, detail):
    if not bool(condition):
        FAILURES.append({"context": str(context), "detail": str(detail)})
    return bool(condition)


def count(name, amount=1):
    COUNTERS[name] = COUNTERS.get(name, 0) + amount


def close(actual, expected, context, detail, atol=2e-11, rtol=2e-11):
    a, b = np.asarray(actual), np.asarray(expected)
    okay = a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
    if not okay:
        difference = float(np.nanmax(abs(a-b))) if a.shape == b.shape and a.size else "shape mismatch"
        check(False, context, f"{detail}; max_abs_difference={difference}")
    return okay


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_source(name):
    # Source manifests are generated on Windows; keep verification portable.
    path = (ROOT / name.replace("\\", "/")).resolve()
    if ROOT.resolve() != path and ROOT.resolve() not in path.parents:
        raise ValueError("artifact path escapes workspace")
    return path


def verify_hashes(hashes, context, stale_is_pending=False):
    valid = True
    for name, expected in hashes.items():
        path = relative_source(name)
        okay = path.is_file() and sha(path) == expected
        if not okay:
            valid = False
            if stale_is_pending:
                PENDING.append({"context": str(context), "detail": f"stale/missing source {name}"})
            else:
                check(False, context, f"source missing or SHA256 mismatch: {name}")
        else:
            count("source_hashes_checked")
    return valid


def legacy_mask(observed, seed, rate=.20):
    eligible = observed.copy()
    eligible[:, observed.sum(axis=0) < 20] = False
    return eligible & (np.random.default_rng(seed).random(observed.shape) < rate)


def source_groups(features, encoded_only=False):
    groups = {}
    for j, f in enumerate(features):
        if not encoded_only or "::" in f:
            groups.setdefault(f.split("::", 1)[0], []).append(j)
    return groups


def grouped_mask(observed, features, seed):
    rng = np.random.default_rng(seed)
    result = np.zeros_like(observed)
    for js in source_groups(features).values():
        complete = observed[:, js].all(axis=1)
        if complete.sum() >= 20:
            rows = complete & (rng.random(observed.shape[0]) < .20)
            result[np.ix_(rows, js)] = True
    return result


def coordinates(original, train, features, percentages):
    """Independently fit the declared training-only preprocessing contract."""
    p = original.shape[1]
    divisor, logged, centre, scale = np.ones(p), np.zeros(p, bool), np.zeros(p), np.ones(p)
    transformed = original.copy()
    for j, feature in enumerate(features):
        visible = original[train[:, j], j]
        if feature in percentages and visible.size and np.percentile(visible, 95) > 1.5:
            divisor[j] = 100.
        logged[j] = bool(feature not in percentages and visible.size and visible.min() >= 0
                         and np.percentile(visible, 95) > 1000)
        transformed[:, j] = np.log1p(original[:, j]) if logged[j] else original[:, j]/divisor[j]
        fit = transformed[train[:, j], j]
        fit = fit[np.isfinite(fit)]
        centre[j] = np.median(fit) if fit.size else 0.
        scale[j] = np.percentile(fit, 75)-np.percentile(fit, 25) if fit.size else 1.
        if not np.isfinite(scale[j]) or scale[j] <= 1e-9:
            scale[j] = np.std(fit) if fit.size else 1.
        if not np.isfinite(scale[j]) or scale[j] <= 1e-9:
            scale[j] = 1.
    return dict(divisor=divisor, logged=logged, centre=centre, scale=scale,
                truth=(transformed-centre)/scale, physical_truth=original/divisor[None, :])


def normalized(source_values, c):
    physical = source_values/c["divisor"][None, :]
    latent = physical.copy()
    latent[:, c["logged"]] = np.log1p(physical[:, c["logged"]])
    return (latent-c["centre"])/c["scale"], physical


def metrics(pred, truth, mask, macro=False):
    if not mask.any():
        return dict(mae_norm=np.nan, rmse_norm=np.nan, n_cells=0,
                    **(dict(macro_mae_norm=np.nan, macro_rmse_norm=np.nan) if macro else {}))
    if not np.isfinite(pred[mask]).all() or not np.isfinite(truth[mask]).all():
        raise ValueError("scored cell contains non-finite prediction or truth")
    error = pred[mask]-truth[mask]
    result = dict(mae_norm=float(np.mean(abs(error))), rmse_norm=float(np.sqrt(np.mean(error**2))), n_cells=int(mask.sum()))
    if macro:
        column_mae, column_rmse = [], []
        for j in np.flatnonzero(mask.any(axis=0)):
            e = pred[mask[:, j], j]-truth[mask[:, j], j]
            column_mae.append(np.mean(abs(e)))
            column_rmse.append(np.sqrt(np.mean(e**2)))
        result.update(macro_mae_norm=float(np.mean(column_mae)), macro_rmse_norm=float(np.mean(column_rmse)))
    return result


def binary_metrics(y, pred):
    if not y.size:
        return {k: np.nan for k in ["brier", "log_loss", "accuracy", "f1"]}
    if not np.isin(y, [0, 1]).all() or np.any(pred < -TOL) or np.any(pred > 1+TOL):
        raise ValueError("binary metric uses invalid truth/probability")
    prob = np.clip(pred, 0, 1)
    pp = np.clip(prob, 1e-12, 1-1e-12)
    hard, actual = prob >= .5, y == 1
    tp, fp, fn = (int(np.sum(a)) for a in [hard & actual, hard & ~actual, ~hard & actual])
    return dict(brier=float(np.mean((prob-y)**2)), log_loss=float(-np.mean(y*np.log(pp)+(1-y)*np.log1p(-pp))),
                accuracy=float(np.mean(hard == actual)), f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)


def semantic(feature, binary):
    f = feature.lower()
    if "::" in feature or feature in binary:
        return "binary"
    if f.startswith("composition_msw_"):
        return "composition"
    if f.startswith("waste_treatment_") or f == "waste_uncollected_percent":
        return "treatment"
    if f.startswith("separation_"):
        return "separation"
    if "coverage" in f or f.startswith("waste_collection_"):
        return "coverage"
    if any(s in f for s in ["budget", "cost", "expenditure", "revenue", "fee", "tariff"]):
        return "cost"
    if f.startswith(("msw_total_", "population_", "non_msw_")) or f == "gdp":
        return "generation"
    return "other_continuous"


def closure_groups(features):
    return {g: js for g, js in {
        "composition": [j for j,f in enumerate(features) if f.startswith("composition_msw_") and f.endswith("_percent")],
        "separation": [j for j,f in enumerate(features) if f.startswith("separation_breakdown_") and f.endswith("_percent")],
        "treatment": [j for j,f in enumerate(features) if (f.startswith("waste_treatment_") and f.endswith("_percent")) or f == "waste_uncollected_percent"],
    }.items() if len(js) >= 3}


def verify_closure(physical, physical_truth, train, features, saved_diag, context):
    """Independent feasibility and exported-value calculation for every group."""
    review = np.zeros_like(train)
    values, feasible_count, infeasible_count, max_error = [], 0, 0, 0.
    table = saved_diag.set_index(["row", "group"]) if saved_diag is not None else None
    expected_rows = physical.shape[0]*len(closure_groups(features))
    if table is not None:
        check(len(table) == expected_rows and not table.index.duplicated().any(), context, "complete unique row/group diagnostics")
    for group, js in closure_groups(features).items():
        for i in range(physical.shape[0]):
            fixed = train[i, js]
            original_fixed = physical_truth[i, js][fixed]
            remaining = 1-float(original_fixed.sum())
            free = int((~fixed).sum())
            fixed_bad = np.any(~np.isfinite(original_fixed)) or np.any(original_fixed < -TOL) or np.any(original_fixed > 1+TOL)
            feasible = bool(not fixed_bad and remaining >= -TOL and remaining <= free+TOL)
            block = physical[i, js]
            closure = float(abs(block.sum()-1))
            bound = float(max(0., float(-block.min()), float(block.max()-1)))
            delta = float(np.max(abs(block[fixed]-original_fixed))) if fixed.any() else 0.
            passed = feasible and closure <= TOL and bound <= TOL and delta <= TOL
            if feasible:
                feasible_count += 1
                max_error = max(max_error, closure)
                check(passed, context, f"feasible exported group failed: row{i}/{group}")
            else:
                infeasible_count += 1
                review[i, js] = True
            if table is not None and (i, group) in table.index:
                stored = table.loc[(i, group)]
                check(bool(stored.feasible) == feasible, context, f"feasibility label row{i}/{group}")
                check(stored.status == ("pass" if passed else "review"), context, f"review status row{i}/{group}")
                close(stored.closure_error, closure, context, f"serialized closure error row{i}/{group}")
                close(stored.max_fixed_change, delta, context, f"serialized fixed delta row{i}/{group}")
            values.append(closure)
    count("exported_group_checks", expected_rows)
    return review, dict(feasible_groups=feasible_count, infeasible_groups=infeasible_count,
                        max_feasible_closure_error=max_error, all_group_mean_closure_error=float(np.mean(values)))


def verify_strata(record, pred, truth, physical, physical_truth, test, features, binary, context):
    binary_cols = np.array([f in binary or "::" in f for f in features])
    one_hot = np.array(["::" in f for f in features])
    classes = np.array([semantic(f, binary) for f in features])
    selectors = {"all": np.ones(len(features), bool), "continuous": ~binary_cols, "binary": binary_cols,
                 "one_hot": one_hot, "native_binary": binary_cols & ~one_hot}
    selectors.update({g: classes == g for g in ["composition", "treatment", "separation", "generation", "coverage", "cost", "other_continuous"]})
    stored = {r["stratum"]: r for r in record["strata"]}
    check(set(stored) == set(selectors), context, "all requested strata present")
    for name, cols in selectors.items():
        if name not in stored:
            continue
        mask = test & cols[None, :]
        expected = metrics(pred, truth, mask, macro=True)
        expected["n_features"] = int(mask.any(axis=0).sum())
        if name in {"binary", "one_hot", "native_binary"}:
            expected.update(binary_metrics(physical_truth[mask], physical[mask]))
        for key, value in expected.items():
            close(stored[name][key], value, context, f"{name}/{key}")
        count("strata_independently_recomputed")
    check(stored["continuous"]["n_cells"]+stored["binary"]["n_cells"] == stored["all"]["n_cells"], context,
          "continuous/binary cells partition all heldout cells without exclusions")
    groups = source_groups(features, encoded_only=True)
    categories = {r["original_field"]: r for r in record["categories"]}
    expected_fields = set()
    for field, js in groups.items():
        rows = test[:, js].all(axis=1)
        if not rows.any():
            continue
        expected_fields.add(field)
        if not check(field in categories, context, f"missing category-vector metric {field}"):
            continue
        y, prob = physical_truth[rows][:, js], physical[rows][:, js]
        expected = dict(n_rows=int(rows.sum()), n_encoded_columns=len(js),
                        n_unrepresented_category_rows=int((y.sum(axis=1)==0).sum()),
                        exact_vector_accuracy=float(np.mean(np.all((prob>=.5)==(y==1), axis=1))),
                        indicator_brier_sum=float(np.mean(np.sum((np.clip(prob,0,1)-y)**2, axis=1))))
        for key, value in expected.items():
            close(categories[field][key], value, context, f"category {field}/{key}")
        count("category_vector_metrics_recomputed")
    check(set(categories) == expected_fields, context, "no dropped/extra category-vector groups")


def verify_main(schema):
    original = schema.raw_values.to_numpy(float)
    observed = np.isfinite(original)
    features, binary = schema.features, schema.binary_features
    records_checked, workbook_hashes = [], []
    for protocol in ["legacy_cells", "source_grouped"]:
        for seed in SEEDS:
            stem = f"{protocol}_{seed}"
            mask_path = OUT / "protocol" / f"{stem}_masks.npz"
            expected_test = legacy_mask(observed, seed) if protocol == "legacy_cells" else grouped_mask(observed, features, seed)
            if not mask_path.exists():
                PENDING.append({"context": stem, "detail": "mask file not yet present"})
                continue
            with np.load(mask_path) as masks:
                test, train = masks["test"], masks["train"]
            check(np.array_equal(test, expected_test), stem, "frozen mask independently reconstructed from RNG/source observations")
            check(np.array_equal(train, observed & ~test), stem, "same permitted training roles for all methods")
            if protocol == "source_grouped":
                for field, js in source_groups(features, encoded_only=True).items():
                    check(np.all(test[:,js].all(axis=1) == test[:,js].any(axis=1)), stem, f"one-hot siblings fully grouped: {field}")
            c = coordinates(original, train, features, schema.percent_features)
            check(np.isfinite(c["truth"][test]).all(), stem, "all heldout truth finite; no exclusion")
            preprocessing = OUT/"protocol"/f"{stem}_preprocessing.csv"
            if not preprocessing.exists():
                PENDING.append({"context": stem, "detail": "preprocessing table pending"})
                continue
            pp = pd.read_csv(preprocessing, float_precision="round_trip")
            check(pp.feature.tolist() == features, stem, "preprocessing field order")
            for key, column in [("divisor","percent_divisor"),("centre","centre"),("scale","scale"),("logged","log1p")]:
                close(pp[column].to_numpy(), c[key], stem, f"training-only {column}")
            check(np.array_equal(pp.fit_cells.to_numpy(), train.sum(axis=0)), stem, "training counts from frozen masks")
            for method in METHODS:
                slug = method.lower().replace(" ", "_")
                record_stem = f"{stem}_{slug}"
                path = OUT/"records"/f"{record_stem}.json"
                if not path.exists():
                    PENDING.append({"context": record_stem, "detail": "result record pending"})
                    continue
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("status") != "complete":
                    PENDING.append({"context": record_stem, "detail": "record not complete"})
                    continue
                if not verify_hashes(record["source_hashes"], record_stem, stale_is_pending=True):
                    continue
                check((record["protocol"],record["seed"],record["method"]) == (protocol,seed,method), record_stem, "record identity")
                workbook = relative_source(record["workbook"])
                if not check(workbook.is_file(), record_stem, "serialized workbook exists"):
                    continue
                actual_hash = sha(workbook)
                check(actual_hash == record["workbook_sha256"], record_stem, "serialized workbook SHA256 matches record")
                workbook_hashes.append({"path": str(workbook.relative_to(ROOT)), "sha256": actual_hash})
                delivered = pd.read_csv(workbook, float_precision="round_trip")
                values = delivered[features].to_numpy(float)
                check(values.shape == original.shape, record_stem, "delivered full workbook shape")
                check(np.array_equal(values[train], original[train]), record_stem, "fixed observations preserved bit-exactly in source units")
                pred, physical = normalized(values, c)
                check(np.isfinite(pred).all(), record_stem, "all delivered predictions finite including original-missing cells")
                expected = metrics(pred, c["truth"], test)
                diagnostics = OUT/"diagnostics"/f"{record_stem}.csv"
                diag = pd.read_csv(diagnostics, float_precision="round_trip") if check(diagnostics.exists(), record_stem, "diagnostic table exists") else None
                review, group_metrics = verify_closure(physical,c["physical_truth"],train,features,diag,record_stem)
                for j,f in enumerate(features):
                    if f in schema.percent_features:
                        review[:,j] |= (physical[:,j] < -TOL) | (physical[:,j] > 1+TOL)
                    if c["logged"][j]:
                        check(np.all(physical[~train[:,j],j] >= -TOL), record_stem, f"nonnegative free log field {f}")
                safe = test & ~review
                expected.update(group_metrics)
                expected.update(review_test_cells=int((test & review).sum()), coverage=float(safe.sum()/test.sum()),
                                review_rate=float((test & review).sum()/test.sum()), max_fixed_change_source_units=0., feasible_failures=0)
                expected.update({"common_feasible_"+k:v for k,v in metrics(pred,c["truth"],safe).items()})
                expected.update({"capped8_sensitivity_"+k:v for k,v in metrics(np.clip(pred,-8,8),np.clip(c["truth"],-8,8),test).items()})
                percent = test & np.array([f in schema.percent_features and f not in binary for f in features])[None,:]
                expected["continuous_percent_mae_points"] = float(100*np.mean(abs(physical-c["physical_truth"])[percent]))
                for key,value in expected.items():
                    close(record["metrics"][key], value, record_stem, f"primary {key}")
                verify_strata(record,pred,c["truth"],physical,c["physical_truth"],test,features,binary,record_stem)
                prediction_path = OUT/"predictions"/f"{record_stem}.npz"
                if check(prediction_path.exists(), record_stem, "prediction archive exists"):
                    with np.load(prediction_path) as saved:
                        close(saved["delivered"],pred,record_stem,"NPZ delivered array agrees with serialized source-unit CSV")
                        check(saved["raw"].shape == original.shape and saved["uncertainty"].shape == original.shape,record_stem,"raw/uncertainty archive dimensions")
                if method == "Ours-L2":
                    flagpath = OUT/"flags"/f"{record_stem}.csv.gz"
                    if check(flagpath.exists(),record_stem,"per-cell origin/review flags exist"):
                        flags = pd.read_csv(flagpath, float_precision="round_trip")
                        index = pd.MultiIndex.from_arrays([np.repeat(np.arange(original.shape[0]),original.shape[1]), np.tile(features,original.shape[0])])
                        flag_index = pd.MultiIndex.from_frame(flags[["row","feature"]])
                        check(len(flags)==original.size and flag_index.equals(index),record_stem,"flags cover every row/field exactly once in workbook order")
                        check(np.array_equal(flags.fixed.to_numpy().reshape(original.shape),train),record_stem,"per-cell observed/imputed origin matches fixed mask")
                        check(np.array_equal(flags.imputed.to_numpy().reshape(original.shape),~train),record_stem,"per-cell imputation flags match complement")
                        count("per_cell_flags_checked",len(flags))
                records_checked.append(record_stem)
                count("main_records_verified")
    return {"expected_records":260,"verified_records":len(records_checked),"workbook_hashes":workbook_hashes,
            "metrics_source":"actual gzip CSV, float_precision=round_trip; independent training-only transforms and scoring",
            "test_isolation_check":"every method scored against the same independently reconstructed frozen test mask",
            "all_cell_evaluation":"all original heldout cells retained in primary metrics; feasible-only scores checked separately"}


def audit_metric_names(pred,truth,mask):
    m = metrics(pred,truth,mask)
    return {"nmae":m["mae_norm"],"nrmse":m["rmse_norm"]}


def verify_audit(schema):
    folder = OUT/"audit"
    manifest_path = folder/"run_manifest.json"
    if not manifest_path.exists():
        PENDING.append({"context":"E3","detail":"run manifest pending"})
        return {"status":"pending"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not verify_hashes(manifest["source_sha256"],"E3",stale_is_pending=True):
        return {"status":"pending_stale_sources"}
    completed = bool(manifest.get("finished_at_utc") or (
        manifest.get("merged_at_utc") and len(manifest.get("per_seed_manifests",{})) == 5
        and all(m.get("finished_at_utc") for m in manifest["per_seed_manifests"].values())))
    if not completed:
        PENDING.append({"context":"E3","detail":"run has not recorded completion; partial checkpoints not treated as final evidence"})
        return {"status":"pending","finished_seeds":len(list(folder.glob("masks_seed*.npz")))}
    check(manifest.get("source_unchanged_during_run") is True,"E3","sources unchanged during completed run")
    for seed_name, per_seed in manifest.get("per_seed_manifests",{}).items():
        verify_hashes(per_seed["source_sha256"],f"E3 seed{seed_name} manifest")
        check(per_seed.get("source_unchanged_during_run") is True,f"E3 seed{seed_name}","sources unchanged during seed run")
    frame = pd.read_csv(folder/"audit_by_seed.csv",float_precision="round_trip")
    choices = pd.read_csv(folder/"selected_cells.csv",float_precision="round_trip")
    check(len(frame)==260,"E3","expected 5*(6+7)*4=260 metric rows")
    check(len(choices)==3900,"E3","expected 5*(6+7)*60=3900 reveal records")
    reveal_count=manifest.get("reveal_records",sum(m.get("reveal_records",0) for m in manifest.get("per_seed_manifests",{}).values()))
    check(manifest.get("result_rows")==len(frame) and reveal_count==len(choices),"E3","manifest row counts")
    check(not frame.duplicated(["seed","protocol","strategy","budget"]).any(),"E3","unique trajectory/budget rows")
    check(not choices.duplicated(["seed","protocol","strategy","row","feature"]).any(),"E3","no repeated reveal within a trajectory")
    check((frame.evidence_enabled == False).all() and (choices.evidence_enabled == False).all(),"E3","saved small-budget evidence gate inactive")
    for metric_name in ["nmae","nrmse"]:
        delta = frame[f"total_gain_{metric_name}"]-frame[f"pool_removal_{metric_name}"]-frame[f"same_remaining_refit_{metric_name}"]
        close(delta,np.zeros(len(frame)),"E3",f"independent {metric_name} decomposition arithmetic",atol=1e-12,rtol=0)
        close(frame[f"decomposition_error_{metric_name}"],delta,"E3",f"saved {metric_name} decomposition error",atol=1e-12,rtol=0)
        close(frame[f"initial_{metric_name}"]-frame[f"remaining_{metric_name}"],frame[f"total_gain_{metric_name}"],"E3",f"{metric_name} total gain arithmetic")
    original = schema.raw_values.to_numpy(float)
    observed = np.isfinite(original)
    features = schema.features
    feature_index = {f:j for j,f in enumerate(features)}
    terminal_hashes, independently_scored_rows = [], 0
    for seed in SEEDS[:5]:
        seed_folder = folder/f"seed_{seed}" if (folder/f"seed_{seed}").is_dir() else folder
        path = seed_folder/f"masks_seed{seed}.npz"
        if not check(path.exists(),f"E3 seed{seed}","saved split masks exist"):
            continue
        with np.load(path) as saved:
            pool,reference,calibration,train0 = [saved[k] for k in ["audit","reference","calibration","train"]]
        expected_pool = legacy_mask(observed,seed+6200)
        eligible = observed & ~expected_pool
        expected_ref = eligible & (np.random.default_rng(seed+16200).random(pool.shape)<.10)
        eligible &= ~expected_ref
        expected_cal = eligible & (np.random.default_rng(seed+16201).random(pool.shape)<.12)
        expected_train = eligible & ~expected_cal
        for actual,expected,name in [(pool,expected_pool,"audit"),(reference,expected_ref,"reference"),(calibration,expected_cal,"calibration"),(train0,expected_train,"train")]:
            check(np.array_equal(actual,expected),f"E3 seed{seed}",f"independently frozen {name} split")
        check(np.max(pool.astype(int)+reference.astype(int)+calibration.astype(int)+train0.astype(int))==1,f"E3 seed{seed}","audit/reference/calibration/train disjoint")
        check(np.array_equal(pool|reference|calibration|train0,observed),f"E3 seed{seed}","all source observations assigned exactly once")
        c = coordinates(original,train0,features,schema.percent_features)
        selected_seed = choices[choices.seed==seed]
        for protocol in ["same_candidate_queue","end_to_end_reveal_refit"]:
            strategies = QUEUES if protocol=="same_candidate_queue" else [*QUEUES,"matched-IPR"]
            shared_static = None
            for strategy in strategies:
                context=f"E3 seed{seed}/{protocol}/{strategy}"
                selected = selected_seed[(selected_seed.protocol==protocol)&(selected_seed.strategy==strategy)]
                check(len(selected)==60,context,"exactly 60 revealed cells")
                for budget,round_rows in selected.groupby("reveal_at_budget"):
                    check(budget in [20,40,60] and len(round_rows)==20,context,"20 cells per reveal round")
                    check(sorted(round_rows.rank_within_round.tolist())==list(range(1,21)),context,"complete unique round ranks")
                for r in selected.itertuples():
                    j=feature_index[r.feature]
                    check(pool[r.row,j] and not reference[r.row,j],context,"reveal only audit cells; independent reference never selected")
                trajectory=frame[(frame.seed==seed)&(frame.protocol==protocol)&(frame.strategy==strategy)]
                check(sorted(trajectory.budget.tolist())==[0,20,40,60],context,"four expected budgets")
                terminal_stem=f"terminal_seed{seed}_{protocol}_{strategy}"
                if protocol=="same_candidate_queue":
                    if shared_static is None:
                        archive=seed_folder/f"terminal_seed{seed}_{protocol}_random.npz"
                        with np.load(archive) as saved:
                            shared_static=saved["initial_prediction"].copy()
                    initial=shared_static
                    terminal=None
                else:
                    archive=seed_folder/f"{terminal_stem}.npz"
                    if not check(archive.exists(),context,"terminal prediction archive exists"):
                        continue
                    with np.load(archive) as saved:
                        initial=saved["initial_prediction"].copy()
                        terminal=saved["projected_prediction"].copy()
                        close(saved["truth_normalized"],c["truth"],context,"archive truth agrees with independent training transform")
                        close(saved["preprocessing_centre"],c["centre"],context,"initial centre held fixed through refits")
                        close(saved["preprocessing_scale"],c["scale"],context,"initial scale held fixed through refits")
                        check(np.array_equal(saved["reference_pool"],reference),context,"terminal reference pool unchanged")
                for row in trajectory.itertuples():
                    chosen=np.zeros_like(pool)
                    for r in selected[selected.reveal_at_budget<=row.budget].itertuples():
                        chosen[r.row,feature_index[r.feature]]=True
                    remaining=pool & ~chosen
                    check(chosen.sum()==row.budget and remaining.sum()==pool.sum()-row.budget,context,f"budget{row.budget} remaining-pool denominator")
                    check(row.initial_pool_cells==pool.sum() and row.remaining_cells==remaining.sum() and row.reference_cells==reference.sum(),context,"reported pool counts")
                    if protocol=="same_candidate_queue":
                        current=initial
                    elif row.budget==0:
                        current=initial
                    elif row.budget==60:
                        current=terminal
                    else:
                        # Only terminal refit matrices were saved by E3. The
                        # 20/40 gains are verified algebraically and by masks,
                        # not claimed independently prediction-recomputed.
                        continue
                    initial_m=audit_metric_names(initial,c["truth"],pool)
                    initial_remaining=audit_metric_names(initial,c["truth"],remaining)
                    current_m=audit_metric_names(current,c["truth"],remaining)
                    ref0=audit_metric_names(initial,c["truth"],reference)
                    reft=audit_metric_names(current,c["truth"],reference)
                    for name in ["nmae","nrmse"]:
                        for key,value in {f"initial_{name}":initial_m[name],f"initial_on_remaining_{name}":initial_remaining[name],f"remaining_{name}":current_m[name],f"reference_initial_{name}":ref0[name],f"reference_current_{name}":reft[name]}.items():
                            close(getattr(row,key),value,context,f"budget{row.budget}/{key}")
                    independently_scored_rows+=1
                if protocol=="end_to_end_reveal_refit" or strategy=="random":
                    archive=seed_folder/f"{terminal_stem}.npz"
                    with np.load(archive) as saved:
                        expected_fixed=train0.copy()
                        if protocol=="end_to_end_reveal_refit":
                            for r in selected.itertuples():
                                expected_fixed[r.row,feature_index[r.feature]]=True
                        expected_remaining=pool.copy()
                        for r in selected.itertuples():
                            expected_remaining[r.row,feature_index[r.feature]]=False
                        check(np.array_equal(saved["fixed_mask"],expected_fixed),context,"terminal fixed observations include exactly permitted revealed cells")
                        check(np.array_equal(saved["remaining_pool"],expected_remaining),context,"terminal remaining pool matches reveal log")
                        workbook=seed_folder/f"{terminal_stem}_completed.csv"
                        values=pd.read_csv(workbook,float_precision="round_trip")[features].to_numpy(float)
                        check(np.array_equal(values[expected_fixed],original[expected_fixed]),context,"serialized terminal fixed values preserved exactly")
                        pred,physical=normalized(values,c)
                        close(pred,saved["projected_prediction"],context,"terminal CSV matches archived metric candidate")
                        diag=pd.read_csv(seed_folder/f"{terminal_stem}_closure.csv",float_precision="round_trip")
                        verify_closure(physical,c["physical_truth"],expected_fixed,features,diag,context)
                        terminal_hashes.append({"path":str(workbook.relative_to(ROOT)),"sha256":sha(workbook)})
            no=choices[(choices.seed==seed)&(choices.protocol==protocol)&(choices.strategy=="no-evidence")].sort_values(["reveal_at_budget","rank_within_round"])
            full=choices[(choices.seed==seed)&(choices.protocol==protocol)&(choices.strategy=="full")].sort_values(["reveal_at_budget","rank_within_round"])
            check(np.array_equal(no[["row","feature"]].to_numpy(),full[["row","feature"]].to_numpy()),f"E3 seed{seed}/{protocol}","full/no-evidence reveal trajectories identical at small budgets")
            a=frame[(frame.seed==seed)&(frame.protocol==protocol)&(frame.strategy=="no-evidence")].sort_values("budget")
            b=frame[(frame.seed==seed)&(frame.protocol==protocol)&(frame.strategy=="full")].sort_values("budget")
            for column in a.select_dtypes(include=[np.number]).columns:
                close(a[column].to_numpy(),b[column].to_numpy(),f"E3 seed{seed}/{protocol}",f"full/no-evidence {column}")
    static=frame[frame.protocol=="same_candidate_queue"]
    for name in ["nmae","nrmse"]:
        close(static[f"same_remaining_refit_{name}"],np.zeros(len(static)),"E3",f"static candidate refit {name} exactly zero",atol=1e-12,rtol=0)
        close(static[f"reference_gain_{name}"],np.zeros(len(static)),"E3",f"static candidate reference {name} unchanged",atol=1e-12,rtol=0)
    count("audit_rows_checked",len(frame))
    count("audit_reveal_records_checked",len(choices))
    count("audit_metric_rows_prediction_recomputed",independently_scored_rows)
    return {"status":"complete","rows":len(frame),"reveal_records":len(choices),
            "decomposition_rows_algebraically_verified":len(frame),
            "metric_rows_independently_prediction_recomputed":independently_scored_rows,
            "nonterminal_refit_rows_without_saved_prediction_matrices":70,
            "limitation":"E3 saves terminal refit matrices only. Budget20/40 end-to-end refit values are checked for exact decomposition arithmetic, split roles and denominators, not independently recomputed from unsaved matrices.",
            "terminal_workbook_hashes":terminal_hashes}


def verify_final_exports(schema):
    folder=OUT/"final_workbooks"
    summary_path=folder/"export_verification.json"
    if not summary_path.exists():
        PENDING.append({"context":"final_exports","detail":"full-observation completed workbooks pending"})
        return {"status":"pending"}
    stored={r["method"]:r for r in json.loads(summary_path.read_text(encoding="utf-8"))}
    original=schema.raw_values.to_numpy(float)
    train=np.isfinite(original)
    c=coordinates(original,train,schema.features,schema.percent_features)
    pp=pd.read_csv(folder/"preprocessing.csv",float_precision="round_trip")
    for key,column in [("divisor","percent_divisor"),("centre","centre"),("scale","scale"),("logged","log1p")]:
        close(pp[column].to_numpy(),c[key],"final_exports",f"full-observation training-only {column}")
    checked=[]
    for method in ["Ours-L1","Ours-L2"]:
        context=f"final_exports/{method}"
        path=folder/f"{method}_completed_workbook.csv"
        if not path.exists() or method not in stored:
            PENDING.append({"context":context,"detail":"workbook or verification record pending"})
            continue
        frame=pd.read_csv(path,float_precision="round_trip")
        values=frame[schema.features].to_numpy(float)
        check(values.shape==original.shape,context,"complete original workbook dimensions")
        check(np.array_equal(values[train],original[train]),context,"all original observed cells preserved bit-exactly")
        pred,physical=normalized(values,c)
        check(np.isfinite(pred).all(),context,"all final delivered values finite after declared inverse transform")
        diagnostics=pd.read_csv(folder/f"{method}_closure_checks.csv",float_precision="round_trip")
        review,group_metrics=verify_closure(physical,c["physical_truth"],train,schema.features,diagnostics,context)
        bound_review=np.zeros_like(train)
        for j,feature in enumerate(schema.features):
            if feature in schema.percent_features:
                bound_review[:,j]=(physical[:,j] < -TOL)|(physical[:,j] > 1+TOL)
            if c["logged"][j]:
                bound_review[:,j] |= physical[:,j] < -TOL
        review |= bound_review
        flags=pd.read_csv(folder/f"{method}_cell_flags.csv.gz",float_precision="round_trip")
        check(len(flags)==original.size and not flags.duplicated(["row","feature"]).any(),context,"one flag row per workbook cell")
        check(np.array_equal(flags.fixed.to_numpy().reshape(original.shape),train),context,"final flags preserve original observed roles")
        check(np.array_equal(flags.imputed.to_numpy().reshape(original.shape),~train),context,"final flags identify original missing cells")
        check(np.array_equal(flags.bound_review.to_numpy().reshape(original.shape),bound_review),context,"all percentage/log bounds independently flagged")
        check(np.array_equal((flags.status=="review").to_numpy().reshape(original.shape),review),context,"all numerical review cells independently flagged")
        with np.load(folder/f"{method}_candidate_details.npz") as saved:
            close(saved["delivered"],pred,context,"candidate archive agrees with final CSV read-back")
        expected=dict(rows=original.shape[0],features=original.shape[1],original_observed_cells=int(train.sum()),imputed_cells=int((~train).sum()),
                      feasible_groups=group_metrics["feasible_groups"],infeasible_groups=group_metrics["infeasible_groups"],
                      max_feasible_closure_error=group_metrics["max_feasible_closure_error"],feasible_failed_groups=0,
                      max_original_observation_change=0.,review_cells=int(review.sum()))
        for key,value in expected.items():
            close(stored[method][key],value,context,f"saved verification summary {key}")
        checked.append(dict(method=method,workbook=str(path.relative_to(ROOT)),sha256=sha(path),**expected))
        count("final_export_cells_checked",original.size)
    return {"status":"complete" if len(checked)==2 else "pending","workbooks":checked,
            "accuracy":"not estimated on genuinely unobserved real cells; accuracy evidence comes from held-out benchmark records"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--require-complete",action="store_true")
    parser.add_argument("--skip-audit",action="store_true")
    args=parser.parse_args()
    schema=common.load_schema()
    result={"verified_at_utc":datetime.now(timezone.utc).isoformat(),
            "verifier_sha256":sha(__file__),"source_workbook_sha256":sha(common.base.XLSX_PATH),
            "scope":"independent read-back metric/mask/constraint/hash audit; numerical closure checks do not establish domain-valid closure definitions",
            "main":verify_main(schema)}
    result["audit"]={"status":"skipped"} if args.skip_audit else verify_audit(schema)
    result["final_exports"]=verify_final_exports(schema)
    result.update(status="failed" if FAILURES else "pending" if PENDING or args.skip_audit else "passed",
                  failures=FAILURES,pending=PENDING,counters=COUNTERS)
    target=OUT/"validation"/"final_verification.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=True),encoding="utf-8")
    print(json.dumps({"status":result["status"],"main_records":result["main"]["verified_records"],
                      "audit_status":result["audit"]["status"],"failures":len(FAILURES),"pending":len(PENDING),
                      "output":str(target)},ensure_ascii=False))
    if FAILURES:
        print(json.dumps(FAILURES[:20],ensure_ascii=False,indent=2))
        raise SystemExit(1)
    if args.require_complete and result["status"]!="passed":
        raise SystemExit(2)


if __name__=="__main__":
    main()
