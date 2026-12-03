"""E3: prospective queue controls and an exact reveal/refit risk decomposition.

This is a new corrected protocol, not a reconstruction of the original 0.018.
Run from E:\\waste with bytecode/cache/temp directories redirected to E:.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("ECOWASTE_AUDIT_OUTPUT", ROOT / "outputs" / "supplemental_20261030" / "audit"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code"))
import common
import ecowaste_core as base

SEEDS = [11, 23, 37, 53, 71]
BUDGETS = [0, 20, 40, 60]
QUEUES = ["random", "uncertainty-only", "P-delta", "constraint-only", "no-evidence", "full"]
EPS = 1e-12
FEATURE_NAMES = ["uncertainty", "evidence_gap", "missingness", "constraint_impact", "city_risk", "uncertainty_x_evidence"]


def metric(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    err = pred[mask] - truth[mask]
    if not len(err):
        return {"nmae": np.nan, "nrmse": np.nan}
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite error in evaluation pool")
    return {"nmae": float(np.mean(np.abs(err))), "nrmse": float(np.sqrt(np.mean(err * err)))}


def semantic_class(data, feature: str) -> str:
    if feature in data.binary_features:
        return "one-hot" if "::" in feature else "binary"
    group = base.group_id(feature)
    return {"collection": "coverage", "budget": "cost"}.get(group, group)


def mask_hash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def fit_score_weights(x: np.ndarray, y: np.ndarray, ridge: float = 0.05) -> np.ndarray:
    """Same nonnegative projected-gradient objective as the saved ranker.

    Inputs have already been normalized against the permitted calibration pool.
    Normalization and fitting never use audit/reference errors.
    """
    if not len(x) or len(y) < max(12, x.shape[1] + 3):
        return np.full(x.shape[1], 1 / x.shape[1])
    y = (y - y.min()) / max(float(y.max() - y.min()), EPS)
    weights = np.full(x.shape[1], 1 / x.shape[1])
    lipschitz = 2 * float(np.linalg.norm(x, ord=2) ** 2) / len(y) + 2 * ridge
    step = 1 / max(lipschitz, EPS)
    for _ in range(1200):
        grad = 2 * x.T @ (x @ weights - y) / len(y) + 2 * ridge * weights
        updated = np.maximum(0, weights - step * grad)
        if np.linalg.norm(updated - weights) < 1e-9:
            weights = updated
            break
        weights = updated
    total = weights.sum()
    return weights / total if total > EPS else np.full_like(weights, 1 / len(weights))


def component_arrays(bundle, pred: np.ndarray, raw: np.ndarray, unc: np.ndarray, train: np.ndarray) -> dict[str, np.ndarray]:
    data = bundle.data
    shape = pred.shape
    gap = 1 - np.clip(np.nan_to_num(data.static_reliability, nan=0.35), 0, 1)
    missing = np.broadcast_to(1 - train.mean(axis=0), shape)
    impact_vector = np.array([1.0 if base.group_id(f) in {"composition", "treatment", "separation"} else 0.25 for f in data.features])
    impact = np.broadcast_to(impact_vector, shape)
    physical = common.to_physical(bundle, pred)
    risk_fields = {
        "waste_treatment_open_dumpsite_percent": 1,
        "waste_uncollected_percent": 1,
        "waste_treatment_unaccounted_for_percent": 1,
        "waste_collection_coverage_total_percent_of_population": -1,
        "waste_collection_coverage_total_percent_of_waste": -1,
        "waste_treatment_recycling_percent": -1,
        "waste_treatment_compost_percent": -1,
    }
    risk_terms = []
    for j, feature in enumerate(data.features):
        if feature in risk_fields:
            value = np.clip(physical[:, j], 0, 1)
            risk_terms.append(value if risk_fields[feature] > 0 else 1 - value)
    city_raw = np.mean(risk_terms, axis=0) if risk_terms else np.zeros(shape[0])
    city_rank = pd.Series(city_raw).rank(method="average", pct=True).to_numpy()
    city = np.broadcast_to(city_rank[:, None], shape)
    return {
        "uncertainty": np.maximum(np.nan_to_num(unc, nan=1.0), 1e-4),
        "projection_delta": np.abs(pred - raw),
        "evidence_gap": gap,
        "missingness": missing,
        "constraint_impact": impact,
        "city_risk": city,
        "uncertainty_x_evidence": np.maximum(np.nan_to_num(unc, nan=1.0), 1e-4) * gap,
    }


def feature_matrix(components: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    return np.column_stack([components[name][mask] for name in FEATURE_NAMES])


def ranker_fit(bundle, pred, raw, unc, train, calibration, seed):
    components = component_arrays(bundle, pred, raw, unc, train)
    x = feature_matrix(components, calibration)
    y = np.abs(pred[calibration] - bundle.truth_norm[calibration])
    if not len(y):
        raise ValueError("No permitted calibration cells")
    low, high = np.min(x, axis=0), np.max(x, axis=0)
    scale = np.maximum(high - low, EPS)
    z = np.nan_to_num((x - low) / scale)
    no_columns = [0, 2, 3, 4]
    full_w = fit_score_weights(z, y)
    no_w = fit_score_weights(z[:, no_columns], y)
    # Preserve the actual saved configuration: evidence score is enabled only
    # for budgets >=120 AND a >1% heldout calibration capture gain. No evaluated
    # budget here satisfies that prerequisite. This is logged, never inferred
    # from use_evidence=False in the point predictor.
    return {
        "low": low,
        "scale": scale,
        "full_weights": full_w,
        "no_weights": no_w,
        "no_columns": no_columns,
        "calibration_y": y,
        "calibration_no": z[:, no_columns] @ no_w,
        "calibration_full": z @ full_w,
        "calibration_cells": len(y),
    }


def score_queue(bundle, pred, raw, unc, train, remaining, strategy, ranker, random_score, budget):
    comp = component_arrays(bundle, pred, raw, unc, train)
    if strategy == "random":
        score = random_score[remaining]
    elif strategy == "uncertainty-only":
        score = comp["uncertainty"][remaining]
    elif strategy == "P-delta":
        score = comp["projection_delta"][remaining]
    elif strategy == "constraint-only":
        score = comp["constraint_impact"][remaining]
    else:
        z = np.nan_to_num((feature_matrix(comp, remaining) - ranker["low"]) / ranker["scale"])
        enabled = False
        if strategy == "full" and budget >= 120:
            ncal = max(1, int(round(budget / max(int(remaining.sum()), 1) * ranker["calibration_cells"])))
            y = ranker["calibration_y"]
            no_order = np.argsort(-ranker["calibration_no"], kind="stable")[:ncal]
            full_order = np.argsort(-ranker["calibration_full"], kind="stable")[:ncal]
            enabled = float(y[full_order].sum()) > 1.01 * float(y[no_order].sum())
        score = z @ ranker["full_weights"] if enabled else z[:, ranker["no_columns"]] @ ranker["no_weights"]
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite queue score")
    return score, comp


def fit_prediction(bundle, method: str, seed: int):
    import models
    raw, unc, logs = models.predict(bundle, method, seed)
    projected, diagnostic = common.fixed_projection(bundle, raw)
    if not np.isfinite(projected).all():
        raise ValueError("Nonfinite projected predictions")
    return raw, projected, unc, diagnostic, logs


def capture_rows(bundle, initial, selected, initial_pool, high_mask, seed, protocol, strategy, budget):
    out = []
    error = np.abs(initial - bundle.truth_norm)
    names = np.array([semantic_class(bundle.data, f) for f in bundle.data.features])
    for category in ["all", *sorted(set(names))]:
        group = np.ones(initial.shape[1], dtype=bool) if category == "all" else names == category
        pool = initial_pool & group[None, :]
        chosen = selected & pool
        total = float(error[pool].sum())
        high = high_mask & pool
        out.append({
            "seed": seed, "protocol": protocol, "strategy": strategy, "budget": budget,
            "category": category, "pool_cells": int(pool.sum()), "selected_cells": int(chosen.sum()),
            "initial_absolute_error_sum": total, "selected_initial_absolute_error_sum": float(error[chosen].sum()),
            "initial_error_capture": float(error[chosen].sum()) / max(total, EPS) if pool.any() else np.nan,
            "top_quintile_cells": int(high.sum()), "selected_top_quintile_cells": int((selected & high).sum()),
            "top_quintile_capture": float((selected & high).sum()) / max(int(high.sum()), 1) if pool.any() else np.nan,
        })
    return out


def result_row(bundle, initial, current, pool, remaining, reference, seed, protocol, strategy, budget, high_cut):
    r00, r0t = metric(initial, bundle.truth_norm, pool), metric(initial, bundle.truth_norm, remaining)
    rtt = metric(current, bundle.truth_norm, remaining)
    reference0, referencet = metric(initial, bundle.truth_norm, reference), metric(current, bundle.truth_norm, reference)
    result = {
        "seed": seed, "protocol": protocol, "strategy": strategy, "budget": budget,
        "initial_pool_cells": int(pool.sum()), "remaining_cells": int(remaining.sum()),
        "reference_cells": int(reference.sum()), "uniform_cell_cost": budget,
        "top_quintile_threshold": high_cut, "evidence_enabled": False,
        "evidence_gate_reason": "budget_below_120_saved_policy",
    }
    for name in ["nmae", "nrmse"]:
        total = r00[name] - rtt[name]
        removal = r00[name] - r0t[name]
        refit = r0t[name] - rtt[name]
        result.update({
            f"initial_{name}": r00[name], f"initial_on_remaining_{name}": r0t[name],
            f"remaining_{name}": rtt[name], f"total_gain_{name}": total,
            f"pool_removal_{name}": removal, f"same_remaining_refit_{name}": refit,
            f"decomposition_error_{name}": total - removal - refit,
            f"reference_initial_{name}": reference0[name], f"reference_current_{name}": referencet[name],
            f"reference_gain_{name}": reference0[name] - referencet[name],
            f"total_gain_per_cell_{name}": total / budget if budget else np.nan,
        })
        if abs(result[f"decomposition_error_{name}"]) > 1e-12:
            raise AssertionError("Risk decomposition identity failed")
    return result


def checkpoint(rows, captures, choices, weights, splits, logs):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, values in [
        ("audit_by_seed", rows), ("capture_by_class", captures), ("selected_cells", choices),
        ("ranker_parameters", weights), ("split_summary", splits), ("model_selection_logs", logs),
    ]:
        if values:
            pd.DataFrame(values).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    frame = pd.DataFrame(rows)
    if not frame.empty:
        keys = ["protocol", "strategy", "budget"]
        numeric = [c for c in frame.select_dtypes(include=[np.number]).columns if c not in [*keys, "seed"]]
        summary = frame.groupby(keys)[numeric].agg(["mean", "std"]).reset_index()
        summary.columns = ["_".join(c).strip("_") for c in summary.columns]
        summary.to_csv(OUT / "audit_summary.csv", index=False, encoding="utf-8-sig")


def unit_checks():
    """Independent small example: refit can improve the fixed remaining pool
    while a changing pool makes the total gain negative. Keep both components.
    """
    truth = np.zeros((2, 3))
    initial = np.array([[0.1, 0.2, 0.3], [2.0, 3.0, 4.0]])
    current = initial * 0.90
    pool = np.ones((2, 3), dtype=bool)
    remaining = pool.copy()
    remaining[0] = False
    reference = np.zeros_like(pool)
    reference[0] = True
    from types import SimpleNamespace
    bundle = SimpleNamespace(truth_norm=truth)
    row = result_row(bundle, initial, current, pool, remaining, reference, 0, "unit", "test", 3, 0.0)
    for metric_name in ["nmae", "nrmse"]:
        assert row[f"pool_removal_{metric_name}"] < 0
        assert row[f"same_remaining_refit_{metric_name}"] > 0
        assert abs(row[f"decomposition_error_{metric_name}"]) <= 1e-12
    static = result_row(bundle, initial, initial, pool, remaining, reference, 0, "unit", "static", 3, 0.0)
    assert static["same_remaining_refit_nmae"] == 0
    assert static["same_remaining_refit_nrmse"] == 0
    return {"decomposition_nmae": True, "decomposition_nrmse": True, "negative_pool_change_preserved": True, "static_refit_exact_zero": True}


def merge_seed_runs(seeds):
    """Merge isolated per-seed processes without mixing older smoke outputs."""
    names = ["audit_by_seed", "capture_by_class", "selected_cells", "ranker_parameters", "split_summary", "model_selection_logs", "full_no_evidence_equivalence"]
    merged = {}
    manifests = {}
    closure_rows = []
    for seed in seeds:
        folder = OUT / f"seed_{seed}"
        manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        if not manifest.get("source_unchanged_during_run") or manifest.get("result_rows") != 52:
            raise ValueError(f"Seed {seed} has no complete verified run")
        manifests[str(seed)] = manifest
        for path in folder.glob("terminal*_closure.csv"):
            d = pd.read_csv(path)
            closure_rows.append({"seed": seed, "file": str(path.relative_to(OUT)), "feasible_groups": int(d.feasible.sum()), "failed_feasible_groups": int((d.feasible & (d.status != "pass")).sum()), "review_groups": int((d.status == "review").sum()), "max_fixed_change": float(d.max_fixed_change.max()), "max_feasible_closure_error": float(d.loc[d.feasible, "closure_error"].max())})
        masks = np.load(folder / f"masks_seed{seed}.npz")
        if np.any(masks["reference"] & masks["audit"]) or np.any(masks["train"] & (masks["audit"] | masks["reference"] | masks["calibration"])):
            raise AssertionError("Saved split masks overlap")
    canonical = next(iter(manifests.values()))["source_sha256"]
    for m in manifests.values():
        if m["source_sha256"] != canonical:
            raise ValueError("Per-seed source versions differ")
    for relative, expected in canonical.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Current source differs from used source: {relative}")
    for name in names:
        pieces = [pd.read_csv(OUT / f"seed_{seed}" / f"{name}.csv") for seed in seeds]
        merged[name] = pd.concat(pieces, ignore_index=True)
        merged[name].to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    checkpoint(*(merged[name].to_dict("records") for name in names[:6]))
    frame = merged["audit_by_seed"]
    closures = pd.DataFrame(closure_rows)
    closures.to_csv(OUT / "terminal_export_verification.csv", index=False, encoding="utf-8-sig")
    effects = []
    rng = np.random.default_rng(20261030)
    for (pname, budget), group in frame.groupby(["protocol", "budget"]):
        full = group[group.strategy == "full"].set_index("seed")
        for strategy, control in group.groupby("strategy"):
            if strategy == "full":
                continue
            control = control.set_index("seed").reindex(full.index)
            for metric_name in ["remaining_nmae", "remaining_nrmse", "reference_gain_nmae", "reference_gain_nrmse"]:
                difference = (full[metric_name] - control[metric_name]).to_numpy()
                bootstrap = difference[rng.integers(0, len(difference), size=(5000, len(difference)))].mean(axis=1)
                effects.append({"protocol": pname, "budget": budget, "control": strategy, "metric": metric_name, "difference_definition": "full_minus_control", "seed_count": len(difference), "mean_difference": float(difference.mean()), "bootstrap_95_low": float(np.quantile(bootstrap, .025)), "bootstrap_95_high": float(np.quantile(bootstrap, .975)), "bootstrap_unit": "seed", "bootstrap_replicates": 5000})
    pd.DataFrame(effects).to_csv(OUT / "paired_seed_effects.csv", index=False, encoding="utf-8-sig")
    max_decomp = float(frame[["decomposition_error_nmae", "decomposition_error_nrmse"]].abs().to_numpy().max())
    validation = {"seeds": seeds, "result_rows": len(frame), "reveal_records": len(merged["selected_cells"]), "max_decomposition_error": max_decomp,
                  "failed_feasible_export_groups": int(closures.failed_feasible_groups.sum()), "max_export_fixed_change": float(closures.max_fixed_change.max()),
                  "max_feasible_export_closure_error": float(closures.max_feasible_closure_error.max()),
                  "full_no_evidence_max_nmae_delta": float(merged["full_no_evidence_equivalence"].nmae_abs_delta.max()),
                  "full_no_evidence_max_nrmse_delta": float(merged["full_no_evidence_equivalence"].nrmse_abs_delta.max()), "saved_split_roles_disjoint": True}
    if validation["failed_feasible_export_groups"] or validation["max_export_fixed_change"] > common.TOL or max_decomp > 1e-12:
        raise AssertionError("Merged audit verification failed")
    (OUT / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    manifest = {"seeds": seeds, "source_sha256": canonical, "per_seed_manifests": manifests, "source_unchanged_during_run": True,
                "merged_at_utc": datetime.now(timezone.utc).isoformat(), "result_rows": len(frame), "artifacts": "Exact terminal matrices, completed source-unit CSVs, their closure audits and masks are in seed_<seed>/"}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    protocol = json.loads((OUT / f"seed_{seeds[0]}" / "protocol.json").read_text(encoding="utf-8"))
    protocol["seeds"] = seeds
    protocol["uncertainty_intervals"] = "5000 percentile bootstrap resamples at seed level; five-seed intervals are descriptive and do not establish institutional savings"
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = ["strategy", "remaining_nmae", "remaining_nrmse", "total_gain_nmae", "pool_removal_nmae", "same_remaining_refit_nmae", "reference_gain_nmae"]
    report = ["# E3 审核收益分解与简单策略对照", "", "完成5个共享种子，预算0/20/40/60，每格审核成本设为1个抽象单位。所有结果来自修正后的新增协议；新增独立参考池与校准隔离，因此不能把本结果直接当作原0.018的数值分解。", "", "same_candidate_queue保持初始候选矩阵，仅比较队列；其refit项严格为0。end_to_end_reveal_refit每20格揭示后重训；预处理尺度与独立参考池固定。下表均为预算60的种子平均。", "", "原保存策略要求预算至少120才允许开启证据排序。本实验最高60，因此full与no-evidence完全相同，日志记录实际关闭原因。matched-IPR使用rank18 SoftImpute与相同投影，属于替换imputer的端到端比较。", "", "连续真值不作±8裁剪；极端误差可能显著影响池均值。只有固定参考池改善才支持独立测试改善，审核池移除收益不能混称模型泛化收益。"]
    for pname in ["same_candidate_queue", "end_to_end_reveal_refit"]:
        table = frame[(frame.protocol == pname) & (frame.budget == 60)].groupby("strategy")[columns[1:]].mean().reset_index()[columns]
        report.extend(["", f"## {pname}", "", "```text", table.to_string(index=False, float_format=lambda v: f"{v:.6g}"), "```"])
    report.extend(["", f"分解恒等式最大数值误差：{max_decomp:.3g}；最终导出文件可行闭合组失败数：{validation['failed_feasible_export_groups']}；最大固定值改变量：{validation['max_export_fixed_change']:.3g}；可行组最大闭合误差：{validation['max_feasible_export_closure_error']:.3g}。不可行组保留并标记review，未从精度评估删除。", "", "精确矩阵与导出审计位于seed_<seed>/。audit_by_seed.csv保存每种子、每预算的两个误差度量及全部分解项；capture_by_class.csv保存初始错误质量/固定top-quintile阈值下的类别capture；selected_cells.csv保存实际每格score components。paired_seed_effects.csv的区间按种子重抽样，5个种子只提供有限不确定性描述。"])
    (OUT / "audit_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(validation, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge_seed_runs(SEEDS[:args.seed_count])
        return
    source_paths = [HERE / "audit.py", HERE / "common.py", HERE / "models.py",
                    ROOT / "code" / "ecowaste_core.py", ROOT / "code" / "run_experiment.py",
                    ROOT / "code" / "run_longterm_experiment.py",
                    ROOT / "data" / "raw" / "What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx"]
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    manifest = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                "source_sha256": source_hashes,
                "environment": {k: os.environ.get(k) for k in ["TEMP", "TMP", "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "MPLCONFIGDIR", "JOBLIB_TEMP_FOLDER", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]}}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "unit_checks.json").write_text(json.dumps(unit_checks(), indent=2), encoding="utf-8")
    schema = common.load_schema()
    seeds = [args.seed] if args.seed is not None else SEEDS[:args.seed_count]
    rows, captures, choices, weights, splits, logs = [], [], [], [], [], []
    protocol = {
        "seeds": seeds, "budgets": BUDGETS,
        "audit_pool": "original make_random_mask(schema,.20,seed+6200)",
        "reference_pool": "10% independent Bernoulli mask of remaining observations, seed+16200",
        "calibration_pool": "12% Bernoulli of observations outside audit/reference, seed+16201; ranker labels only",
        "preprocessing": "Fit initial transform on imputer training cells only; fix it through every reveal/refit round",
        "same_candidate_queue": "All six strategies rank the same initial corrected Ours-L1 matrix; static order; no model refit",
        "end_to_end_reveal_refit": "Reveal exactly20 additional audit cells/round; refit same predictor with fixed preprocessing; update queue components",
        "matched_IPR": "End-to-end rank18 SoftImpute, shrink=.16,epochs32, same projection and uncertainty-only queue",
        "full_vs_no_evidence": "Use original saved budget>=120 and calibration capture>1% prerequisites; all evaluated budgets below120 so identical scores",
        "ranker": "Nonnegative ridge least-squares score fit using permitted calibration errors; same feature family as saved code; corrected normalization fitted only on calibration",
        "evidence": "Static codebook provenance reliability, never learned from evaluation labels",
        "city_risk": "New explicit mean of predicted dump/uncollected/unaccounted/coverage/recycling/compost risk terms; rank percentile",
        "constraints": "composition/treatment/separation group membership from common fixed projection; domain validity not inferred",
        "tie_rule": "descending score with stable row-major ties; random order pre-drawn perseed and reused",
        "capture": "Error mass and >=80th percentile of initial audit errors; evaluation-only threshold fixed perseed and imputer",
        "cost": "1 abstract unit per revealed cell; no measured human time/cost",
        "identity": "R(U0,f0)-R(Ut,ft)=[R(U0,f0)-R(Ut,f0)]+[R(Ut,f0)-R(Ut,ft)] for NMAE and NRMSE",
        "comparison_to_original": "New reference/calibration isolation and corrected imputer mean these results cannot numerically decompose the previously reported0.018",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for seed in seeds:
        pool = base.make_random_mask(schema, .20, seed + 6200)
        eligible = schema.observed_mask & ~pool
        reference = eligible & (np.random.default_rng(seed + 16200).random(pool.shape) < .10)
        eligible &= ~reference
        calibration = eligible & (np.random.default_rng(seed + 16201).random(pool.shape) < .12)
        train0 = eligible & ~calibration
        if np.any(pool & reference) or np.any(train0 & (pool | reference | calibration)):
            raise AssertionError("Split roles overlap")
        bundle0 = common.split_data(schema, pool | reference | calibration, fit_mask=train0)
        np.savez_compressed(OUT / f"masks_seed{seed}.npz", audit=pool, reference=reference, calibration=calibration, train=train0)
        splits.append({"seed": seed, "audit_cells": int(pool.sum()), "reference_cells": int(reference.sum()), "calibration_cells": int(calibration.sum()), "train_cells": int(train0.sum()), "audit_sha256": mask_hash(pool), "reference_sha256": mask_hash(reference), "calibration_sha256": mask_hash(calibration)})
        random_score = np.random.default_rng(seed + 16300).random(pool.shape)
        fitted = {}
        for method in ["Ours-L1", "SoftImpute"]:
            fitted[method] = fit_prediction(bundle0, method, seed + 6400)
            for log in fitted[method][4]:
                logs.append({"seed": seed, "audit_phase": "initial", "audit_imputer": method, **log})
        raw0, initial, unc0, diag0, _ = fitted["Ours-L1"]
        ranker = ranker_fit(bundle0, initial, raw0, unc0, train0, calibration, seed)
        for name, value in zip(FEATURE_NAMES, ranker["full_weights"]):
            weights.append({"seed": seed, "ranker": "full", "feature": name, "weight": float(value)})
        for column, value in zip(ranker["no_columns"], ranker["no_weights"]):
            weights.append({"seed": seed, "ranker": "no-evidence", "feature": FEATURE_NAMES[column], "weight": float(value)})
        # Cache by mask and model; full/no-evidence are required to be identical
        # under the original small-budget policy, so avoid duplicate refits.
        prediction_cache = {(method, mask_hash(train0)): result for method, result in fitted.items()}
        for protocol_name in ["same_candidate_queue", "end_to_end_reveal_refit"]:
            strategies = QUEUES if protocol_name == "same_candidate_queue" else [*QUEUES, "matched-IPR"]
            trajectory_masks = {}
            for strategy in strategies:
                method = "SoftImpute" if strategy == "matched-IPR" else "Ours-L1"
                r0, f0, u0, _, _ = fitted[method]
                train = train0.copy()
                remaining = pool.copy()
                selected_all = np.zeros_like(pool)
                high_cut = float(np.quantile(np.abs(f0[pool] - bundle0.truth_norm[pool]), .80))
                high_mask = pool & (np.abs(f0 - bundle0.truth_norm) >= high_cut)
                current, raw, uncertainty = f0, r0, u0
                current_bundle = bundle0
                for budget in BUDGETS:
                    if budget and protocol_name == "end_to_end_reveal_refit":
                        current_bundle = common.update_known(bundle0, train)
                        key = (method, mask_hash(train))
                        if key not in prediction_cache:
                            prediction_cache[key] = fit_prediction(current_bundle, method, seed + 6400)
                            for log in prediction_cache[key][4]:
                                logs.append({"seed": seed, "audit_phase": f"budget_{budget}", "audit_strategy": strategy, "audit_imputer": method, **log})
                        raw, current, uncertainty, diagnostic, _ = prediction_cache[key]
                    rows.append(result_row(bundle0, f0, current, pool, remaining, reference, seed, protocol_name, strategy, budget, high_cut))
                    captures.extend(capture_rows(bundle0, f0, selected_all, pool, high_mask, seed, protocol_name, strategy, budget))
                    if budget == BUDGETS[-1]:
                        # Save the exact candidate used for terminal metrics.
                        # The static protocol shares one initial candidate;
                        # save it once and save each actual refit trajectory.
                        if protocol_name == "end_to_end_reveal_refit" or strategy == "random":
                            stem = f"terminal_seed{seed}_{protocol_name}_{strategy}"
                            np.savez_compressed(
                                OUT / f"{stem}.npz",
                                raw_prediction=raw, projected_prediction=current,
                                initial_prediction=f0, initial_pool=pool,
                                remaining_pool=remaining, reference_pool=reference,
                                fixed_mask=train, truth_normalized=bundle0.truth_norm,
                                preprocessing_centre=bundle0.data.feature_mean,
                                preprocessing_scale=bundle0.data.feature_scale,
                            )
                            export_path = OUT / f"{stem}_completed.csv"
                            common.export_frame(current_bundle, current).to_csv(export_path, index=False, encoding="utf-8-sig", float_format="%.17g")
                            exported = pd.read_csv(export_path, float_precision="round_trip")
                            audit_export = common.audit_export(current_bundle, exported)
                            audit_export.to_csv(OUT / f"{stem}_closure.csv", index=False, encoding="utf-8-sig")
                            feasible = audit_export[audit_export.feasible]
                            if (feasible.status != "pass").any() or (audit_export.max_fixed_change > common.TOL).any():
                                raise AssertionError("Final serialized workbook violates feasible closure/fixed values")
                            export_phys = exported[current_bundle.data.features].to_numpy(float) / current_bundle.transforms.percent_divisor.to_numpy()[None, :]
                            export_norm = common.to_normalized(current_bundle, export_phys)
                            reread_metrics = metric(export_norm, bundle0.truth_norm, remaining)
                            for metric_name in ["nmae", "nrmse"]:
                                if not np.isclose(reread_metrics[metric_name], rows[-1][f"remaining_{metric_name}"], rtol=1e-12, atol=1e-12):
                                    raise AssertionError("Serialized final matrix metric differs from reported metric")
                        break
                    queue_name = "uncertainty-only" if strategy == "matched-IPR" else strategy
                    ranking_budget = budget + 20
                    scores, components = score_queue(current_bundle, current, raw, uncertainty, train, remaining, queue_name, ranker, random_score, ranking_budget)
                    # Static protocol uses the initial score values on the
                    # shrinking pool; recomputation is identical because its
                    # current model and training mask stay initial throughout.
                    entries = np.argwhere(remaining)
                    order = np.argsort(-scores, kind="stable")[:20]
                    selected = entries[order]
                    for rank, (r, c), value in zip(range(1, len(selected) + 1), selected, scores[order]):
                        choices.append({"seed": seed, "protocol": protocol_name, "strategy": strategy, "reveal_at_budget": ranking_budget, "rank_within_round": rank, "row": int(r), "city_code": schema.city.iloc[r]["city_code"], "feature": schema.features[c], "category": semantic_class(schema, schema.features[c]), "score": float(value), **{name: float(values[r, c]) for name, values in components.items()}, "evidence_enabled": False})
                    selected_all[selected[:, 0], selected[:, 1]] = True
                    remaining[selected[:, 0], selected[:, 1]] = False
                    if protocol_name == "end_to_end_reveal_refit":
                        train[selected[:, 0], selected[:, 1]] = True
                trajectory_masks[strategy] = selected_all.copy()
                print(f"E3 seed={seed} protocol={protocol_name} strategy={strategy} budget60={rows[-1]['remaining_nmae']:.6f}/{rows[-1]['remaining_nrmse']:.6f}", flush=True)
            if not np.array_equal(trajectory_masks["full"], trajectory_masks["no-evidence"]):
                raise AssertionError("Small-budget full/no-evidence trajectories differ")
        checkpoint(rows, captures, choices, weights, splits, logs)
    frame = pd.DataFrame(rows)
    equivalence = []
    for keys, group in frame.groupby(["seed", "protocol", "budget"]):
        a = group[group.strategy == "full"].iloc[0]
        b = group[group.strategy == "no-evidence"].iloc[0]
        equivalence.append({"seed": keys[0], "protocol": keys[1], "budget": keys[2], "nmae_abs_delta": abs(a.remaining_nmae - b.remaining_nmae), "nrmse_abs_delta": abs(a.remaining_nrmse - b.remaining_nrmse)})
    pd.DataFrame(equivalence).to_csv(OUT / "full_no_evidence_equivalence.csv", index=False, encoding="utf-8-sig")
    if frame[["decomposition_error_nmae", "decomposition_error_nrmse"]].abs().to_numpy().max() > 1e-12:
        raise AssertionError("Decomposition serialization check failed")
    unchanged = all(hashlib.sha256(p.read_bytes()).hexdigest() == source_hashes[str(p.relative_to(ROOT))] for p in source_paths)
    manifest.update({"finished_at_utc": datetime.now(timezone.utc).isoformat(), "source_unchanged_during_run": unchanged, "result_rows": len(frame), "reveal_records": len(choices)})
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if not unchanged:
        raise AssertionError("Source changed during run; check manifest before using results")
    print(f"E3 complete: {len(frame)} rows, {len(choices)} reveal records", flush=True)


if __name__ == "__main__":
    main()
