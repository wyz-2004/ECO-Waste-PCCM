"""Split-isolated reconstruction of the existing workbook imputers.

The corrected PCCM retains the submitted four-expert/group-stack architecture,
losses and tuning grids. Every nested validation fold fits its own preprocessing.
This is a corrected reconstruction, not reproduction of the old table numbers.
"""
from __future__ import annotations

import hashlib
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd

import common
from common import base
import run_experiment as legacy
import run_topvenue_method_comparison as styles

METHODS = ["Median", "KNN", "MICE", "MissForest", "SoftImpute",
           "SoftImpute-rank30", "Low-rank SVD", "GAIN-style",
           "DeepForest-style", "SAITS-style", "Tuned DAE", "Ours-L1", "Ours-L2"]
_median_cache = OrderedDict()
_conversion_events = []


def fast_group_median(data, mask):
    """Equivalent grouped median with >=3 observations, computed by groups."""
    key = (id(data), hashlib.sha256(mask.tobytes()).digest())
    cached = _median_cache.get(key)
    if cached is not None and cached[0] is data:
        return cached[1].copy()
    x = np.where(mask, data.model_values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
        pred = np.tile(np.where(np.isfinite(med), med, 0.0), (x.shape[0], 1))
        contexts = data.context.astype(str).fillna("")
        # Region first, then the more specific joint context overwrites it.
        context_sets = [["region_id"]] if "region_id" in contexts else []
        if len(contexts.columns):
            context_sets.append(list(contexts.columns))
        for cols in context_sets:
            for indices in contexts.groupby(cols, sort=False, dropna=False).indices.values():
                sub = x[indices]
                values = np.nanmedian(sub, axis=0)
                valid = np.isfinite(values) & (np.isfinite(sub).sum(axis=0) >= 3)
                pred[np.ix_(indices, np.flatnonzero(valid))] = values[valid]
    _median_cache[key] = (data, pred)
    while len(_median_cache) > 24:
        _median_cache.popitem(last=False)
    return pred.copy()


base.fill_group_median = fast_group_median


def _style_targets(data, train_mask, limit=24):
    counts = (~train_mask).sum(axis=0)
    eligible = np.flatnonzero((train_mask.sum(axis=0) >= 18) & (counts > 0))
    return eligible[np.argsort(-counts[eligible], kind="stable")[:limit]]


styles._target_columns = _style_targets


def validation_mask(bundle, seed, offset, rate, minimum, fallback_rate=None):
    eligible = bundle.fixed_mask.copy()
    eligible[:, eligible.sum(axis=0) < minimum] = False
    rng = np.random.default_rng(seed + offset)
    mask = eligible & (rng.random(eligible.shape) < rate)
    if fallback_rate and mask.sum() < 300:
        mask = eligible & (rng.random(eligible.shape) < fallback_rate)
    return mask


def fold_bundle(bundle, mask):
    return common.split_data(bundle.schema, bundle.test_mask, fit_mask=mask)


def _convert(source, dest, pred):
    # Percent divisor decisions may differ across folds; pass source units.
    original = common.to_original_units(source, pred, restore_fixed=False)
    physical = original / dest.transforms.percent_divisor.to_numpy()[None, :]
    converted = common.to_normalized(dest, physical)
    invalid = ~np.isfinite(converted)
    if invalid.any():
        fallback = legacy.stat_imputer(dest.data, dest.fixed_mask, "median")
        _conversion_events.append(dict(stage="coordinate_conversion_fallback",
                                       nonfinite_cells=int(invalid.sum()),
                                       reason="incompatible_fold_transform_or_overflow"))
        converted = np.where(invalid, fallback, converted)
    return converted


def _experts(bundle, seed):
    d, m = bundle.data, bundle.fixed_mask
    return np.stack([
        fast_group_median(d, m), base.weighted_city_knn(d, m, k=14),
        base.matrix_factorization(d, m, rank=14, epochs=34, seed=seed, use_evidence=False),
        legacy.softimpute(d, m, rank=20, shrink=.12, epochs=22),
    ])


def _group_stack(bundle, seed, logs):
    val = validation_mask(bundle, seed, 601, .09, 18, .16)
    fit = fold_bundle(bundle, bundle.fixed_mask & ~val)
    fit_experts = _experts(fit, seed + 7)
    y = fit.truth_norm
    prior = np.array([.28, .24, .30, .18])
    global_w = legacy.convex_weights(fit_experts[:, val].T, y[val], prior=prior, ridge=.10)
    groups = np.array([base.group_id(f) for f in bundle.data.features])
    final_experts = _experts(bundle, seed + 19)
    final_in_fit = np.stack([_convert(bundle, fit, p) for p in final_experts])
    pred = np.zeros_like(bundle.truth_norm)
    residual = np.abs(fit_experts[:, val].T @ global_w - y[val])
    global_scale = float(np.median(residual)) if residual.size else .4
    residual_scale = np.full_like(pred, global_scale)
    for g in sorted(set(groups)):
        cols = groups == g
        gv = val & cols[None, :]
        w = legacy.convex_weights(fit_experts[:, gv].T, y[gv], prior=global_w, ridge=.16)
        pred[:, cols] = np.tensordot(w, final_in_fit[:, :, cols], axes=(0, 0))
        if gv.sum() >= 12:
            residual_scale[:, cols] = np.median(np.abs(fit_experts[:, gv].T @ w - y[gv]))
        logs.append(dict(stage="inner_group_gate", group=g, validation_cells=int(gv.sum()),
                         weights=w.tolist(), objective="squared", seed=seed))
    pred = _convert(fit, bundle, pred)
    residual_scale *= fit.data.feature_scale[None, :] / bundle.data.feature_scale[None, :]
    gap = 1 - bundle.fixed_mask.mean(axis=0)
    sparse = np.clip((gap - .70) / .28, 0, .72)
    pred = (1 - sparse)[None, :] * pred + sparse[None, :] * final_experts[0]
    unc = .38 * np.std(final_experts, axis=0) + .38 * residual_scale + .14 * gap[None, :] + .045
    return pred, np.maximum(unc, 1e-4)


def _candidates(bundle, seed, logs):
    d, m = bundle.data, bundle.fixed_mask
    core, core_unc = _group_stack(bundle, seed + 13, logs)
    arr = np.stack([
        legacy.stat_imputer(d, m, "median"),
        legacy.softimpute(d, m, rank=20, shrink=.12, epochs=26),
        base.matrix_factorization(d, m, rank=14, epochs=36, seed=seed, use_evidence=False),
        core,
    ])
    return arr, core_unc


def _pccm(bundle, head, seed, logs):
    l2 = head == "Ours-L2"
    val = validation_mask(bundle, seed, 4401 if l2 else 3301, .16 if l2 else .13,
                          24, .22 if l2 else .19)
    fit = fold_bundle(bundle, bundle.fixed_mask & ~val)
    fit_candidates, fit_unc = _candidates(fit, seed + (11 if l2 else 7), logs)
    groups = np.array([base.group_id(f) for f in bundle.data.features])
    prior = np.array([.10, .42, .24, .24] if l2 else [.30, .28, .18, .24])
    solver = legacy.convex_weights if l2 else legacy.robust_convex_weights
    global_w = solver(fit_candidates[:, val].T, fit.truth_norm[val], prior=prior,
                      ridge=.07 if l2 else .08)
    weights = {}
    bias = np.zeros(len(groups))
    scales = np.full(len(groups), np.nan)
    for g in sorted(set(groups)):
        gv = val & (groups == g)[None, :]
        w = solver(fit_candidates[:, gv].T, fit.truth_norm[gv], prior=global_w,
                   ridge=.11 if l2 else .12)
        weights[g] = w
        logs.append(dict(stage="outer_stack", group=g, head=head, validation_cells=int(gv.sum()),
                         weights=w.tolist(), seed=seed,
                         objective="squared" if l2 else "0.55_smooth_absolute_plus_0.45_squared"))
    for j, g in enumerate(groups):
        rows = val[:, j]
        if rows.sum() >= 10:
            res = fit.truth_norm[rows, j] - fit_candidates[:, rows, j].T @ weights[g]
            bias[j] = .55 * np.median(res) if not l2 else 0
            scales[j] = np.median(np.abs(res - np.median(res)))
    finite_scales = scales[np.isfinite(scales)]
    fallback = max(float(np.median(finite_scales)), .08) if finite_scales.size else .08
    scales = np.where(np.isfinite(scales) & (scales > 1e-4), scales, fallback)
    # Apply the fitted stack in the training-fold coordinates, then transform
    # its completed output into the final training coordinates.
    final, core_unc = _candidates(bundle, seed + (31 if l2 else 29), logs)
    final_in_fit = np.stack([_convert(bundle, fit, a) for a in final])
    stack_fit_coords = np.zeros_like(bundle.truth_norm)
    validation_stack = np.zeros_like(bundle.truth_norm)
    for j, g in enumerate(groups):
        stack_fit_coords[:, j] = final_in_fit[:, :, j].T @ weights[g] + bias[j]
        validation_stack[:, j] = fit_candidates[:, :, j].T @ weights[g]
    stack = _convert(fit, bundle, stack_fit_coords)
    alpha = 1.0
    if l2:
        soft_fit = legacy.softimpute(fit.data, fit.fixed_mask, rank=30, shrink=.18, epochs=40)
        options = []
        for a in [0., .15, .30, .45, .60, .75, .90, 1.]:
            p, _ = common.fixed_projection(fit, a * validation_stack + (1 - a) * soft_fit)
            mse = float(np.mean((p[val] - fit.truth_norm[val]) ** 2)) if val.any() else 0.
            options.append((mse, a))
            logs.append(dict(stage="l2_alpha_selection", head=head, alpha=a,
                             validation_mse=mse, validation_cells=int(val.sum()), seed=seed))
        alpha = min(options, key=lambda item: item[0])[1]
        soft = legacy.softimpute(bundle.data, bundle.fixed_mask, rank=30, shrink=.18, epochs=40)
        pred = alpha * stack + (1 - alpha) * soft
        unc = .52 * np.std(final, axis=0) + .30 * core_unc + .18 * np.abs(stack - soft)
    else:
        pred = stack
        residual_final = scales * fit.data.feature_scale / bundle.data.feature_scale
        unc = .44 * np.std(final, axis=0) + .34 * residual_final[None, :] + .14 * (1 - bundle.fixed_mask.mean(axis=0))[None, :] + .08 * core_unc
    logs.append(dict(stage="selection_summary", head=head, selected_alpha=alpha,
                     selected_beta=0.0, evidence="disabled_for_point_benchmark", seed=seed))
    return pred, np.maximum(unc, 1e-4)


def predict(bundle, method, seed):
    """Return raw normalized predictions, uncertainty, and selection records."""
    logs = []
    _conversion_events.clear()
    d, m = bundle.data, bundle.fixed_mask
    if method in ("Ours-L1", "Ours-L2"):
        pred, unc = _pccm(bundle, method, seed, logs)
        invalid = ~np.isfinite(pred)
        if invalid.any():
            fallback = legacy.stat_imputer(d, m, "median")
            pred = np.where(invalid, fallback, pred)
            logs.append(dict(stage="nonfinite_prediction_fallback", nonfinite_cells=int(invalid.sum())))
        logs.extend(_conversion_events)
        return pred, np.maximum(np.nan_to_num(unc, nan=1., posinf=1e6, neginf=1e-4), 1e-4), logs
    if method == "Median":
        pred = legacy.stat_imputer(d, m, "median")
    elif method == "KNN":
        pred = base.weighted_city_knn(d, m, k=10)
    elif method == "MICE":
        pred = legacy.mice_ridge_imputer(d, m, iterations=4, max_features=42)
    elif method == "MissForest":
        pred = legacy.missforest_imputer(d, m, seed=seed, iterations=2, trees=5)
    elif method in ("SoftImpute", "SoftImpute-rank30"):
        rank, shrink, epochs = (30, .18, 40) if method.endswith("rank30") else (18, .16, 32)
        pred = legacy.softimpute(d, m, rank=rank, shrink=shrink, epochs=epochs)
    elif method == "Low-rank SVD":
        pred = base.matrix_factorization(d, m, rank=14, epochs=34, seed=seed, use_evidence=False)
    elif method == "GAIN-style":
        pred = legacy.gain_style_imputer(d, m, seed=seed)
    elif method == "DeepForest-style":
        # Import errors propagate: no silent substitution of median for baseline.
        pred = styles.deepforest_imputer(d, m, seed=seed)
    elif method == "SAITS-style":
        pred = styles.saits_imputer(d, m, seed=seed)
    elif method == "Tuned DAE":
        val = validation_mask(bundle, seed, 9101, .10, 18)
        fit = fold_bundle(bundle, m & ~val)
        grid = [dict(hidden=28, noise=.12, lr=.008, epochs=70),
                dict(hidden=44, noise=.18, lr=.010, epochs=80),
                dict(hidden=64, noise=.25, lr=.006, epochs=90)]
        choices = []
        for i, params in enumerate(grid):
            p = legacy.denoising_autoencoder_imputer(fit.data, fit.fixed_mask, seed=seed+100*i, **params)
            err = p[val] - fit.truth_norm[val]
            mae, rmse = (float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))) if err.size else (0.,0.)
            choices.append((mae, rmse, i))
            logs.append(dict(stage="dae_tuning", parameters=params, validation_mae=mae,
                             validation_rmse=rmse, seed=seed))
        selected = min(choices)[2]
        pred = legacy.denoising_autoencoder_imputer(d, m, seed=seed+999, **grid[selected])
        logs.append(dict(stage="dae_selection", selected=grid[selected], seed=seed))
    else:
        raise ValueError(method)
    fallback = legacy.stat_imputer(d, m, "median")
    pred = np.where(np.isfinite(pred), pred, fallback)
    scale = np.nanstd(np.where(m, d.model_values, np.nan), axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.)
    unc = .45 * np.abs(pred - fallback) + scale[None, :] * (.35 + (1-m.mean(axis=0))[None, :] + .2 * (1-m.mean(axis=1))[:, None])
    return pred, np.maximum(unc, 1e-4), logs
