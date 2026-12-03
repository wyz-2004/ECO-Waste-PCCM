"""Deterministic tree experts fitted exclusively to the supplied visible cells.

This module does not import the benchmark Bundle or accept a truth array.  In
particular, values outside ``mask`` are discarded before statistics, features,
hashing, or fitting.  The original scientific sources are not modified.

``missforest`` reproduces the frozen, custom shallow-tree baseline in
``run_experiment.missforest_imputer(iterations=2, trees=5)``. ``extratrees`` is a
new, prospectively fixed expert, not a relabelled reproduction of that baseline.
Both return predictions in the coordinates supplied in ``data.model_values``;
preprocessing, validation, stacking and physical projection belong to the caller.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable
import warnings

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT / "outputs/model_improvement_20261202/cache/tree_experts"
IMPLEMENTATION_VERSION = "visible-tree-experts-v1"

# Frozen before any new development or held-out scores are computed.
_CONFIGS = {
    "missforest": {
        "implementation": "legacy_custom_bootstrap_shallow_trees",
        "iterations": 2,
        "trees": 5,
        "min_observed_target": 18,
        "predictor_min_visible_fraction": 0.08,
        "max_predictors": 36,
        "predictors_per_tree": 24,
        "depth": 3,
        "min_leaf": 8,
        "node_max_features": 18,
        "update_weight": 0.35,
        "hidden_clip": [-8.0, 8.0],
        "cpu_threads": 1,
    },
    "extratrees": {
        "implementation": "sklearn_ExtraTreesRegressor_iterative",
        "iterations": 3,
        "trees": 120,
        "min_observed_target": 18,
        "predictor_min_visible_fraction": 0.08,
        "max_predictors": 36,
        "min_samples_leaf": 3,
        "max_features": 1.0,
        "max_depth": None,
        "bootstrap": False,
        "criterion": "squared_error",
        "update_weight": 0.35,
        "hidden_clip": None,
        "cpu_threads": 1,
    },
}


def frozen_config(mode: str = "missforest") -> dict[str, Any]:
    """Return a defensive copy of the prospective, non-tunable preset."""
    if mode not in _CONFIGS:
        raise ValueError(f"Unknown tree mode {mode!r}; choose {tuple(_CONFIGS)}")
    return json.loads(json.dumps(_CONFIGS[mode]))


def _sanitize(data: Any, mask: np.ndarray):
    # The only numeric data attribute read by the fitting implementation.
    supplied = np.asarray(data.model_values, dtype=float)
    supplied_mask = np.asarray(mask)
    if supplied.ndim != 2 or min(supplied.shape) < 1:
        raise ValueError("model_values must be a nonempty two-dimensional matrix")
    if supplied_mask.shape != supplied.shape:
        raise ValueError("mask and model_values must have the same shape")
    if supplied_mask.dtype != np.bool_:
        if not np.isin(supplied_mask, [0, 1]).all():
            raise ValueError("mask must contain only boolean or 0/1 values")
    m = np.asarray(supplied_mask, dtype=bool).copy()
    # Hidden placeholders, even finite or infinite placeholders, cannot enter a
    # statistic, tree, fallback or cache key after this statement.
    x = np.where(m, supplied, np.nan)
    if not np.isfinite(x[m]).all():
        raise ValueError("Every visible model value must be finite")
    if hasattr(data, "context"):
        context = data.context.copy()
        if not isinstance(context, pd.DataFrame) or len(context) != len(x):
            raise ValueError("context must be a DataFrame with one row per sample")
        if context.columns.duplicated().any():
            raise ValueError("context column names must be unique")
        # Preserve the current baseline's exact context casting semantics.
        context = context.astype(str).fillna("")
    else:
        context = pd.DataFrame(index=np.arange(len(x)))
    return x, m, context


def _targets(target_columns: Iterable[int] | None, n_columns: int) -> np.ndarray:
    if target_columns is None:
        return np.arange(n_columns, dtype=int)
    columns = np.asarray(list(target_columns))
    if columns.size == 0:
        return np.empty(0, dtype=int)
    if columns.ndim != 1 or not np.issubdtype(columns.dtype, np.integer):
        raise ValueError("target_columns must be integer column indices")
    if np.any(columns < 0) or np.any(columns >= n_columns):
        raise ValueError("target column index is out of bounds")
    return np.unique(columns.astype(int))


def _column_median(x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.nanmedian(x, axis=0)
    return np.where(np.isfinite(values), values, 0.0)


def _group_median(x: np.ndarray, context: pd.DataFrame) -> np.ndarray:
    """Exact current supplemental baseline initialization, with masked x."""
    pred = np.tile(_column_median(x), (x.shape[0], 1))
    context_sets = [["region_id"]] if "region_id" in context else []
    if len(context.columns):
        context_sets.append(list(context.columns))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for cols in context_sets:
            for indices in context.groupby(cols, sort=False, dropna=False).indices.values():
                sub = x[indices]
                values = np.nanmedian(sub, axis=0)
                valid = np.isfinite(values) & (np.isfinite(sub).sum(axis=0) >= 3)
                pred[np.ix_(indices, np.flatnonzero(valid))] = values[valid]
    return pred


def _choose_predictors(m: np.ndarray, target: int, max_features: int) -> np.ndarray:
    observed = m.mean(axis=0)
    candidates = np.where(observed >= 0.08)[0]
    candidates = candidates[candidates != target]
    if len(candidates) <= max_features:
        return candidates
    order = np.argsort(observed[candidates])[::-1]
    return candidates[order[:max_features]]


def _legacy_tree_predict(x_train, y_train, x_test, rng, depth=3, min_leaf=8,
                         max_features=18):
    """Copied, without algorithm changes, from the frozen shallow-tree baseline."""
    def build(indices, remaining_depth):
        y = y_train[indices]
        value = float(y.mean()) if len(y) else 0.0
        if remaining_depth == 0 or len(indices) < 2 * min_leaf or float(np.var(y)) < 1e-8:
            return {"value": value}
        p = x_train.shape[1]
        features = rng.choice(p, size=min(max_features, p), replace=False)
        best = None
        best_loss = np.inf
        for feature in features:
            values = x_train[indices, feature]
            thresholds = np.unique(np.quantile(values, [.25, .5, .75]))
            for threshold in thresholds:
                left = indices[values <= threshold]
                right = indices[values > threshold]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                loss = float(np.var(y_train[left]) * len(left) +
                             np.var(y_train[right]) * len(right))
                if loss < best_loss:
                    best_loss = loss
                    best = (feature, float(threshold), left, right)
        if best is None:
            return {"value": value}
        feature, threshold, left, right = best
        return {"value": value, "feature": feature, "threshold": threshold,
                "left": build(left, remaining_depth - 1),
                "right": build(right, remaining_depth - 1)}

    def apply_one(node, row):
        while "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        return float(node["value"])

    root = build(np.arange(x_train.shape[0]), depth)
    return np.array([apply_one(root, row) for row in x_test], dtype=float)


def _fit(x, m, context, seed, mode, selected_targets, config):
    rng = np.random.default_rng(seed)
    group = _group_median(x, context)
    filled = np.where(m, x, group)
    order = np.argsort(m.mean(axis=0))
    allowed = np.zeros(x.shape[1], dtype=bool)
    allowed[selected_targets] = True
    eligible = [int(j) for j in order if allowed[j] and
                m[:, j].sum() >= config["min_observed_target"] and (~m[:, j]).any() and
                len(_choose_predictors(m, int(j), config["max_predictors"])) >= 2]
    fit_count = 0
    if mode == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
    for _round in range(config["iterations"]):
        for j in eligible:
            observed = m[:, j]
            missing = ~observed
            predictors = _choose_predictors(m, j, config["max_predictors"])
            if mode == "missforest":
                preds = []
                for _tree in range(config["trees"]):
                    boot = rng.choice(np.where(observed)[0], size=int(observed.sum()), replace=True)
                    subset = rng.choice(predictors, size=min(len(predictors), config["predictors_per_tree"]),
                                        replace=False)
                    preds.append(_legacy_tree_predict(
                        filled[boot][:, subset], x[boot, j], filled[missing][:, subset], rng,
                        depth=config["depth"], min_leaf=config["min_leaf"],
                        max_features=config["node_max_features"]))
                estimate = np.mean(preds, axis=0)
            else:
                # All predictors are imputed from visible cells, including
                # optional percentage and one-hot columns.  Every target label
                # below is an observed target value under m.
                forest = ExtraTreesRegressor(
                    n_estimators=config["trees"], criterion=config["criterion"],
                    min_samples_leaf=config["min_samples_leaf"],
                    max_features=config["max_features"], max_depth=config["max_depth"],
                    bootstrap=config["bootstrap"], n_jobs=config["cpu_threads"],
                    random_state=int(rng.integers(0, 2**31 - 1)))
                forest.fit(filled[observed][:, predictors], x[observed, j])
                estimate = forest.predict(filled[missing][:, predictors])
            # Keep the literal arithmetic identical to the baseline, including
            # the 0.65 representation (1 - 0.35 is not assumed bit-identical).
            filled[missing, j] = .65 * filled[missing, j] + .35 * estimate
            fit_count += 1
        # The frozen legacy baseline retains its original clipping. The new
        # ExtraTrees expert uses observed-label averages and no arbitrary
        # normalized-space cap; physical constraints remain the caller's job.
        hidden = (filled if config["hidden_clip"] is None else
                  np.clip(filled, *config["hidden_clip"]))
        filled = np.where(m, x, hidden)
    pred = np.where(np.isfinite(filled), filled, group)
    pred = np.where(m, x, pred)
    return pred, {"fitted_targets": eligible, "target_fits_across_rounds": fit_count,
                  "trees_fitted": fit_count * config["trees"],
                  "fallback_targets": [int(j) for j in selected_targets if int(j) not in eligible]}


def _uncertainty(x, m, pred):
    fallback = np.tile(_column_median(x), (len(x), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = np.nanstd(x, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.0)
    unc = .45 * np.abs(pred - fallback) + scale[None, :] * (
        .35 + (1 - m.mean(axis=0))[None, :] + .2 * (1 - m.mean(axis=1))[:, None])
    return np.maximum(unc, 1e-4)


def _input_hash(x, m, context):
    digest = hashlib.sha256()
    digest.update(np.asarray(x.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(m, dtype=np.uint8, order="C").tobytes())
    # Canonical hidden zeros make placeholder changes and NaN payloads irrelevant.
    digest.update(np.asarray(np.where(m, x, 0.0), dtype="<f8", order="C").tobytes())
    digest.update(context.to_json(orient="split", force_ascii=True, index=False).encode("utf-8"))
    return digest.hexdigest()


def _inside_workspace(path):
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Cache directory must be inside {ROOT}")
    return resolved


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_tree(data: Any, mask: np.ndarray, seed: int, mode: str = "missforest", *,
                 target_columns: Iterable[int] | None = None,
                 cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
                 use_cache: bool = True):
    """Return ``(pred, unc, metadata)`` from visible cells and static context.

    ``data`` needs only ``model_values`` and, optionally, a static ``context``
    DataFrame.  Supply a *fold-specific* object in that fold's fitted coordinates.
    The fitting mask is authoritative even if hidden placeholders are finite.
    ``target_columns`` optionally limits iterative fitting to continuous targets;
    every encoded column may still act as a predictor.  Unselected missing
    targets retain the grouped-median initialization. Visible values are exact.

    Configuration is deliberately frozen; there is no score-driven search here.
    The uncertainty array reproduces the baseline's heuristic and is not a
    calibrated predictive interval. ``cache_dir=None`` disables persistent cache.
    """
    started = time.perf_counter()
    config = frozen_config(mode)
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    x, m, context = _sanitize(data, mask)
    targets = _targets(target_columns, x.shape[1])
    visible_hash = _input_hash(x, m, context)
    versions = {"numpy": np.__version__, "pandas": pd.__version__}
    if mode == "extratrees":
        import sklearn
        versions["scikit_learn"] = sklearn.__version__
    identity = {"implementation_version": IMPLEMENTATION_VERSION,
                "module_sha256": _sha_file(__file__), "mode": mode,
                "seed": seed, "config": config, "versions": versions,
                "visible_input_sha256": visible_hash,
                "visible_mask_sha256": hashlib.sha256(np.asarray(m, dtype=np.uint8).tobytes()).hexdigest(),
                "target_columns": targets.tolist()}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cache = _inside_workspace(cache_dir) if cache_dir is not None and use_cache else None
    cache_error = None
    if cache is not None:
        payload_path = cache / f"{key}.npz"
        metadata_path = cache / f"{key}.json"
        if payload_path.is_file() and metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata["cache_key"] != key or metadata["payload_sha256"] != _sha_file(payload_path):
                    raise ValueError("cache checksum or identity mismatch")
                with np.load(payload_path, allow_pickle=False) as payload:
                    pred, unc = payload["pred"], payload["unc"]
                if pred.shape != x.shape or unc.shape != x.shape:
                    raise ValueError("cached array shape mismatch")
                if not np.isfinite(pred).all() or not np.isfinite(unc).all() or (unc < 1e-4).any():
                    raise ValueError("cached arrays are nonfinite or uncertainty is invalid")
                if not np.array_equal(pred[m], x[m]):
                    raise ValueError("cached predictions did not preserve visible values")
                metadata.update(cache_hit=True, elapsed_seconds=time.perf_counter() - started)
                return pred, unc, metadata
            except (OSError, ValueError, KeyError, EOFError) as error:
                cache_error = f"{type(error).__name__}: {error}"
    fit_started = time.perf_counter()
    pred, fit_metadata = _fit(x, m, context, seed, mode, targets, config)
    unc = _uncertainty(x, m, pred)
    fit_seconds = time.perf_counter() - fit_started
    if not np.isfinite(pred).all() or not np.isfinite(unc).all():
        raise RuntimeError("Tree expert returned nonfinite values")
    metadata = {
        **identity, **fit_metadata, "shape": list(x.shape),
        "visible_cells": int(m.sum()), "hidden_cells": int((~m).sum()),
        "cache_key": key, "cache_hit": False,
        "fit_seconds": fit_seconds, "elapsed_seconds": time.perf_counter() - started,
        "uncertainty": "uncalibrated_visible_only_baseline_heuristic",
        "access_boundary": ["model_values restricted by mask", "static context"],
        "coordinate_contract": "caller supplies fold-fitted normalized coordinates",
        "cache_rebuild_reason": cache_error,
    }
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        suffix = f".{os.getpid()}.{time.time_ns()}.tmp"
        payload_tmp = cache / f"{key}.npz{suffix}"
        metadata_tmp = cache / f"{key}.json{suffix}"
        try:
            with payload_tmp.open("wb") as handle:
                np.savez_compressed(handle, pred=pred, unc=unc)
            metadata["payload_sha256"] = _sha_file(payload_tmp)
            metadata["cache_payload"] = str(payload_path)
            metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=True, indent=2), encoding="utf-8")
            payload_tmp.replace(payload_path)
            metadata_tmp.replace(metadata_path)
        finally:
            payload_tmp.unlink(missing_ok=True)
            metadata_tmp.unlink(missing_ok=True)
    return pred, unc, metadata
