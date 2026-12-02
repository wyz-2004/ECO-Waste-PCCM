"""Field-stratified and source-variable-grouped evaluation for E2.

The pooled legacy protocol masks individual encoded cells. ``grouped_mask``
instead draws once per (row, original field), hiding all one-hot siblings.
No feature is dropped to make an evaluation subset appear more favourable.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd


SEMANTIC_CLASSES = (
    "composition", "treatment", "separation", "generation", "coverage",
    "cost", "other_continuous",
)


def semantic_class(feature: str, binary_features: Iterable[str] = ()) -> str:
    """Return an exclusive field class; encoded/binary fields stay separate."""
    if "::" in feature or feature in binary_features:
        return "binary"
    name = feature.lower()
    if name.startswith("composition_msw_"):
        return "composition"
    if name.startswith("waste_treatment_") or name == "waste_uncollected_percent":
        return "treatment"
    if name.startswith("separation_"):
        return "separation"
    if "coverage" in name or name.startswith("waste_collection_"):
        return "coverage"
    if any(term in name for term in ("budget", "cost", "expenditure", "revenue", "fee", "tariff")):
        return "cost"
    if name.startswith(("msw_total_", "population_", "non_msw_")) or name == "gdp":
        return "generation"
    return "other_continuous"


def feature_manifest(features: list[str], binary_features: Iterable[str]) -> pd.DataFrame:
    binary = set(binary_features)
    return pd.DataFrame([
        {
            "feature_index": j,
            "feature": feature,
            "original_field": feature.split("::", 1)[0],
            "semantic_class": semantic_class(feature, binary),
            "encoding": "one_hot" if "::" in feature else "binary" if feature in binary else "continuous",
        }
        for j, feature in enumerate(features)
    ])


def _validate_arrays(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> None:
    if truth.ndim != 2 or truth.shape != pred.shape or truth.shape != mask.shape:
        raise ValueError("truth, predictions and mask must have the same 2-D shape")
    if np.any(mask & (~np.isfinite(truth) | ~np.isfinite(pred))):
        raise ValueError("All scored cells require finite truth and predictions")


def _binary_metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    if not truth.size:
        return {key: np.nan for key in ("brier", "log_loss", "accuracy", "f1")}
    if np.any((truth != 0) & (truth != 1)):
        raise ValueError("Binary scores require original 0/1 truth, not normalized values")
    if np.any((pred < -1e-10) | (pred > 1 + 1e-10)):
        raise ValueError("Binary scores require delivered probabilities in [0,1]")
    prob = np.clip(pred, 0.0, 1.0)
    log_prob = np.clip(prob, 1e-12, 1 - 1e-12)
    hard = prob >= 0.5
    actual = truth == 1
    tp = int(np.sum(hard & actual))
    fp = int(np.sum(hard & ~actual))
    fn = int(np.sum(~hard & actual))
    return {
        "brier": float(np.mean((prob - truth) ** 2)),
        "log_loss": float(-np.mean(truth * np.log(log_prob) + (1 - truth) * np.log(1 - log_prob))),
        "accuracy": float(np.mean(hard == actual)),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
    }


def evaluate_strata(
    truth_norm: np.ndarray,
    pred_norm: np.ndarray,
    test_mask: np.ndarray,
    features: list[str],
    binary_features: Iterable[str],
    *,
    truth_physical: np.ndarray | None = None,
    pred_physical: np.ndarray | None = None,
) -> list[dict[str, object]]:
    """Score pooled, continuous, binary, encoding and semantic field subsets.

    NMAE/NRMSE use training-fitted normalized units. Macro values are the
    unweighted means of individual scored columns' MAE/RMSE. Binary scores
    require inverse-transformed physical probabilities; they are omitted
    (NaN) if no physical arrays are supplied. Missing predictions are errors,
    never silently removed from the denominator.
    """
    truth = np.asarray(truth_norm, dtype=float)
    pred = np.asarray(pred_norm, dtype=float)
    mask = np.asarray(test_mask, dtype=bool)
    _validate_arrays(truth, pred, mask)
    if len(features) != truth.shape[1]:
        raise ValueError("Feature count differs from array width")
    binary = set(binary_features)
    binary_cols = np.array(["::" in f or f in binary for f in features])
    one_hot = np.array(["::" in f for f in features])
    classes = np.array([semantic_class(f, binary) for f in features])
    selectors = {
        "all": np.ones(len(features), dtype=bool),
        "continuous": ~binary_cols,
        "binary": binary_cols,
        "one_hot": one_hot,
        "native_binary": binary_cols & ~one_hot,
        **{name: classes == name for name in SEMANTIC_CLASSES},
    }
    if (truth_physical is None) != (pred_physical is None):
        raise ValueError("Provide both truth_physical and pred_physical")
    if truth_physical is not None:
        truth_physical = np.asarray(truth_physical, dtype=float)
        pred_physical = np.asarray(pred_physical, dtype=float)
        _validate_arrays(truth_physical, pred_physical, mask)
    rows: list[dict[str, object]] = []
    for name, columns in selectors.items():
        selected = mask & columns[None, :]
        counts = selected.sum(axis=0)
        present = counts > 0
        errors = pred - truth
        n_cells = int(selected.sum())
        if n_cells:
            residual = errors[selected]
            per_mae = np.nansum(np.where(selected, np.abs(errors), np.nan), axis=0)[present] / counts[present]
            per_mse = np.nansum(np.where(selected, errors ** 2, np.nan), axis=0)[present] / counts[present]
            numeric = {
                "mae_norm": float(np.mean(np.abs(residual))),
                "rmse_norm": float(np.sqrt(np.mean(residual ** 2))),
                "macro_mae_norm": float(np.mean(per_mae)),
                "macro_rmse_norm": float(np.mean(np.sqrt(per_mse))),
            }
        else:
            numeric = {key: np.nan for key in ("mae_norm", "rmse_norm", "macro_mae_norm", "macro_rmse_norm")}
        row: dict[str, object] = {
            "stratum": name,
            "n_cells": n_cells,
            "n_features": int(present.sum()),
            **numeric,
            **{key: np.nan for key in ("brier", "log_loss", "accuracy", "f1")},
        }
        if name in ("binary", "one_hot", "native_binary") and truth_physical is not None:
            row.update(_binary_metrics(truth_physical[selected], pred_physical[selected]))
        rows.append(row)
    return rows


def grouped_mask(schema, rate: float = 0.20, seed: int = 11) -> np.ndarray:
    """Mask source fields rather than independently mask one-hot siblings.

    Frozen legacy features and observations define eligibility. A field has to
    be observed in at least 20 rows (the legacy benchmark threshold). Each
    selected row hides every encoded sibling of that original source field;
    no observed sibling can disclose the target category.
    """
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0,1]")
    observed = np.asarray(schema.observed_mask, dtype=bool)
    groups: dict[str, list[int]] = defaultdict(list)
    for j, feature in enumerate(schema.features):
        groups[feature.split("::", 1)[0]].append(j)
    rng = np.random.default_rng(seed)
    result = np.zeros_like(observed, dtype=bool)
    for columns in groups.values():
        complete = observed[:, columns].all(axis=1)
        if int(complete.sum()) < 20:
            continue
        rows = complete & (rng.random(observed.shape[0]) < rate)
        result[np.ix_(rows, columns)] = True
    return result


def evaluate_category_groups(
    truth_physical: np.ndarray,
    pred_physical: np.ndarray,
    test_mask: np.ndarray,
    features: list[str],
) -> list[dict[str, object]]:
    """Evaluate fully hidden categorical source variables as vector outcomes.

    Frozen schema may omit rare labels, so an all-zero true vector is retained
    as 'unrepresented category'. We report exact thresholded-vector accuracy
    and the sum of indicator Brier losses without forcing the indicators to
    sum to one or inventing an unobserved category probability.
    """
    truth = np.asarray(truth_physical, dtype=float)
    pred = np.asarray(pred_physical, dtype=float)
    mask = np.asarray(test_mask, dtype=bool)
    _validate_arrays(truth, pred, mask)
    groups: dict[str, list[int]] = defaultdict(list)
    for j, feature in enumerate(features):
        if "::" in feature:
            groups[feature.split("::", 1)[0]].append(j)
    rows = []
    for field, columns in groups.items():
        scored_rows = mask[:, columns].all(axis=1)
        if not scored_rows.any():
            continue
        actual = truth[scored_rows][:, columns]
        prob = pred[scored_rows][:, columns]
        # The same validity conditions as individual binary probability scores.
        _binary_metrics(actual.ravel(), prob.ravel())
        hard = prob >= 0.5
        rows.append({
            "original_field": field,
            "n_rows": int(scored_rows.sum()),
            "n_encoded_columns": len(columns),
            "n_unrepresented_category_rows": int(np.sum(actual.sum(axis=1) == 0)),
            "exact_vector_accuracy": float(np.mean(np.all(hard == (actual == 1), axis=1))),
            "indicator_brier_sum": float(np.mean(np.sum((np.clip(prob, 0, 1) - actual) ** 2, axis=1))),
        })
    return rows


def summarize_strata(frame: pd.DataFrame, keys: list[str] | None = None) -> pd.DataFrame:
    """Mean and between-seed SD; never treat cells as independent replicates."""
    keys = keys or [column for column in ("protocol", "method", "stratum") if column in frame]
    numeric = [column for column in frame if column not in keys + ["seed"] and pd.api.types.is_numeric_dtype(frame[column])]
    grouped = frame.groupby(keys, dropna=False)
    means = grouped[numeric].mean().reset_index()
    deviations = grouped[numeric].std(ddof=1).add_suffix("_std").reset_index()
    return means.merge(deviations, on=keys).merge(grouped.size().rename("seeds").reset_index(), on=keys)


# Short public spelling shared with the experiment runner.
evaluate_categories = evaluate_category_groups

