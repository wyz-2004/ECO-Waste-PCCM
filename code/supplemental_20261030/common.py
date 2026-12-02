"""Leakage-isolated preprocessing and fixed-observation workbook projection.

The 231-column representation is frozen from the submitted legacy feature schema.
This retrospective schema freeze is separate from fitting each split's transforms.
Closure groups reproduce the *code configuration*; their domain validity is not
established by a successful numerical projection.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
import ecowaste_core as base

SEEDS = [11, 23, 37, 53, 71, 89, 107, 131, 149, 173]
TOL = 1e-10


@dataclass
class Bundle:
    data: base.PreparedData
    truth_norm: np.ndarray
    physical: np.ndarray
    transforms: pd.DataFrame
    fixed_mask: np.ndarray
    observed_mask: np.ndarray
    test_mask: np.ndarray
    original_values: np.ndarray
    schema: base.PreparedData

    @property
    def truth(self) -> np.ndarray:
        return self.truth_norm


def load_schema() -> base.PreparedData:
    """Load legacy columns while disabling target-trained evidence reliability.

    Static metadata remains available, but target-trained evidence reliability is
    deliberately disabled. This function never writes or downloads anything.
    """
    city, codebook = base.read_inputs()
    old = base.learn_evidence_reliability
    base.learn_evidence_reliability = lambda d: (
        np.full_like(d.model_values, 0.55), pd.DataFrame(),
        pd.DataFrame([{"status": "disabled_until_training_split"}]),
    )
    try:
        schema = base.prepare_features(city, codebook)
    finally:
        base.learn_evidence_reliability = old
    # Only the legacy encoding and observed-cell inventory are retained here.
    # Actual model values/centres/scales are rebuilt from training below.
    schema.observed_mask = np.isfinite(schema.raw_values.to_numpy(dtype=float))
    return schema


def split_data(schema: base.PreparedData, test_mask: np.ndarray,
               fit_mask: np.ndarray | None = None) -> Bundle:
    """Fit units, log choices, centre and IQR using visible training cells only.

    Percent physical values are fractions. Other physical values are in source
    units. Ground truth is not clipped. The data object seen by imputers contains
    NaN at every unknown location, preventing all-column fallbacks from seeing
    held-out truth. A frozen legacy schema is necessary to preserve old masks;
    category vocabulary and feature inclusion are retrospective schema choices.
    """
    original = schema.raw_values.to_numpy(dtype=float).copy()
    observed = np.isfinite(original)
    test = np.asarray(test_mask, dtype=bool).copy()
    if test.shape != original.shape or np.any(test & ~observed):
        raise ValueError("test mask must select original finite observed cells")
    fixed = observed & ~test if fit_mask is None else np.asarray(fit_mask, bool).copy()
    if fixed.shape != original.shape or np.any(fixed & ~observed) or np.any(fixed & test):
        raise ValueError("fit mask must be finite observed cells disjoint from test")
    physical = original.copy()
    transformed = original.copy()
    records = []
    for j, feature in enumerate(schema.features):
        fit = original[fixed[:, j], j]
        is_fraction = feature in schema.percent_features
        divisor = 100.0 if is_fraction and fit.size and np.quantile(fit, 0.95) > 1.5 else 1.0
        physical[:, j] = original[:, j] / divisor
        use_log = bool(not is_fraction and fit.size and fit.min() >= 0 and np.quantile(fit, 0.95) > 1000)
        if use_log:
            with np.errstate(invalid="ignore", divide="ignore"):
                transformed[:, j] = np.log1p(original[:, j])
        else:
            transformed[:, j] = physical[:, j]
        visible = transformed[fixed[:, j], j]
        visible = visible[np.isfinite(visible)]
        centre = float(np.median(visible)) if visible.size else 0.0
        scale = float(np.quantile(visible, 0.75) - np.quantile(visible, 0.25)) if visible.size else 1.0
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = float(np.std(visible)) if visible.size else 1.0
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = 1.0
        records.append({"feature": feature, "fit_cells": int(fit.size), "percent_divisor": divisor,
                        "log1p": use_log, "centre": centre, "scale": scale,
                        "unit_decision": "fit_quantile" if fit.size else "no_training_values_default_identity"})
    transforms = pd.DataFrame(records)
    centre = transforms.centre.to_numpy()
    scale = transforms.scale.to_numpy()
    truth = (transformed - centre) / scale
    data = copy.copy(schema)
    data.model_values = np.where(fixed, truth, np.nan)
    data.observed_mask = fixed.copy()
    data.feature_mean = centre.copy()
    data.feature_scale = scale.copy()
    data.raw_values = pd.DataFrame(np.where(fixed, original, np.nan), columns=schema.features)
    # Raw source city fields must not become an alternate route to test truth.
    data.city = schema.city.copy()
    for col in data.city.columns:
        if col not in base.ID_COLS and col not in base.CONTEXT_COLS:
            data.city[col] = np.nan
    data.reliability = np.full_like(truth, 0.55)
    data.static_reliability = schema.static_reliability.copy()
    return Bundle(data, truth, physical, transforms, fixed, observed, test,
                  original, schema)


def update_known(bundle: Bundle, fixed_mask: np.ndarray) -> Bundle:
    """Reveal cells without refitting the initial preprocessing transforms."""
    fixed = np.asarray(fixed_mask, bool).copy()
    if fixed.shape != bundle.fixed_mask.shape or np.any(fixed & ~bundle.observed_mask):
        raise ValueError("known cells must be originally observed")
    data = copy.copy(bundle.data)
    data.model_values = np.where(fixed, bundle.truth_norm, np.nan)
    data.observed_mask = fixed.copy()
    data.raw_values = pd.DataFrame(np.where(fixed, bundle.original_values, np.nan), columns=data.features)
    return replace(bundle, data=data, fixed_mask=fixed, test_mask=bundle.test_mask & ~fixed)


def to_physical(bundle: Bundle, pred_norm: np.ndarray) -> np.ndarray:
    out = np.asarray(pred_norm, float) * bundle.data.feature_scale + bundle.data.feature_mean
    out = out.copy()
    for j in np.flatnonzero(bundle.transforms.log1p.to_numpy(bool)):
        with np.errstate(over="ignore", invalid="ignore"):
            out[:, j] = np.expm1(out[:, j])
    return out


def to_normalized(bundle: Bundle, physical: np.ndarray) -> np.ndarray:
    out = np.asarray(physical, float).copy()
    for j in np.flatnonzero(bundle.transforms.log1p.to_numpy(bool)):
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, j] = np.log1p(out[:, j])
    return (out - bundle.data.feature_mean) / bundle.data.feature_scale


def to_original_units(bundle: Bundle, pred_norm: np.ndarray,
                      restore_fixed: bool = True) -> np.ndarray:
    out = to_physical(bundle, pred_norm) * bundle.transforms.percent_divisor.to_numpy()[None, :]
    if restore_fixed:
        out[bundle.fixed_mask] = bundle.original_values[bundle.fixed_mask]
    return out


def closure_groups(features: list[str]) -> dict[str, list[int]]:
    definitions = {
        "composition": [j for j, f in enumerate(features) if f.startswith("composition_msw_") and f.endswith("_percent")],
        "separation": [j for j, f in enumerate(features) if f.startswith("separation_breakdown_") and f.endswith("_percent")],
        "treatment": [j for j, f in enumerate(features) if (f.startswith("waste_treatment_") and f.endswith("_percent")) or f == "waste_uncollected_percent"],
    }
    return {g: js for g, js in definitions.items() if len(js) >= 3}


def bounded_weighted_simplex(z: np.ndarray, scales: np.ndarray, total: float,
                             lower: np.ndarray | float = 0.0,
                             upper: np.ndarray | float = 1.0,
                             tol: float = TOL) -> np.ndarray:
    """Unique weighted Euclidean projection; never preclip the candidate.

    Objective sum(((x-z)/scales)**2), bounds and exact total. Positive scales
    yield x=clip(z-lambda*scales**2, lower, upper).
    """
    z = np.asarray(z, dtype=float)
    scales = np.asarray(scales, dtype=float)
    lo = np.broadcast_to(np.asarray(lower, float), z.shape)
    hi = np.broadcast_to(np.asarray(upper, float), z.shape)
    if z.ndim != 1 or scales.shape != z.shape or not np.isfinite(z).all():
        raise ValueError("finite one-dimensional candidates and matching scales required")
    if not np.isfinite(scales).all() or np.any(scales <= 0) or np.any(lo > hi):
        raise ValueError("positive finite scales and valid bounds required")
    if total < lo.sum() - tol or total > hi.sum() + tol:
        raise ValueError("infeasible residual total")
    if z.size == 0:
        if abs(total) <= tol:
            return z.copy()
        raise ValueError("nonzero residual with no free cells")
    if abs(total - lo.sum()) <= 1e-14:
        return lo.copy()
    if abs(total - hi.sum()) <= 1e-14:
        return hi.copy()
    # Normalising all scales by a common positive constant preserves the optimum.
    weights = (scales / max(float(scales.max()), 1e-300)) ** 2
    weights = np.maximum(weights, 1e-24)
    left = float(np.min((z - hi) / weights))
    right = float(np.max((z - lo) / weights))
    for _ in range(180):
        mid = left + (right - left) / 2
        x = np.clip(z - mid * weights, lo, hi)
        if x.sum() > total:
            left = mid
        else:
            right = mid
    x = np.clip(z - (left + right) / 2 * weights, lo, hi)
    # Correct only floating-point summation residual, preserving the optimum to
    # numerical precision; larger errors are a solver failure, never hidden.
    residual = float(total - x.sum())
    if abs(residual) > tol:
        raise ArithmeticError(f"weighted projection residual {residual}")
    if residual:
        slack = hi - x if residual > 0 else x - lo
        k = int(np.argmax(slack))
        if slack[k] >= abs(residual):
            x[k] += residual
    return x


def audit_physical(bundle: Bundle, physical: np.ndarray,
                   fixed_mask: np.ndarray | None = None,
                   tol: float = TOL) -> pd.DataFrame:
    """Audit the actual candidate/exported physical matrix, including review rows."""
    fixed = bundle.fixed_mask if fixed_mask is None else np.asarray(fixed_mask, bool)
    values = np.asarray(physical, float)
    rows = []
    for group, js in closure_groups(bundle.data.features).items():
        for i in range(values.shape[0]):
            fixed_j = fixed[i, js]
            observed = bundle.physical[i, js][fixed_j]
            residual = 1.0 - float(observed.sum())
            missing = int((~fixed_j).sum())
            bad_fixed = bool(np.any(~np.isfinite(observed)) or np.any(observed < -tol) or np.any(observed > 1 + tol))
            feasible = not bad_fixed and residual >= -tol and residual <= missing + tol
            block = values[i, js]
            closure_error = float(abs(block.sum() - 1)) if np.isfinite(block).all() else np.inf
            bound_error = float(max(np.max(np.maximum(-block, 0)), np.max(np.maximum(block - 1, 0)))) if np.isfinite(block).all() else np.inf
            delta = float(np.max(np.abs(block[fixed_j] - observed))) if fixed_j.any() else 0.0
            if bad_fixed:
                reason = "fixed_value_out_of_bounds"
            elif missing == 0 and abs(residual) > tol:
                reason = "all_fixed_nonclosure"
            elif residual < -tol:
                reason = "fixed_sum_above_total"
            elif residual > missing + tol:
                reason = "residual_exceeds_free_bounds"
            elif not np.isfinite(block).all():
                reason = "nonfinite_candidate"
            elif closure_error > tol or bound_error > tol or delta > tol:
                reason = "projection_or_export_failure"
            else:
                reason = ""
            rows.append({"row": i, "city_code": bundle.schema.city.iloc[i].get("city_code", i),
                         "group": group, "fixed_cells": int(fixed_j.sum()), "free_cells": missing,
                         "fixed_sum": float(observed.sum()), "residual_mass": residual,
                         "feasible": feasible, "status": "pass" if not reason else "review",
                         "reason": reason, "closure_error": closure_error,
                         "bound_error": bound_error, "max_fixed_change": delta})
    return pd.DataFrame(rows)


def fixed_projection(bundle: Bundle, raw_pred_norm: np.ndarray,
                     fixed_mask: np.ndarray | None = None,
                     tol: float = TOL) -> tuple[np.ndarray, pd.DataFrame]:
    """Joint bounded projection of free cells; observed values stay fixed.

    Infeasible groups retain fixed observations and unconstrained candidate free
    values (with individual percentage bounds); every such group is review.
    """
    fixed = bundle.fixed_mask if fixed_mask is None else np.asarray(fixed_mask, bool)
    if np.any(fixed & ~bundle.observed_mask):
        raise ValueError("cannot fix unobserved cells")
    z = to_physical(bundle, raw_pred_norm)
    # A constant normalised zero is the training median and is a truth-free
    # finite fallback for non-finite model outputs.
    fallback = to_physical(bundle, np.zeros_like(raw_pred_norm))
    z = np.where(np.isfinite(z), z, fallback)
    out = z.copy()
    out[fixed] = bundle.physical[fixed]
    pct = [j for j, f in enumerate(bundle.data.features) if f in bundle.data.percent_features]
    for j in pct:
        out[~fixed[:, j], j] = np.clip(out[~fixed[:, j], j], 0, 1)
    # A log transform is selected only when all permitted fitting values are
    # nonnegative. Preserve that physical lower bound for free predictions;
    # otherwise expm1(very negative latent) can round to -1, making the saved
    # source-unit output non-invertible under log1p on reread.
    for j in np.flatnonzero(bundle.transforms.log1p.to_numpy(bool)):
        out[~fixed[:, j], j] = np.maximum(out[~fixed[:, j], j], 0.0)
    for _, js in closure_groups(bundle.data.features).items():
        for i in range(out.shape[0]):
            fj = fixed[i, js]
            free_js = np.asarray(js)[~fj]
            fixed_values = bundle.physical[i, js][fj]
            residual = 1.0 - float(fixed_values.sum())
            if (np.any(fixed_values < -tol) or np.any(fixed_values > 1 + tol)
                    or not np.isfinite(fixed_values).all()
                    or residual < -tol or residual > len(free_js) + tol):
                continue
            if not len(free_js):
                continue
            out[i, free_js] = bounded_weighted_simplex(
                z[i, free_js], bundle.data.feature_scale[free_js],
                min(max(residual, 0.0), float(len(free_js))), tol=tol,
            )
    out[fixed] = bundle.physical[fixed]
    norm = to_normalized(bundle, out)
    # Avoid observed round-trip differences even before export.
    norm[fixed] = bundle.truth_norm[fixed]
    return norm, audit_physical(bundle, out, fixed, tol)


def export_frame(bundle: Bundle, pred_norm: np.ndarray,
                 fixed_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Source-unit completed table with exact original fixed values."""
    fixed = bundle.fixed_mask if fixed_mask is None else np.asarray(fixed_mask, bool)
    original = to_original_units(bundle, pred_norm, restore_fixed=False)
    original[fixed] = bundle.original_values[fixed]
    frame = pd.DataFrame(original, columns=bundle.data.features)
    for name in reversed([c for c in ["city_code", "city_name", "country_name"] if c in bundle.schema.city]):
        frame.insert(0, name, bundle.schema.city[name].to_numpy())
    return frame


def audit_export(bundle: Bundle, frame: pd.DataFrame | Path | str,
                 fixed_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Audit source-unit output; a path is always reread using round-trip floats."""
    if isinstance(frame, (str, Path)):
        frame = pd.read_csv(frame, float_precision="round_trip")
    physical = frame[bundle.data.features].to_numpy(float) / bundle.transforms.percent_divisor.to_numpy()[None, :]
    return audit_physical(bundle, physical, fixed_mask)


def cell_flags(bundle: Bundle, pred_norm: np.ndarray,
               fixed_mask: np.ndarray | None = None,
               diagnostics: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-cell origin, masking role and numerical-review flags for the export.

    Bounds are checked for *all* percentage/binary fields, including those
    outside closed groups. Infeasible original observations remain visible and
    are flagged for review; no observation is silently changed or removed.
    """
    fixed = bundle.fixed_mask if fixed_mask is None else np.asarray(fixed_mask, bool)
    values = to_physical(bundle, pred_norm)
    n, p = values.shape
    nonnegative_columns = bundle.transforms.log1p.to_numpy(bool)
    diag = audit_physical(bundle, values, fixed) if diagnostics is None else diagnostics
    group_by_column = {}
    for group, js in closure_groups(bundle.data.features).items():
        for j in js:
            group_by_column[j] = group
    group_review = {(int(r.row), r.group): r.reason for r in diag.itertuples()
                    if r.status == "review"}
    records = []
    for i in range(n):
        city_code = bundle.schema.city.iloc[i].get("city_code", i)
        for j, feature in enumerate(bundle.data.features):
            group = group_by_column.get(j, "")
            value = values[i, j]
            pct = feature in bundle.data.percent_features
            nonnegative = bool(nonnegative_columns[j])
            bound_review = bool((pct and (not np.isfinite(value) or value < -TOL or value > 1 + TOL))
                                or (nonnegative and (not np.isfinite(value) or value < -TOL)))
            closure_reason = group_review.get((i, group), "")
            reasons = []
            if not np.isfinite(value):
                reasons.append("nonfinite_candidate")
            if bound_review:
                reasons.append("fixed_value_out_of_bounds" if fixed[i, j] else "candidate_out_of_bounds")
            if closure_reason:
                reasons.append("group_" + closure_reason)
            was_observed = bool(bundle.observed_mask[i, j])
            role = "training_observed" if fixed[i, j] else ("heldout_observed" if was_observed else "original_missing")
            records.append({"row": i, "city_code": city_code,
                            "feature": feature, "original_field": feature.split("::", 1)[0],
                            "was_observed": was_observed, "fixed": bool(fixed[i, j]),
                            "imputed": not bool(fixed[i, j]), "split_role": role,
                            "group": group, "bound_review": bound_review,
                            "closure_review": bool(closure_reason),
                            "status": "review" if reasons else ("observed" if fixed[i, j] else "imputed"),
                            "reason": ";".join(reasons)})
    return pd.DataFrame(records)


def preprocessing_manifest(bundle: Bundle) -> dict:
    return {"columns": len(bundle.data.features), "rows": bundle.truth_norm.shape[0],
            "fit_cells": int(bundle.fixed_mask.sum()), "test_cells": int(bundle.test_mask.sum()),
            "truth_clipping": False, "model_unknown_values": "NaN",
            "evidence_reliability": "constant 0.55; target-trained calibration disabled",
            "schema": "legacy full-data feature/vocabulary schema frozen for mask continuity; not a new prospective schema fit",
            "transforms": "percent units, log choice, median and IQR/std fitted on fit_mask only",
            "bounds": "free percent/binary values [0,1]; free log1p-selected (training nonnegative) fields >=0 in source units; fixed observations never changed",
            "closure_semantics": "three source-code-configured groups, total one; numerical check does not establish domain validity",
            "tolerance": TOL,
            "groups": {g: [bundle.data.features[j] for j in js] for g, js in closure_groups(bundle.data.features).items()}}
