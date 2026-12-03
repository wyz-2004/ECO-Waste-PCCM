"""Fixed project-then-average control; no fitting or validation selection."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/supplemental_20261030"))
import common

VERSION = "Ours-L2-Consensus"
CONFIG = {
    "version": VERSION,
    "weights": [.5, .5],
    "fitted_or_tuned_weights": False,
    "new_expert_training": False,
    "operator_order": "individual common.fixed_projection; normalized continuous mean; final common projection in runner",
    "encoded_policy": "original L2 raw prediction and uncertainty",
    "uncertainty": "0.5*old_unc+0.5*mf_unc+0.5*abs(projected old-projected mf); heuristic only",
    "development_status": "fixed before inspecting new-mask/v5 scores; some input banks already existed",
}


def array_sha(values):
    a = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode())
    digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


def predict(bundle, raw_oldl2, raw_mf, unc_oldl2, unc_mf):
    shape = bundle.fixed_mask.shape
    arrays = [np.asarray(a, dtype=float) for a in [raw_oldl2, raw_mf, unc_oldl2, unc_mf]]
    if any(a.shape != shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Finite, same-shape raw predictions and uncertainties required")
    old, mf, old_unc, mf_unc = arrays
    if np.any(old_unc < 0) or np.any(mf_unc < 0):
        raise ValueError("Uncertainty must be nonnegative")
    continuous = np.array(["::" not in f and f not in bundle.data.binary_features
                           for f in bundle.data.features], dtype=bool)
    projected_old, diagnostics_old = common.fixed_projection(bundle, old)
    projected_mf, diagnostics_mf = common.fixed_projection(bundle, mf)
    raw = old.copy()
    raw[:, continuous] = .5 * projected_old[:, continuous] + .5 * projected_mf[:, continuous]
    unc = old_unc.copy()
    unc[:, continuous] = (.5 * old_unc[:, continuous] + .5 * mf_unc[:, continuous]
                          + .5 * np.abs(projected_old[:, continuous] - projected_mf[:, continuous]))
    unc = np.maximum(unc, 1e-4)
    if not np.isfinite(raw).all() or not np.isfinite(unc).all():
        raise AssertionError("Nonfinite consensus result")
    trace = {"version": VERSION, "config": CONFIG,
             "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "fitting_or_selection_performed": False,
             "outer_test_mask_sha256": array_sha(bundle.test_mask),
             "fixed_mask_sha256": array_sha(bundle.fixed_mask),
             "continuous_columns": continuous.tolist(),
             "input_sha256": {name: array_sha(a) for name, a in zip(
                 ["raw_original_l2", "raw_original_missforest", "unc_original_l2", "unc_original_missforest"], arrays)},
             "individually_projected_sha256": {"Ours-L2": array_sha(projected_old), "MissForest": array_sha(projected_mf)},
             "output_raw_sha256": array_sha(raw), "output_uncertainty_sha256": array_sha(unc),
             "final_projection_required": True,
             "individual_projection": {
                 "Ours-L2_feasible_failures": int(((diagnostics_old.status != "pass") & diagnostics_old.feasible).sum()),
                 "MissForest_feasible_failures": int(((diagnostics_mf.status != "pass") & diagnostics_mf.feasible).sum())},
             "inference_limit": "fixed ensemble control; no claim of newly learned model architecture"}
    return raw, unc, trace
