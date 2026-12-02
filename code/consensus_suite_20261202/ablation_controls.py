"""Process-local L2 component interventions for the fixed Consensus model.

No historical source or result is modified. This module does not inspect scores.
The no-SoftImpute intervention also removes the separate rank-30 blend.
"""
from __future__ import annotations

import ast
import inspect
from contextlib import contextmanager

import numpy as np
import models


VARIANT_DEFINITIONS = {
    "full": "Fixed project-then-average Consensus, weights 0.5/0.5 on continuous fields; encoded fields retain the L2 branch.",
    "without_mf": "Remove the MissForest branch and its uncertainty contribution; retain the complete L2 branch and final projection.",
    "without_l2": "Use the MissForest branch for continuous fields; retain the L2 encoded-field branch as required by the final Consensus encoded policy.",
    "mix_then_project": "Average raw continuous predictions with fixed 0.5/0.5 weights before the sole final projection; retain the L2 branch's internal calibration projection.",
    "no_softimpute": "Remove rank-20 SoftImpute from inner/outer L2 banks, refit their remaining weights, and completely omit the rank-30 blend with alpha fixed at one. Keep MissForest and 0.5/0.5 Consensus fusion.",
    "uniform_stack": "Use uniform simplex weights (0.25 each) in both L2 expert banks; keep original nested folds, rank-30 validation grid, MissForest and 0.5/0.5 fusion.",
    "no_crossfit": "Fit L2 internal candidates on their parent visible set, including internal validation cells; retain all outer-test exclusions and the original validation draws. Deliberate internal resubstitution.",
    "equal_scales": "Use equal feature scales in every projection, including L2 validation, individual branch projections and final Consensus projection.",
    "no_joint_projection": "Remove joint closure projection at every stage while preserving independent bounds, fixed observations and finite fallback.",
}


def _without_rank30_pccm():
    """Derive the original function with only its rank-30 branch omitted."""
    tree = ast.parse(inspect.getsource(models._pccm))
    fn = tree.body[0]
    matches = [node for node in fn.body if isinstance(node, ast.If)
               and isinstance(node.test, ast.Name) and node.test.id == "l2"]
    assert len(matches) == 1
    branch = matches[0]
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "softimpute" for n in ast.walk(branch))
    replacement = ast.parse("pred = stack\nunc = .52 * np.std(final, axis=0) + .30 * core_unc").body
    fn.body[fn.body.index(branch):fn.body.index(branch)+1] = replacement
    tree = ast.fix_missing_locations(tree)
    namespace = dict(models.__dict__)
    exec(compile(tree, "<Consensus no-SoftImpute derived L2 core>", "exec"), namespace)
    return namespace["_pccm"]


@contextmanager
def controls(variant, events=None):
    """Apply one L2 factor; caller applies projection interventions separately.

    Each validation event records the actual train mask. The outer test cells are
    excluded even for the deliberately resubstituted internal-fit intervention.
    """
    if variant not in VARIANT_DEFINITIONS:
        raise ValueError(variant)
    events = [] if events is None else events
    originals = []

    def replace(obj, name, value):
        originals.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    original_validation = models.validation_mask
    original_fold = models.fold_bundle
    legacy = models.legacy

    def validation(bundle, seed, offset, rate, minimum, fallback_rate=None):
        val = original_validation(bundle, seed, offset, rate, minimum, fallback_rate)
        actual_fit = bundle.fixed_mask if variant == "no_crossfit" else bundle.fixed_mask & ~val
        assert not np.any(val & bundle.test_mask)
        assert not np.any(actual_fit & bundle.test_mask)
        events.append({"seed": int(seed), "offset": int(offset),
                       "validation": val.copy(), "fit": actual_fit.copy(),
                       "heldout_test": bundle.test_mask.copy(),
                       "resubstitution": variant == "no_crossfit"})
        return val

    replace(models, "validation_mask", validation)
    if variant == "no_crossfit":
        replace(models, "fold_bundle", lambda bundle, mask: bundle)
    if variant == "uniform_stack":
        def uniform(A, y, prior=None, ridge=.08, **kwargs):
            return np.full(A.shape[1], 1. / A.shape[1])
        replace(legacy, "convex_weights", uniform)

    if variant == "no_softimpute":
        original_convex = legacy.convex_weights

        def remove_weight(A, y, prior=None, ridge=.08, **kwargs):
            # These are the exact original squared-gate ridge parameters.
            assert any(np.isclose(ridge, r) for r in [.10, .16, .07, .11]), ridge
            removed = 3 if np.isclose(ridge, .10) or np.isclose(ridge, .16) else 1
            keep = np.arange(A.shape[1]) != removed
            p = np.full(A.shape[1], 1/A.shape[1]) if prior is None else np.asarray(prior, float)
            p = p[keep]
            p = p/p.sum() if p.sum() > 0 else np.full(keep.sum(), 1/keep.sum())
            assert np.all(A[:, removed] == 0)
            w = np.zeros(A.shape[1])
            w[keep] = original_convex(A[:, keep], y, prior=p, ridge=ridge, **kwargs)
            return w

        def experts(bundle, seed):
            d, m = bundle.data, bundle.fixed_mask
            return np.stack([models.fast_group_median(d, m),
                             models.base.weighted_city_knn(d, m, k=14),
                             models.base.matrix_factorization(d, m, rank=14, epochs=34,
                                                              seed=seed, use_evidence=False),
                             np.zeros_like(bundle.truth_norm)])

        def candidates(bundle, seed, logs):
            d, m = bundle.data, bundle.fixed_mask
            core, unc = models._group_stack(bundle, seed+13, logs)
            return np.stack([legacy.stat_imputer(d, m, "median"),
                             np.zeros_like(bundle.truth_norm),
                             models.base.matrix_factorization(d, m, rank=14, epochs=36,
                                                              seed=seed, use_evidence=False), core]), unc

        def forbidden(*args, **kwargs):
            raise AssertionError("SoftImpute must never execute in the no-SoftImpute intervention")

        replace(legacy, "convex_weights", remove_weight)
        replace(models, "_experts", experts)
        replace(models, "_candidates", candidates)
        replace(legacy, "softimpute", forbidden)
        replace(models, "_pccm", _without_rank30_pccm())

    try:
        yield events
    finally:
        for obj, name, previous in reversed(originals):
            setattr(obj, name, previous)


def assert_log_intervention(variant, logs):
    if variant == "no_softimpute":
        for row in logs:
            if row.get("stage") == "inner_group_gate":
                assert row["weights"][3] == 0
            if row.get("stage") == "outer_stack":
                assert row["weights"][1] == 0
        assert next(x for x in logs if x.get("stage") == "selection_summary")["selected_alpha"] == 1
        assert not any(x.get("stage") == "l2_alpha_selection" for x in logs)
    if variant == "uniform_stack":
        for row in logs:
            if row.get("stage") in ("inner_group_gate", "outer_stack"):
                assert np.array_equal(np.asarray(row["weights"]), np.full(4, .25))
