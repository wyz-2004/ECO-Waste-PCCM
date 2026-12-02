"""Meaningful correctness checks for the revised experimental contract."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import common


def synthetic_schema(values, features=None, percent=True):
    values = np.asarray(values, float)
    n, p = values.shape
    features = features or [f"composition_msw_part{k}_percent" for k in range(p)]
    city = pd.DataFrame({"city_code": [f"c{k}" for k in range(n)],
                         "city_name": [f"City {k}" for k in range(n)],
                         "region_id": ["r"] * n})
    return common.base.PreparedData(city=city, codebook=pd.DataFrame(), features=features,
        percent_features=set(features) if percent else set(), binary_features=set(),
        raw_values=pd.DataFrame(values, columns=features), model_values=values.copy(),
        observed_mask=np.isfinite(values), feature_mean=np.zeros(p), feature_scale=np.ones(p),
        static_reliability=np.full_like(values, .55), reliability=np.full_like(values, .55),
        evidence_features=np.zeros((n, p, 1)), evidence_feature_names=["intercept"],
        evidence_calibration_weights=pd.DataFrame(), evidence_calibration_diagnostics=pd.DataFrame(),
        context=city[["region_id"]])


class RevisedContractTests(unittest.TestCase):
    def test_fixed_counterexample(self):
        schema = synthetic_schema([[.2, np.nan, np.nan], [.3, .2, .5], [.4, .4, .2]])
        b = common.split_data(schema, np.zeros((3, 3), bool))
        # Use equal projection scales to match the explicit counterexample.
        b.data.feature_scale = np.ones(3)
        b.data.feature_mean = np.zeros(3)
        b.truth_norm = b.physical.copy()
        pred = np.tile([.2, .6, .6], (3, 1))
        out, diag = common.fixed_projection(b, pred)
        np.testing.assert_allclose(out[0], [.2, .4, .4], atol=1e-12)
        self.assertTrue(diag.iloc[0].feasible)
        self.assertEqual(diag.iloc[0].status, "pass")
        self.assertEqual(out[0, 0], .2)

    def test_weighted_optimum_and_no_preclip(self):
        z = np.array([-.6, 1.6, .4])
        scales = np.array([.5, 2., 1.])
        x = common.bounded_weighted_simplex(z, scales, .82)
        self.assertAlmostEqual(x.sum(), .82, places=12)
        self.assertTrue(np.all((x >= 0) & (x <= 1)))
        # Compare against a dense feasible grid independently of solver algebra.
        grid = np.arange(0, .82001, .002)
        a, b = np.meshgrid(grid, grid)
        c = .82 - a - b
        valid = c >= 0
        loss = ((a-z[0])/scales[0])**2 + ((b-z[1])/scales[1])**2 + ((c-z[2])/scales[2])**2
        self.assertLessEqual(float(np.sum(((x-z)/scales)**2)), float(loss[valid].min()) + 1e-8)
        ordinary = common.bounded_weighted_simplex(np.array([.53, .24, .13]), np.ones(3), .82)
        np.testing.assert_allclose(ordinary, [.5033333333333, .2133333333333, .1033333333333], atol=1e-12)

    def test_infeasible_fixed_and_all_fixed(self):
        schema = synthetic_schema([[.8, .4, np.nan], [.2, .2, .2], [0., 0., 1.]])
        b = common.split_data(schema, np.zeros((3, 3), bool))
        out, diag = common.fixed_projection(b, np.zeros((3, 3)))
        phys = common.to_physical(b, out)
        np.testing.assert_array_equal(phys[b.fixed_mask], b.physical[b.fixed_mask])
        self.assertEqual(diag.iloc[0].status, "review")
        self.assertFalse(diag.iloc[0].feasible)
        self.assertEqual(diag.iloc[1].status, "review")
        self.assertFalse(diag.iloc[1].feasible)
        self.assertEqual(diag.iloc[2].status, "pass")

    def test_zero_and_full_residual(self):
        for total, expected in [(0., np.zeros(3)), (3., np.ones(3))]:
            np.testing.assert_array_equal(common.bounded_weighted_simplex(np.array([9., -3., 2.]), np.array([1., 2., 3.]), total), expected)
        with self.assertRaises(ValueError):
            common.bounded_weighted_simplex(np.ones(2), np.ones(2), 2.1)

    def test_test_perturbation_cannot_change_fits(self):
        schema = synthetic_schema([[1, 10, 10000], [2, 20, 20000], [3, 30, 30000], [4, 40, 40000]],
                                  features=["quantity_a", "quantity_b", "quantity_c"], percent=False)
        test = np.zeros((4, 3), bool)
        test[3] = True
        b = common.split_data(schema, test)
        other = copy.copy(schema)
        other.raw_values = schema.raw_values.copy()
        other.raw_values.iloc[3] = [1e12, -1e12, 1e200]
        c = common.split_data(other, test)
        pd.testing.assert_frame_equal(b.transforms, c.transforms)
        np.testing.assert_allclose(b.data.model_values, c.data.model_values, equal_nan=True)
        np.testing.assert_array_equal(b.data.observed_mask, c.data.observed_mask)
        self.assertTrue(np.isnan(b.data.model_values[test]).all())
        # Truth remains untruncated even when beyond the fitting range.
        self.assertGreater(c.truth_norm[3, 0], 8)
        known = b.fixed_mask.copy()
        known[3, 0] = True
        revealed = common.update_known(b, known)
        pd.testing.assert_frame_equal(b.transforms, revealed.transforms)
        self.assertEqual(revealed.data.model_values[3, 0], b.truth_norm[3, 0])
        self.assertTrue(np.isnan(revealed.data.model_values[3, 1:]).all())
        self.assertFalse(np.any(revealed.fixed_mask & revealed.test_mask))
        # The next model fold can reconstruct a bundle after revealing cells;
        # its held-out mask must no longer contain newly known audit cells.
        inner = common.split_data(schema, revealed.test_mask, revealed.fixed_mask)
        self.assertTrue(np.isfinite(inner.data.model_values[3, 0]))
        self.assertAlmostEqual(common.to_physical(inner, inner.data.model_values)[3, 0], schema.raw_values.iloc[3, 0])

    def test_serialized_export_is_audited_and_keeps_fixed(self):
        schema = synthetic_schema([[20., np.nan, np.nan], [30., 20., 50.], [40., 40., 20.]])
        b = common.split_data(schema, np.zeros((3, 3), bool))
        out, diag = common.fixed_projection(b, np.zeros((3, 3)))
        frame = common.export_frame(b, out)
        temp_root = common.ROOT / "tmp" / "supplemental_20261030_tests"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            path = Path(tmp) / "completed.csv"
            frame.to_csv(path, index=False, float_format="%.17g")
            reread = pd.read_csv(path, float_precision="round_trip")
            actual = common.audit_export(b, path)
        self.assertTrue((actual.loc[actual.feasible, "status"] == "pass").all())
        self.assertLessEqual(actual.loc[actual.feasible, "closure_error"].max(), 1e-10)
        np.testing.assert_array_equal(reread[b.data.features].to_numpy()[b.fixed_mask], b.original_values[b.fixed_mask])

    def test_bound_review_outside_closure_groups(self):
        schema = synthetic_schema([[1.2, .2, .8], [.4, .3, .3]],
                                  features=["coverage_percent", "a_percent", "b_percent"])
        b = common.split_data(schema, np.zeros((2, 3), bool))
        out, _ = common.fixed_projection(b, np.zeros((2, 3)))
        flags = common.cell_flags(b, out)
        self.assertTrue(bool(flags.iloc[0].bound_review))
        self.assertEqual(flags.iloc[0].status, "review")
        self.assertEqual(flags.iloc[0].reason, "fixed_value_out_of_bounds")

    def test_log_free_nonnegative_bound_survives_serialization(self):
        schema = synthetic_schema([[10000.], [np.nan], [20000.]],
                                  features=["commercialfees_amount"], percent=False)
        b = common.split_data(schema, np.zeros((3, 1), bool))
        self.assertTrue(bool(b.transforms.log1p.iloc[0]))
        # expm1(-1000) is exactly -1 in floating point, so a raw export would
        # yield log1p(-1)=-inf. The free physical lower bound is zero.
        raw = np.full((3, 1), (-1000 - b.data.feature_mean[0]) / b.data.feature_scale[0])
        before = common.cell_flags(b, raw)
        self.assertTrue(bool(before.iloc[1].bound_review))
        out, _ = common.fixed_projection(b, raw)
        physical = common.to_physical(b, out)
        self.assertEqual(physical[1, 0], 0)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(float(common.to_original_units(b, out)[0, 0]), 10000.)
        flags = common.cell_flags(b, out)
        self.assertFalse(flags.bound_review.any())
        temp_root = common.ROOT / "tmp" / "supplemental_20261030_tests"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            path = Path(tmp) / "log_completed.csv"
            common.export_frame(b, out).to_csv(path, index=False, float_format="%.17g")
            saved = pd.read_csv(path, float_precision="round_trip")[b.data.features].to_numpy(float)
            reconstructed = common.to_normalized(b, saved)
        self.assertTrue(np.isfinite(reconstructed).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
