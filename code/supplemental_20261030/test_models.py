"""Low-cost model correctness checks; no full benchmark is launched."""
from __future__ import annotations

import copy
import unittest
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

import common
import models


def synthetic_schema(seed=74, n=80):
    rng = np.random.default_rng(seed)
    shares = rng.dirichlet([2, 3, 4], n) * 100
    x = np.column_stack([
        shares, rng.lognormal(13.0, .7, n), rng.lognormal(8, .3, n),
        rng.uniform(20, 100, n), rng.normal(12, 2, n), rng.normal(3, 1, n),
        rng.integers(0, 2, n), rng.integers(0, 2, n),
    ])
    features = [
        "composition_msw_food_percent", "composition_msw_paper_percent",
        "composition_msw_other_percent", "population_population_number_of_people",
        "solid_waste_budget_cost", "waste_collection_coverage_percent",
        "other_numeric_a", "other_numeric_b", "policy::yes", "binary_flag",
    ]
    x[rng.random(x.shape) < .10] = np.nan
    context = pd.DataFrame({
        "region_id": np.arange(n) % 3,
        "income_id_2022": (np.arange(n) // 3) % 2,
    })
    city = context.copy()
    city["city_code"] = [f"city_{i}" for i in range(n)]
    percent = set(features[:3] + [features[5], features[8], features[9]])
    return SimpleNamespace(
        features=features, raw_values=pd.DataFrame(x, columns=features),
        observed_mask=np.isfinite(x), percent_features=percent,
        binary_features={features[8], features[9]}, city=city, context=context,
        static_reliability=np.full(x.shape, .55), reliability=np.full(x.shape, .55),
        model_values=x.copy(), codebook=pd.DataFrame(),
    )


def reference_group_median(data, mask):
    """Independent scalar reference matching the existing source implementation."""
    x = data.model_values
    context = data.context.astype(str).fillna("")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        global_median = np.nanmedian(np.where(mask, x, np.nan), axis=0)
        global_median = np.where(np.isfinite(global_median), global_median, 0)
        out = np.zeros_like(x)
        for row in range(x.shape[0]):
            joint = np.ones(x.shape[0], bool)
            for column in context:
                joint &= context[column].to_numpy() == context.iloc[row][column]
            region = np.ones(x.shape[0], bool)
            if "region_id" in context:
                region = context.region_id.to_numpy() == context.iloc[row].region_id
            for j in range(x.shape[1]):
                out[row, j] = global_median[j]
                for group in (joint, region, np.ones(x.shape[0], bool)):
                    eligible = group & mask[:, j]
                    if eligible.sum() >= 3:
                        value = np.nanmedian(x[eligible, j])
                        out[row, j] = value if np.isfinite(value) else global_median[j]
                        break
    return out


class ModelCorrectnessTests(unittest.TestCase):
    def test_fast_medians_match_scalar_reference(self):
        schema = synthetic_schema()
        test = common.base.make_random_mask(schema, .20, 11)
        bundle = common.split_data(schema, test)
        for columns in (list(schema.context.columns), ["region_id"], ["income_id_2022"], []):
            data = copy.copy(bundle.data)
            data.context = schema.context[columns]
            expected = reference_group_median(data, bundle.fixed_mask)
            actual = models.fast_group_median(data, bundle.fixed_mask)
            np.testing.assert_allclose(actual, expected, atol=0, rtol=0)
            # The public function must not leak a mutable view of its cache.
            actual[:] = 9e9
            np.testing.assert_allclose(models.fast_group_median(data, bundle.fixed_mask), expected, atol=0, rtol=0)

    def test_style_targets_exist_after_visibility_isolation(self):
        schema = synthetic_schema()
        bundle = common.split_data(schema, common.base.make_random_mask(schema, .2, 11))
        self.assertTrue(np.array_equal(bundle.data.observed_mask, bundle.fixed_mask))
        targets = models._style_targets(bundle.data, bundle.fixed_mask)
        self.assertGreater(targets.size, 0)
        self.assertTrue(np.all(bundle.fixed_mask[:, targets].sum(axis=0) >= 18))

    def test_final_test_labels_do_not_change_predictions_or_selection(self):
        schema = synthetic_schema()
        test = common.base.make_random_mask(schema, .20, 11)
        original = common.split_data(schema, test)
        altered_schema = copy.deepcopy(schema)
        altered = altered_schema.raw_values.to_numpy(copy=True)
        altered[test] = altered[test] * 11.0 + 500.0
        altered_schema.raw_values = pd.DataFrame(altered, columns=schema.features)
        changed = common.split_data(altered_schema, test)
        pd.testing.assert_frame_equal(original.transforms, changed.transforms)
        np.testing.assert_allclose(original.data.model_values, changed.data.model_values, equal_nan=True)
        for method in ("Median", "SoftImpute", "Ours-L1", "Ours-L2"):
            with self.subTest(method=method):
                first, unc_a, log_a = models.predict(original, method, 28)
                second, unc_b, log_b = models.predict(changed, method, 28)
                self.assertTrue(np.isfinite(first).all(), f"nonfinite output in {method}")
                np.testing.assert_allclose(first, second, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(unc_a, unc_b, atol=1e-12, rtol=1e-12)
                self.assertEqual(log_a, log_b)

    def test_internal_holdout_labels_change_objective_but_not_fold_fit(self):
        schema = synthetic_schema()
        original = common.split_data(schema, common.base.make_random_mask(schema, .20, 11))
        val = models.validation_mask(original, 28, 4401, .16, 24, .22)
        self.assertGreater(int(val.sum()), 0)
        fit_mask = original.fixed_mask & ~val
        fold_a = models.fold_bundle(original, fit_mask)
        altered_schema = copy.deepcopy(schema)
        raw = altered_schema.raw_values.to_numpy(copy=True)
        raw[val] = raw[val] * 2 + 3
        altered_schema.raw_values = pd.DataFrame(raw, columns=schema.features)
        changed = common.split_data(altered_schema, original.test_mask)
        fold_b = models.fold_bundle(changed, fit_mask)
        pd.testing.assert_frame_equal(fold_a.transforms, fold_b.transforms)
        np.testing.assert_allclose(fold_a.data.model_values, fold_b.data.model_values, equal_nan=True)
        experts_a = models._experts(fold_a, 57)
        experts_b = models._experts(fold_b, 57)
        np.testing.assert_allclose(experts_a, experts_b, atol=1e-12, rtol=1e-12)
        loss_a = np.mean((experts_a[0, val] - fold_a.truth_norm[val]) ** 2)
        loss_b = np.mean((experts_b[0, val] - fold_b.truth_norm[val]) ** 2)
        self.assertNotEqual(float(loss_a), float(loss_b))

    def test_coordinate_conversion_preserves_original_units(self):
        schema = synthetic_schema()
        outer = common.split_data(schema, common.base.make_random_mask(schema, .2, 11))
        val = models.validation_mask(outer, 28, 4401, .16, 24)
        inner = models.fold_bundle(outer, outer.fixed_mask & ~val)
        candidate = np.zeros_like(outer.truth_norm)
        converted = models._convert(outer, inner, candidate)
        expected = common.to_original_units(outer, candidate, restore_fixed=False)
        actual = common.to_original_units(inner, converted, restore_fixed=False)
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
