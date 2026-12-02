from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from fields import evaluate_category_groups, evaluate_strata, grouped_mask, semantic_class


class FieldEvaluationTests(unittest.TestCase):
    def test_grouped_mask_hides_every_sibling(self):
        schema = SimpleNamespace(
            features=["composition_msw_food_percent", "policy::yes", "policy::no", "population"],
            observed_mask=np.ones((200, 4), dtype=bool),
        )
        schema.observed_mask[:7, 1:3] = False
        mask = grouped_mask(schema, 0.2, 11)
        np.testing.assert_array_equal(mask[:, 1], mask[:, 2])
        self.assertFalse(mask[:7, 1:3].any())
        self.assertFalse((mask & ~schema.observed_mask).any())
        np.testing.assert_array_equal(mask, grouped_mask(schema, 0.2, 11))

    def test_micro_and_macro_use_distinct_denominators(self):
        truth = np.array([[0.0, 0.0], [0.0, np.nan], [0.0, np.nan]])
        pred = np.array([[1.0, 3.0], [1.0, 0.0], [1.0, 0.0]])
        mask = np.isfinite(truth)
        rows = evaluate_strata(truth, pred, mask, ["x", "y"], set())
        all_row = next(row for row in rows if row["stratum"] == "all")
        self.assertEqual(all_row["n_cells"], 4)
        self.assertAlmostEqual(all_row["mae_norm"], 1.5)
        self.assertAlmostEqual(all_row["macro_mae_norm"], 2.0)
        self.assertAlmostEqual(all_row["rmse_norm"], np.sqrt(3.0))

    def test_binary_scores_use_physical_probabilities(self):
        truth = np.array([[1.0], [0.0]])
        pred = np.array([[0.8], [0.25]])
        rows = evaluate_strata(
            truth * 2 - 1, pred * 2 - 1, np.ones_like(truth, dtype=bool),
            ["policy::yes"], {"policy::yes"}, truth_physical=truth, pred_physical=pred,
        )
        binary = next(row for row in rows if row["stratum"] == "binary")
        self.assertAlmostEqual(binary["brier"], (0.04 + 0.0625) / 2)
        self.assertEqual(binary["accuracy"], 1.0)
        self.assertEqual(binary["f1"], 1.0)

    def test_nonfinite_prediction_does_not_disappear(self):
        with self.assertRaises(ValueError):
            evaluate_strata(np.zeros((1, 1)), np.full((1, 1), np.nan), np.ones((1, 1), dtype=bool), ["x"], set())

    def test_category_vectors_retain_unrepresented_label(self):
        actual = np.array([[1.0, 0.0], [0.0, 0.0]])
        pred = np.array([[0.8, 0.2], [0.1, 0.3]])
        rows = evaluate_category_groups(actual, pred, np.ones_like(actual, dtype=bool), ["field::a", "field::b"])
        self.assertEqual(rows[0]["n_unrepresented_category_rows"], 1)
        self.assertEqual(rows[0]["exact_vector_accuracy"], 1.0)
        self.assertAlmostEqual(rows[0]["indicator_brier_sum"], (0.08 + 0.1) / 2)

    def test_semantics_are_exclusive(self):
        self.assertEqual(semantic_class("composition_msw_food_percent"), "composition")
        self.assertEqual(semantic_class("waste_collection_coverage_total_percent"), "coverage")
        self.assertEqual(semantic_class("solid_waste_budget_total_cost"), "cost")
        self.assertEqual(semantic_class("policy::yes"), "binary")


if __name__ == "__main__":
    unittest.main()
