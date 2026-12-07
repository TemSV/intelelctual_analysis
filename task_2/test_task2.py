import unittest

import numpy as np
import pandas as pd

from task_2 import metrics
from task_2.loader import Filters, prepare, select
from task_2.views import compute


def fixture():
    score = [0.9, 0.18, 0.1, 0.001, 0.7, 0.01, 0.8, 0.2]
    return pd.DataFrame(
        {
            "incident_id": range(8),
            "timestamp": ["2025-09-30T20:59:59Z", "2025-09-30T21:00:00Z"]
            + ["2025-10-10T12:00:00Z"] * 6,
            "y": [1, 1, 1, 0, 0, 0, np.nan, -1],
            "y_pred": (np.array(score) >= 0.18).astype(int),
            "y_pred_proba": score,
            "Критичность": [
                "Средняя",
                "Высокая",
                "Высокая",
                "Средняя",
                "Высокая",
                "Средняя",
                "Критическая",
                "Критическая",
            ],
            "Пиктограмма IRP": ["Сетевая безопасность"] * 8,
            "version": ["test-v1"] * 8,
        }
    )


class Task2Tests(unittest.TestCase):
    def setUp(self):
        self.raw = fixture()
        self.d = prepare(self.raw)

    def test_unknown_and_excluded_never_become_negative_labels(self):
        c = metrics.counts(self.d)
        self.assertEqual(
            (c["total"], c["n"], c["unknown"], c["excluded"]), (8, 6, 1, 1)
        )
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (2, 1, 1, 2))
        self.assertAlmostEqual(c["miss"], 1 / 3)
        self.assertAlmostEqual(c["selected_all_share"], 5 / 8)

    def test_inclusive_threshold_and_extreme_scenarios(self):
        self.assertEqual(metrics.counts(self.d, 0.18)["fn"], 1)
        self.assertEqual(metrics.counts(self.d, 0.185)["fn"], 2)
        self.assertEqual(metrics.counts(self.d, 0)["fn"], 0)
        self.assertEqual(metrics.counts(self.d, 1)["fn"], 3)

    def test_moscow_midnight_and_combined_filters(self):
        self.assertEqual(self.d.month.tolist()[:2], ["2025-09", "2025-10"])
        picked = select(self.d, Filters("2025-10", ("Высокая",), 0.18))
        self.assertEqual(picked.id.tolist(), [1, 2, 4])
        self.assertEqual(len(select(self.d, Filters(severities=()))), 8)

    def test_tied_scores_are_admitted_together(self):
        raw = self.raw.iloc[:2].copy()
        raw["y_pred_proba"] = 0.18
        raw["y_pred"] = 1
        curve = metrics.gains(prepare(raw), 0.18)
        self.assertEqual(curve["x"].tolist(), [0, 1])
        self.assertEqual(curve["y"].tolist(), [0, 1])

    def test_no_positive_examples_are_not_zero_misses(self):
        d = self.d.loc[self.d.label.eq(0)]
        self.assertIsNone(metrics.counts(d)["miss"])
        self.assertIsNone(metrics.gains(d, 0.18))
        self.assertEqual(compute(d)["miss_value"], "—")

    def test_empty_filters_and_all_excluded_render_without_invented_rates(self):
        for d in [self.d.iloc[:0], self.d.loc[~self.d.valid]]:
            v = compute(d)
            self.assertEqual(v["miss_value"], "—")
            self.assertEqual(v["agreement_value"], "—")
            self.assertEqual(sum(k.endswith("_fig") for k in v), 7)
            for name in [
                "weekly_fig",
                "gains_fig",
                "categories_fig",
                "confusion_fig",
                "pr_fig",
                "roc_fig",
                "severity_fig",
            ]:
                self.assertTrue(v[name].layout.annotations)

    def test_weekly_totals_and_category_minimum(self):
        table = metrics.weekly(self.d, 0.18)
        self.assertEqual(int(table.fn.sum()), 1)
        self.assertEqual(int(table.incidents.sum()), 3)
        self.assertTrue(metrics.categories(self.d, 0.18).empty)
        self.assertEqual(metrics.categories(self.d, 0.18, minimum=1).iloc[0]["fn"], 1)

    def test_sweep_keeps_score_zero_and_one_and_inclusive_boundary(self):
        raw = self.raw.iloc[:2].copy()
        raw["y_pred_proba"] = [0, 1]
        raw["y_pred"] = [0, 1]
        rows = metrics.threshold_sweep(prepare(raw), 0.5)
        self.assertEqual(rows.threshold.tolist(), [0, 0.5, 1])
        self.assertEqual(rows.selected.tolist(), [2, 1, 1])
        self.assertEqual(rows.fn.tolist(), [0, 1, 1])

    def test_sweep_agrees_with_direct_counting_at_every_boundary(self):
        table = metrics.threshold_sweep(self.d, 0.185)
        for row in table.to_dict("records"):
            direct = metrics.counts(self.d, row["threshold"])
            self.assertEqual(row["selected"], direct["tp"] + direct["fp"])
            self.assertEqual(row["fn"], direct["fn"])
            self.assertAlmostEqual(row["queue"], direct["queue"])
            self.assertAlmostEqual(row["miss"], direct["miss"])
        self.assertTrue(table["selected"].diff().dropna().le(0).all())
        self.assertTrue(table["fn"].diff().dropna().ge(0).all())

    def test_sweep_ties_and_no_positives(self):
        raw = self.raw.iloc[:2].copy()
        raw["y_pred_proba"] = 0.18
        raw["y_pred"] = 1
        table = metrics.threshold_sweep(prepare(raw), 0.185)
        self.assertEqual(table.selected.tolist(), [2, 2, 0, 0])
        self.assertEqual(table.fn.tolist(), [0, 0, 2, 2])
        negative = self.d.loc[self.d.label.eq(0)]
        self.assertTrue(metrics.threshold_sweep(negative)["miss"].isna().all())
        self.assertIsNone(metrics.counts(negative)["miss"])

    def test_roc_and_pr_against_hand_ranked_examples(self):
        curves = metrics.ranking_curves(self.d)
        self.assertAlmostEqual(curves["auc"], 7 / 9)
        self.assertAlmostEqual(curves["ap"], (1 + 2 / 3 + 3 / 4) / 3)
        self.assertEqual(curves["recall"][0], 0)
        self.assertEqual(curves["recall"][-1], 1)
        self.assertIsNone(metrics.ranking_curves(self.d.loc[self.d.label.eq(0)]))

    def test_severity_outcomes_preserve_counts_and_missing_positive_class(self):
        rows = metrics.severity_outcomes(self.d)
        c = metrics.counts(self.d)
        self.assertEqual(int(rows.fn.sum()), c["fn"])
        self.assertEqual(int(rows.tp.sum()), c["tp"])
        self.assertEqual(int(rows.incidents.sum()), c["incidents"])
        high = rows.loc[rows.severity.eq("Высокая")].iloc[0]
        self.assertEqual((high["incidents"], high["tp"], high["fn"]), (2, 1, 1))
        critical = rows.loc[rows.severity.eq("Критическая")].iloc[0]
        self.assertTrue(pd.isna(critical["miss"]))

    def test_roc_and_pr_ties_do_not_invent_ranking_order(self):
        raw = self.raw.iloc[:2].copy()
        raw["y_pred_proba"] = 0.18
        raw["y_pred"] = 1
        raw["y"] = [1, 0]
        curves = metrics.ranking_curves(prepare(raw))
        self.assertAlmostEqual(curves["auc"], 0.5)
        self.assertAlmostEqual(curves["ap"], 0.5)
        positive = metrics.ranking_curves(self.d.loc[self.d.label.eq(1)])
        self.assertIsNone(positive["auc"])
        self.assertAlmostEqual(positive["ap"], 1)

    def test_rejects_bad_keys_scores_and_inconsistent_prediction(self):
        for col, value in [
            ("incident_id", None),
            ("y_pred_proba", 1.1),
            ("y_pred_proba", np.nan),
            ("y_pred", 0),
        ]:
            raw = self.raw.copy()
            raw.loc[0, col] = value
            with self.assertRaises(ValueError):
                prepare(raw)
        with self.assertRaises(ValueError):
            prepare(pd.concat([self.raw, self.raw]))
        with self.assertRaises(ValueError):
            select(self.d, Filters(threshold=-0.1))


if __name__ == "__main__":
    unittest.main()
