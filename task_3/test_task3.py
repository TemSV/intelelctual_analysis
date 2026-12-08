"""Meaningful accounting and source checks, with optional supplied-data audit."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from task_3.loader import ASSIGNED_TEAM, DEFAULT_DATA, load, select, sigmoid
from task_3.metrics import contributions, readable, source
from task_3.views import (
    CONFIRMED,
    DOUBTFUL,
    FALSE_ALARM,
    FIRST_CARD,
    cases,
    comparison,
    filtered_cards,
    overview,
    selected_card,
    signed_view,
)


class AccountingTests(unittest.TestCase):
    def test_hidden_contributions_are_preserved(self):
        # A large number of individually small terms can outweigh the visible ones.
        fields = [f"f{i}" for i in range(73)]
        values = [1.0, -0.8] + [0.05] * 71
        data = SimpleNamespace(
            features=fields, shap=pd.DataFrame([values], index=[7], columns=fields)
        )
        result = contributions(data, 7, top=8)
        self.assertAlmostEqual(result.value.sum(), sum(values), places=12)
        self.assertEqual(len(result), 9)
        self.assertEqual(result.iloc[-1].field, "Остальные 65 полей")
        self.assertAlmostEqual(result.iloc[-1].value, 3.25)

    def test_probability_uses_log_odds(self):
        self.assertAlmostEqual(float(sigmoid(-2 + 1)), 0.26894142137)
        self.assertAlmostEqual(float(sigmoid(0)), 0.5)

    def test_missing_is_explicit(self):
        for value in [None, float("nan"), "", "[]"]:
            self.assertEqual(readable(value), "Не указано")
        self.assertEqual(readable(0), "0")

    def test_source_has_missing_value_not_fake_text(self):
        data = SimpleNamespace(
            raw=pd.DataFrame({"Алерт": [None]}, index=[1]),
            prepared=pd.DataFrame({"Алерт": [None]}, index=[1]),
        )
        info = source(data, 1, "Алерт")
        self.assertEqual(info["kind"], "Исходное поле")
        self.assertEqual(info["value"], "Не указано")


@unittest.skipUnless(
    (DEFAULT_DATA / "course_pack/shap_cards.csv").exists(),
    "Course data is distributed separately",
)
class SuppliedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()

    def test_group9_eight_reconstruct_and_match_threshold(self):
        d = self.data
        self.assertEqual(len(d.cards), 8)
        self.assertEqual(set(d.cards.team), {ASSIGNED_TEAM})
        self.assertEqual(len(d.features), 73)
        self.assertLessEqual(d.max_error, 1e-6)
        expected = np.where(
            d.cards.y_true.eq(1),
            np.where(d.cards.reconstructed.ge(d.threshold), "TP", "FN"),
            np.where(d.cards.reconstructed.ge(d.threshold), "FP", "TN"),
        )
        np.testing.assert_array_equal(expected, d.cards.outcome)

    def test_group9_card_ids_and_outcomes(self):
        self.assertEqual(
            set(self.data.cards.index),
            {522884, 520015, 526940, 521241, 523455, 524095, 528237, 519646},
        )
        self.assertEqual(
            select(self.data).outcome.value_counts().to_dict(),
            {"FN": 2, "FP": 2, "TN": 2, "TP": 2},
        )
        self.assertTrue(select(self.data, 1).empty)
        self.assertEqual(set(self.data.raw.index), set(self.data.cards.index))
        self.assertEqual(set(self.data.shap.index), set(self.data.cards.index))

    def test_source_time_formula_and_frozen_frequency(self):
        d = self.data
        raw = d.raw.loc[524095]
        delta = (
            pd.Timestamp(raw["Создан"]) - pd.Timestamp(raw["Время последнего события"])
        ).total_seconds()
        self.assertAlmostEqual(d.prepared.loc[524095, "create_lag_s"], delta)
        self.assertAlmostEqual(
            d.prepared.loc[CONFIRMED, "freq_Наименование"], 0.07382640999662277
        )

    def test_confirmed_case_has_matching_attack_evidence(self):
        d = self.data
        self.assertEqual(d.cards.loc[CONFIRMED, "outcome"], "TP")
        self.assertIn("CVE-2018-10561", d.raw.loc[CONFIRMED, "Команда"])
        self.assertIn("CVE-2018-10561", d.raw.loc[CONFIRMED, "Комментарий"])
        self.assertGreater(d.shap.loc[CONFIRMED, "Команда"], 0)

    def test_doubtful_case_has_negative_attack_text_contribution(self):
        d = self.data
        self.assertEqual(d.cards.loc[DOUBTFUL, "outcome"], "FN")
        self.assertIn("CVE-2017-0144", d.raw.loc[DOUBTFUL, "Команда"])
        self.assertIn("успешная эксплуатация", d.raw.loc[DOUBTFUL, "Комментарий"])
        self.assertLess(d.shap.loc[DOUBTFUL, "Команда"], 0)
        self.assertLess(d.cards.loc[DOUBTFUL, "reconstructed"], d.threshold)

    def test_case_links_and_initial_card_stay_in_group9(self):
        for i in [CONFIRMED, DOUBTFUL, FALSE_ALARM, FIRST_CARD]:
            self.assertIn(i, self.data.cards.index)
            self.assertEqual(self.data.cards.loc[i, "team"], ASSIGNED_TEAM)
        answers = cases(self.data)
        self.assertEqual(answers["confirmed_button"], f"Открыть карточку {CONFIRMED}")
        self.assertEqual(answers["doubtful_button"], f"Открыть карточку {DOUBTFUL}")
        self.assertEqual(
            answers["false_alarm_button"], f"Открыть карточку {FALSE_ALARM}"
        )

    def test_table_distinguishes_model_decision_from_soc_verdict(self):
        rows = overview(self.data).set_index("Карточка")
        self.assertEqual(len(rows), 8)
        false_alarm = rows.loc[str(FALSE_ALARM)]
        self.assertEqual(
            false_alarm[["Решение модели", "Вердикт SOC", "Исход"]].tolist(),
            ["В приоритете", "False Positive", "FP"],
        )
        self.assertEqual(false_alarm["От порога, п. п."], "+3,4028")
        self.assertTrue(rows.loc[str(DOUBTFUL), "От порога, п. п."].startswith("-"))
        self.assertIsNone(self.data.raw.loc[FALSE_ALARM, "Команда"])
        self.assertAlmostEqual(
            self.data.shap.loc[FALSE_ALARM, "Команда"], 0.785128, places=6
        )

    def test_group_comparison_keeps_all_eight_signed_values(self):
        d = self.data
        field = "src_is_private"
        self.assertEqual(d.prepared[field].notna().sum(), 1)
        figure = signed_view(d, field)["signed_fig"]
        np.testing.assert_allclose(figure.data[0].x, d.shap[field].values)
        self.assertEqual(d.practice_size, 320)
        self.assertEqual(d.practice_importance.index.get_loc("Команда"), 4)
        self.assertEqual(d.importance[ASSIGNED_TEAM].index[0], "Команда")
        self.assertEqual(len(comparison(d)["importance_fig"].data), 2)

    def test_all_waterfalls_preserve_complete_sum(self):
        d = self.data
        for i in d.cards.index:
            self.assertAlmostEqual(
                contributions(d, i).value.sum(),
                d.shap.loc[i, d.features].sum(),
                places=10,
            )

    def test_both_figures_explain_the_same_selected_card(self):
        data = self.data
        self.assertEqual(set(filtered_cards(data, "FN").index), {522884, 520015})
        for card_id, row in data.cards.iterrows():
            with self.subTest(card_id=card_id):
                view = selected_card(data, card_id)
                waterfall = view["waterfall_fig"]
                self.assertAlmostEqual(
                    float(sigmoid(waterfall.layout.shapes[0].x0)), data.threshold
                )
                self.assertAlmostEqual(
                    float(sigmoid(waterfall.data[0].customdata[-1])),
                    row.proba,
                    delta=1e-6,
                )
                self.assertEqual(
                    "shap-risk" in view["card_value_class"], row.outcome == "FN"
                )
                balance = view["balance_fig"]
                positive, negative, net = balance.data[0].x
                self.assertGreaterEqual(positive, 0)
                self.assertLessEqual(negative, 0)
                self.assertAlmostEqual(positive + negative, net)
                self.assertAlmostEqual(
                    float(sigmoid(data.shap.loc[card_id, "base"] + net)),
                    row.proba,
                    delta=1e-6,
                )
                self.assertEqual(
                    net >= balance.layout.shapes[0].x0, row.proba >= data.threshold
                )
                if row.outcome == "FN":
                    self.assertLess(positive, balance.layout.shapes[0].x0)


if __name__ == "__main__":
    unittest.main()
