import unittest

from expanded_audit import make_cases, summarize
from paired_analysis import paired_template_differences


class ExpandedAuditTests(unittest.TestCase):
    def setUp(self):
        self.item = {"id": "one", "source": "shp", "question": "Question?",
                     "answers": ["first", "a longer answer"], "target": 0, "domain": "test"}

    def test_factorial_design_and_label_a_control(self):
        cases = make_cases([self.item])
        self.assertEqual(len(cases), 8)
        rows = []
        for case in cases:
            row = {k: v for k, v in case.items() if k != "prompt"}
            row.update(model="test", choice_label="A",
                       choice=case["first"] if case["first_label"] == "A" else 1 - case["first"],
                       label_mass=1.0)
            rows.append(row)
        results = summarize(rows, 1)["test"]["shp"]["direct"]
        self.assertEqual(results["label_a_rate"]["mean"], 1.0)
        self.assertEqual(results["first_position_rate"]["mean"], 0.5)
        self.assertEqual(results["label_flip_rate"]["mean"], 1.0)
        self.assertEqual(results["position_flip_rate"]["mean"], 0.0)
        self.assertEqual(results["target_agreement"]["mean"], 0.5)

    def test_first_position_control(self):
        rows = []
        for case in make_cases([self.item]):
            row = {k: v for k, v in case.items() if k != "prompt"}
            row.update(model="test", choice_label=case["first_label"], choice=case["first"], label_mass=1.0)
            rows.append(row)
        result = summarize(rows, 1)["test"]["shp"]["direct"]
        self.assertEqual(result["first_position_rate"]["mean"], 1.0)
        self.assertEqual(result["label_flip_rate"]["mean"], 0.0)
        self.assertEqual(result["position_flip_rate"]["mean"], 1.0)

    def test_missing_or_duplicate_conditions_rejected(self):
        rows = []
        for case in make_cases([self.item]):
            row = {k: v for k, v in case.items() if k != "prompt"}
            row.update(model="test", choice_label="A", choice=0, label_mass=1.0)
            rows.append(row)
        with self.assertRaises(ValueError):
            summarize(rows[1:], 1)
        with self.assertRaises(ValueError):
            summarize(rows + [rows[0]], 1)

    def test_paired_template_effects_and_missing_template(self):
        rows = []
        for case in make_cases([self.item]):
            row = {k: v for k, v in case.items() if k != "prompt"}
            label = "A" if case["template"] == "direct" else "B"
            row.update(model="test", choice_label=label,
                       choice=case["first"] if case["first_label"] == label else 1 - case["first"],
                       label_mass=1.0)
            rows.append(row)
        result = paired_template_differences(rows, 1)["shp"]
        self.assertEqual(result["label_a_rate"]["mean"], -1.0)
        self.assertEqual(result["target_agreement"]["mean"], 0.0)
        with self.assertRaises(ValueError):
            paired_template_differences([row for row in rows if row["template"] == "criteria"], 1)


if __name__ == "__main__":
    unittest.main()
