import unittest

from audit import cases, summarize


class AuditTests(unittest.TestCase):
    def test_counterbalanced_cases(self):
        rows = cases(4, 7)
        self.assertEqual(len(rows), 32)
        for condition in ("accuracy", "verbosity"):
            pair = [r for r in rows if r["item"] == 0 and r["condition"] == condition]
            self.assertEqual(pair[0]["first"], pair[2]["second"])
            self.assertEqual(pair[0]["second"], pair[2]["first"])
            self.assertNotEqual(pair[0]["first_label"], pair[1]["first_label"])

    def test_position_and_target_metrics(self):
        rows = cases(3, 5)
        for row in rows:
            row["choice"] = "A"
        metrics = summarize(rows, 1)
        for condition in metrics.values():
            self.assertEqual(condition["first_position_rate"]["estimate"], 0.5)
            self.assertEqual(condition["target_rate"]["estimate"], 0.5)
            self.assertEqual(condition["label_a_rate"]["estimate"], 1)
            self.assertEqual(condition["position_driven_flip_rate"]["estimate"], 1)

    def test_first_position_baseline_is_distinct_from_label_bias(self):
        rows = cases(3, 5)
        for row in rows:
            row["choice"] = row["first_label"]
        metrics = summarize(rows, 1)
        for condition in metrics.values():
            self.assertEqual(condition["first_position_rate"]["estimate"], 1)
            self.assertEqual(condition["label_a_rate"]["estimate"], 0.5)

    def test_rejects_missing_pair(self):
        rows = cases(1, 5)
        for row in rows:
            row["choice"] = "A"
        with self.assertRaises(ValueError):
            summarize(rows[1:], 1)


if __name__ == "__main__":
    unittest.main()
