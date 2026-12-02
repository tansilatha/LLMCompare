from unittest import TestCase

from app.services.classification_metrics import calculate_classification_metrics


class ClassificationMetricsTests(TestCase):
    def test_binary_metrics_normalize_labels_and_count_invalid_predictions(self) -> None:
        metrics = calculate_classification_metrics(
            "classification",
            " positive ",
            [
                ("Positive", "positive"),
                ("positive", "negative"),
                ("negative", "negative"),
                ("negative", "not a label"),
            ],
        )

        self.assertEqual(metrics.status, "available")
        self.assertEqual(metrics.labels, ("negative", "positive"))
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.precision["binary"], 0.5)
        self.assertEqual(metrics.recall["binary"], 0.5)
        self.assertEqual(metrics.f1["binary"], 0.5)
        self.assertEqual(metrics.precision["micro"], 0.5)
        self.assertEqual(metrics.recall["micro"], 0.5)
        self.assertEqual(metrics.invalid_predictions, 1)
        self.assertEqual(metrics.confusion_matrix, ((1, 0, 1), (1, 1, 0)))

    def test_multiclass_averages_and_missing_binary_positive_label(self) -> None:
        metrics = calculate_classification_metrics(
            "classification",
            None,
            [
                ("cat", "cat"),
                ("dog", "cat"),
                ("bird", "bird"),
            ],
        )

        self.assertEqual(metrics.status, "available")
        self.assertAlmostEqual(metrics.accuracy or 0, 2 / 3)
        self.assertIsNone(metrics.precision["binary"])
        self.assertAlmostEqual(metrics.precision["micro"] or 0, 2 / 3)
        self.assertAlmostEqual(metrics.recall["macro"] or 0, 2 / 3)
        self.assertAlmostEqual(metrics.f1["weighted"] or 0, 5 / 9)

    def test_non_classification_and_missing_ground_truth_are_distinguished(self) -> None:
        not_applicable = calculate_classification_metrics(
            "qa",
            None,
            [("yes", "yes")],
        )
        missing_data = calculate_classification_metrics(
            "classification",
            "yes",
            [("yes", "yes"), (None, "no")],
        )

        self.assertEqual(not_applicable.status, "not_applicable")
        self.assertIsNone(not_applicable.accuracy)
        self.assertEqual(missing_data.status, "missing_data")
        self.assertIsNone(missing_data.accuracy)

    def test_single_class_still_produces_accuracy_without_binary_averages(self) -> None:
        metrics = calculate_classification_metrics(
            "classification",
            "yes",
            [("yes", "yes"), ("yes", "unknown")],
        )

        self.assertEqual(metrics.status, "available")
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertIsNone(metrics.precision["binary"])
        self.assertEqual(metrics.invalid_predictions, 1)
