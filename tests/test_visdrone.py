"""Synthetic checks of the dataset-specific evaluator."""

from pathlib import Path
import tempfile
import unittest

from tools.evaluate_visdrone import evaluate


class VisDroneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.labels = Path(directory.name)
        self.images = [
            {"id": n, "file_name": f"{n}.jpg", "width": 100, "height": 100}
            for n in (1, 2)
        ]
        (self.labels / "1.txt").write_text(
            "1,1,20,20,0,0,0,0\n40,40,10,10,1,1,0,0\n60,60,10,10,1,2,0,0\n"
        )
        (self.labels / "2.txt").write_text("40,40,10,10,1,1,0,0\n")
        self.pred = [dict(image_id=n, category_id=1, bbox=[40, 40, 10, 10], score=0.8)
                     for n in (1, 2)]

    def test_category_frequency_and_ignored_regions(self):
        self.pred.append(dict(image_id=1, category_id=1, bbox=[5, 5, 5, 5], score=0.99))
        result = evaluate(self.images, self.labels, self.pred)
        self.assertAlmostEqual(result["official"]["AP"], 100 * 2 / 3)
        self.assertAlmostEqual(result["category_macro_diagnostic"]["AP"], 50)
        self.assertAlmostEqual(result["official"]["AR1"], 100 * 2 / 3)

    def test_zero_based_ids_are_rejected(self):
        self.pred[0]["category_id"] = 0
        with self.assertRaises(ValueError):
            evaluate(self.images, self.labels, self.pred)

    def test_missing_images_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.images[:1], self.labels, self.pred)

    def test_no_predictions(self):
        self.assertEqual(evaluate(self.images, self.labels, [])["official"]["AP"], 0)

    def test_score_ties_follow_metadata_order(self):
        # Image 2 contributes an equally scored false alarm before image 1.
        rows = [self.pred[0], dict(image_id=2, category_id=1, bbox=[70, 70, 6, 6], score=0.8)]
        a = evaluate(self.images, self.labels, rows)
        b = evaluate(self.images[::-1], self.labels, rows)
        self.assertGreater(a["official"]["AP"], b["official"]["AP"])


if __name__ == "__main__":
    unittest.main()
