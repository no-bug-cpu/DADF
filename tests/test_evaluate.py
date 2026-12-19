"""Small synthetic examples with hand-computable detection and pair metrics."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "evaluate.py"
SPEC = importlib.util.spec_from_file_location("evaluate", SCRIPT)
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)
evaluate = evaluator.evaluate


def box(x, score=None, category=0, **kwargs):
    row = dict(image_id=1, category_id=category, bbox=[x, 42, 4, 4])
    if score is not None:
        row["score"] = score
    return dict(row, **kwargs)


def dataset(*labels, images=1):
    return {
        "images": [dict(id=i + 1, width=128, height=128) for i in range(images)],
        "categories": [dict(id=0), dict(id=9)],
        "annotations": [dict(r, id=i + 1) for i, r in enumerate(labels)],
    }


class CocoTests(unittest.TestCase):
    def test_score_sorting_and_limit(self):
        doc = dataset(box(44))
        rows = [box(44, .5), box(56, .9)]
        result = evaluate(doc, rows)
        self.assertEqual(result["evaluated_categories"], 1)
        self.assertEqual(result["AP"], 50)
        self.assertEqual(result["AR"], 100)
        self.assertEqual(evaluate(doc, rows, max_dets=1)["AP"], 0)

    def test_interpolated_precision_and_iou_boundary(self):
        result = evaluate(dataset(box(44), box(52)), [box(44, .8)])
        self.assertAlmostEqual(result["AP"], 100 * 51 / 101)
        self.assertEqual(result["AR"], 50)
        # Intersection 8, union 16. Only IoU 0.50 succeeds.
        result = evaluate(dataset(box(44)), [box(44, .8, bbox=[44, 42, 2, 4])])
        self.assertEqual(result["AP50"], 100)
        self.assertEqual(result["AP75"], 0)
        self.assertEqual(result["AP"], 10)
        self.assertEqual(result["AR"], 10)

    def test_limits_and_category_average(self):
        doc = dataset(box(44), box(48, category=9))
        rows = [box(44, .9), box(48, .8, category=9)]
        result = evaluate(doc, rows, max_dets=1, pairs=True)
        self.assertEqual(result["AP"], 100)
        self.assertEqual(result["pairs"]["R50"], 50)
        self.assertEqual(result["pairs"]["eligible_pairs"], 0)
        self.assertEqual(evaluate(doc, rows[:1])["AP"], 50)

    def test_crowd_absorbs_more_than_one_detection(self):
        doc = dataset(box(44), box(62, bbox=[62, 40, 24, 20], iscrowd=1))
        rows = [box(63, .9), box(68, .8), box(44, .7)]
        self.assertEqual(evaluate(doc, rows)["AP"], 100)

    def test_empty_and_undefined_metrics(self):
        self.assertEqual(evaluate(dataset(box(44)), [])["AP"], 0)
        result = evaluate(dataset(), [], pairs=True)
        self.assertIsNone(result["AP"])
        self.assertIsNone(result["pairs"]["pair_rate"])
        self.assertIsNone(result["pairs"]["R50"])
        json.dumps(result, allow_nan=False)

    def test_zero_sized_detections_and_image_file_stems(self):
        doc = dataset(box(44, image_id="frame"))
        doc["images"][0]["id"] = "frame"
        rows = [box(44, .8, image_id="frame", bbox=[0, 0, 0, 4]),
                box(44, .6, image_id="frame")]
        result = evaluate(doc, rows, pairs=True)
        self.assertEqual(result["AP"], 50)
        self.assertEqual(result["pairs"]["false_positives"], 1)

    def test_malformed_inputs(self):
        for bad in (box(44, .5, category=3), box(44, .5, image_id=2),
                    box(44, float("nan")), box(44, .5, bbox=[0, 0, -1, 4])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(dataset(), [bad])
        with self.assertRaises(ValueError):
            evaluate(dataset(), [], max_dets=0)

    def test_cli_json(self):
        data = [json.dumps(dataset(box(44), box(48))), json.dumps([box(44, .9), box(48, .8)])]
        argv = ["evaluate.py", "--annotations", "labels.json", "--detections", "boxes.json",
                "--pairs", "--fp-per-image", "1", "--max-dets", "1500"]
        output = io.StringIO()
        with patch("sys.argv", argv), patch.object(Path, "read_bytes", side_effect=data):
            with contextlib.redirect_stdout(output):
                evaluator.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["pairs"]["pair_rate"], 100)
        self.assertEqual(report["pairs"]["max_dets_per_image"], 1500)


class PairTests(unittest.TestCase):
    def test_overlapping_pairs_and_duplicates(self):
        doc = dataset(box(44), box(48), box(52))
        rows = [box(44, .9), box(44, .8), box(48, .7)]
        audit = evaluate(doc, rows, pairs=True)["pairs"]
        self.assertEqual(audit["eligible_pairs"], 2)
        self.assertEqual(audit["detected_pairs"], 1)
        self.assertEqual(audit["pair_rate"], 50)
        self.assertEqual(audit["duplicate_false_positives"], 1)
        self.assertIsNone(audit["strict_score_cutoff"])

    def test_exclusions_and_margin(self):
        # The first two centers share a cell under all four offsets.
        doc = dataset(box(44), box(45), box(48, area=64), box(48, ignore=1),
                      box(48, iscrowd=1), box(12), box(16))
        self.assertEqual(evaluate(doc, [], pairs=True)["pairs"]["eligible_pairs"], 0)
        audit = evaluate(doc, [], pairs=True, margin=0)["pairs"]
        self.assertEqual(audit["eligible_pairs"], 1)
        self.assertEqual(audit["pair_rate"], 0)

    def test_one_detection_cannot_cover_both_instances(self):
        doc = dataset(box(45), box(46))
        audit = evaluate(doc, [box(45, .9)], pairs=True)["pairs"]
        self.assertEqual(audit["eligible_pairs"], 1)
        self.assertEqual(audit["detected_pairs"], 0)
        self.assertEqual(audit["R50"], 50)

    def test_cutoff_ties_include_true_positives(self):
        doc = dataset(box(44), box(48))
        rows = [box(44, .9), box(48, .6), box(64, .6), box(65, .6)]
        audit = evaluate(doc, rows, pairs=True, fp_per_image=1)["pairs"]
        self.assertEqual(audit["strict_score_cutoff"], .6)
        self.assertEqual(audit["false_positives"], 0)
        self.assertEqual(audit["R50"], 50)
        self.assertEqual(audit["detected_pairs"], 0)

    def test_budget_is_global_and_counts_images_without_gt(self):
        doc = dataset(box(44), box(48), images=2)
        rows = [box(44, .9), box(48, .5), box(64, .8), box(65, .6), box(66, .3)]
        audit = evaluate(doc, rows, pairs=True, fp_per_image=1)["pairs"]
        self.assertEqual(audit["strict_score_cutoff"], .3)
        self.assertEqual(audit["false_positives"], 2)
        self.assertEqual(audit["detected_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
