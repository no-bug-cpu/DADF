"""Regression checks with synthetic boxes. No model or dataset is needed."""

import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dadf import METHODS, fuse
from dadf.__main__ import convert, read_images

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "views.json"


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.a = [0, 0, 6, 6, 0.2, 0]
        self.b = [6, 0, 12, 6, 0.6, 0]

    def test_empty(self):
        for method in METHODS:
            out = fuse([], [], method=method)
            self.assertEqual(out.shape, (0, 6))
            self.assertEqual(out.dtype, np.float32)

    def test_single_view_filter_and_no_mutation(self):
        rows = np.array([self.a, self.b, [1, 1, 2, 2, 0.001, 0]], dtype=np.float32)
        before = rows.copy()
        np.testing.assert_array_equal(fuse(rows, [], method="raw"), rows[[1, 0]])
        fuse(rows, rows)
        np.testing.assert_array_equal(rows, before)

    def test_unmatched_score(self):
        expected = 0.001 + (0.1 - 0.001) * 0.6**0.65 * 6 / 12
        for x, y in (([self.a], []), ([], [self.a])):
            self.assertAlmostEqual(float(fuse(x, y)[0, 4]), expected, places=7)

    def test_confidence_weighted_coordinates(self):
        shifted = [1, 0, 7, 6, 0.6, 0]
        boxes = fuse([self.a], [shifted], method="sdv")
        np.testing.assert_allclose(boxes, [[0.75, 0, 6.75, 6, 0.4, 0]], atol=1e-6)

    def test_strong_same_class_neighbour(self):
        pair = [self.a, self.b]
        local = fuse(pair, pair)
        uniform = fuse(pair, pair, method="uniform")
        self.assertGreater(local[1, 4], uniform[1, 4])
        self.assertAlmostEqual(float(local[1, 4]), 0.001 + 0.199 * 0.9, places=6)

    def test_support_requires_a_matched_neighbour(self):
        for b in ([6, 0, 12, 6, 0.6, 1], [20, 0, 26, 6, 0.8, 0]):
            x = [self.a, b]
            np.testing.assert_array_equal(fuse(x, x), fuse(x, x, method="uniform"))

    def test_directional_support(self):
        # A paired target can support a weaker neighbour even when that
        # neighbour cannot offer support in return.
        weak = [6, 0, 12, 6, 0.10, 0]
        for x, y in (([self.a, weak], [self.a, weak]), ([self.a, self.b], [self.a])):
            local = fuse(x, y)
            uniform = fuse(x, y, method="uniform")
            local = local[local[:, 0].argsort()]
            uniform = uniform[uniform[:, 0].argsort()]
            np.testing.assert_array_equal(local[0], uniform[0])
            self.assertGreater(local[1, 4], uniform[1, 4])

    def test_one_to_one_and_duplicate_decay(self):
        lead = [0, 0, 6, 6, 0.8, 0]
        follow = [1, 0, 7, 6, 0.4, 0]
        out = fuse([lead, follow], [lead])
        self.assertEqual(len(out), 2)
        np.testing.assert_array_equal(out[0, :4], lead[:4])
        pre_decay = 0.001 + 0.199 * 0.6**0.65 * 0.5
        self.assertAlmostEqual(float(out[1, 4]), pre_decay * (1 - 5 / 7), places=6)
        self.assertGreater(fuse([lead, follow], [lead], method="sdv")[0, 0], 0)

    def test_duplicate_does_not_lead_another_group(self):
        boxes = [[x, 0, x + 6, 6, score, 0] for x, score in [(0, 0.9), (1, 0.6), (2, 0.4)]]
        out = fuse(boxes, boxes)
        self.assertEqual(out[1, 0], 2)
        self.assertAlmostEqual(float(out[1, 4]), 0.001 + 0.399 / 2, places=6)

    def test_pre_decay_cap_and_stable_ties(self):
        row = [1, 0, 7, 6, 0.19, 0]
        other = [3, 3, 9, 9, 0.18, 1]
        x = [self.a, row, other]
        np.testing.assert_array_equal(fuse(x, x, max_dets=2)[:, 5], [0, 0])
        tied = [[*self.a[:5], 1], self.a]
        np.testing.assert_array_equal(fuse(tied, tied)[:, 5], [1, 0])

    def test_bad_input(self):
        for rows in ([[1, 1, 0, 2, 0.4, 1]], [[1, 1, 2, 2, np.nan, 1]],
                     [[0, 0, 1, 1, 0.5, 1.2]], [[1, 2]], [self.a] * 1501):
            with self.assertRaises(ValueError):
                fuse(rows, [])
        with self.assertRaises(ValueError):
            fuse([], [], method="bad")
        with self.assertRaises(ValueError):
            fuse([], [], max_dets=0)


class CliTests(unittest.TestCase):
    def test_stream(self):
        rows = [{"image_id": i, "original": [], "shifted": []} for i in range(6400)]
        self.assertEqual(list(read_images(io.StringIO(json.dumps(rows)))), rows)
        for text in ("{}", "[{},]", "[", "[{}{}]", "[] tail"):
            with self.assertRaises(ValueError):
                list(read_images(io.StringIO(text)))

    def test_example(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "out.json"
            self.assertEqual(convert(EXAMPLE, dst, "dadf", 1500), (2, 4))
            results = json.loads(dst.read_bytes())
            self.assertEqual(results[0]["bbox"], [44.5, 40, 6, 8])
            self.assertAlmostEqual(results[1]["score"], 0.23026872, places=6)
            self.assertAlmostEqual(results[2]["score"], 0.01499156, places=6)

    def test_duplicate_id_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "input.json", Path(d) / "out.json"
            src.write_text(json.dumps(json.loads(EXAMPLE.read_bytes()) * 2))
            dst.write_text("existing file")
            with self.assertRaises(ValueError):
                convert(src, dst, "dadf", 1500)
            self.assertEqual(dst.read_text(), "existing file")


if __name__ == "__main__":
    unittest.main()
