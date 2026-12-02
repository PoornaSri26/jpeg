"""Correctness tests for the steganalysis pipeline: JPEG round trip, embedding, metrics, folds.

No training; the only data is a synthetic image built in memory.
    py -3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.data import ALGORITHMS, embed, make_folds, rows_for  # noqa: E402
from src.jpeg import decode_nonrounded, dct_matrix, encode, quant_table  # noqa: E402
from src.metrics import (  # noqa: E402
    auc,
    detection_report,
    pauc_low_far,
    per_group_report,
    pmd_at_far,
)


# one cover row plus one stego row per embedder
ROWS_PER_COVER = 1 + len(ALGORITHMS)


def smooth_image(size: int = 64) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = 0.4 + 0.2 * np.sin(2 * np.pi * xx) + 0.1 * np.cos(4 * np.pi * yy)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


class TestJpeg(unittest.TestCase):
    def test_dct_matrix_is_orthonormal(self):
        D = dct_matrix(8)
        self.assertTrue(np.allclose(D @ D.T, np.eye(8), atol=1e-5))

    def test_quant_tables(self):
        self.assertEqual(float(quant_table(50)[0, 0]), 16.0)
        self.assertTrue(np.all(quant_table(75) >= quant_table(95)))
        self.assertTrue(np.all(quant_table(75) >= 1.0))

    def test_roundtrip_keeps_the_image(self):
        img = smooth_image()
        q, Q = encode(img, 90)
        self.assertEqual(q.shape, img.shape)      # image layout, not block layout
        self.assertEqual(q.dtype, np.int16)
        self.assertEqual(Q.shape, img.shape)      # tiled over the image
        dec = decode_nonrounded(q, Q)
        self.assertEqual(dec.shape, img.shape)
        self.assertLess(float(np.abs(dec - img).max()), 0.05)

    def test_higher_quality_roundtrips_better(self):
        img = smooth_image()
        errs = []
        for qf in (75, 95):
            q, Q = encode(img, qf)
            errs.append(float(np.abs(decode_nonrounded(q, Q) - img).mean()))
        self.assertLess(errs[1], errs[0])


class TestEmbedding(unittest.TestCase):
    def test_embedding_skips_dc_and_moves_by_one(self):
        q = np.full((16, 16), 2, dtype=np.int16)
        q[::8, ::8] = 0                      # DC coefficients carry the image, not the payload
        rng = np.random.default_rng(0)
        q2, n = embed(q, "uerd", 0.4, rng)
        self.assertGreater(n, 0)
        diff = q2.astype(int) - q.astype(int)
        self.assertEqual(int((diff != 0).sum()), n)
        self.assertFalse(np.any(diff[::8, ::8] != 0))
        self.assertTrue(set(np.unique(diff[diff != 0])) <= {-1, 1})
        self.assertTrue(np.all(np.abs(q2) >= np.abs(q)))   # away from zero

    def test_unknown_algorithm_is_rejected(self):
        q = np.full((8, 8), 3, dtype=np.int16)
        with self.assertRaises(ValueError):
            embed(q, "nope", 0.4, np.random.default_rng(0))


class TestDetectionMetrics(unittest.TestCase):
    def test_chance_and_perfect_separation(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 200 + [1] * 200)
        chance = pauc_low_far(y, rng.normal(size=400))
        self.assertLess(abs(chance), 0.10)
        perfect = np.concatenate([np.zeros(200), np.ones(200) + 1.0])
        self.assertAlmostEqual(pauc_low_far(y, perfect), 1.0, places=6)
        self.assertAlmostEqual(auc(y, perfect), 1.0, places=6)
        self.assertAlmostEqual(pmd_at_far(y, perfect), 0.0, places=6)

    def test_detection_report_keys(self):
        rep = detection_report([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8])
        for key in ("n", "n_positive", "auc", "pauc@5%far", "pmd@5%far"):
            self.assertIn(key, rep)
        self.assertEqual(rep["n"], 4)
        self.assertEqual(rep["n_positive"], 2)

    def test_per_group_report_scores_each_embedder_against_all_covers(self):
        """Regression: grouping every row by algorithm made covers a class of their own and
        every per-embedder AUC came out NaN."""
        rows, scores = [], []
        for i in range(20):
            rows.append({"label": "cover", "algorithm": "none", "qf": 90})
            scores.append(0.0 + 0.001 * i)
        for algo in ("juniward", "mipod", "uerd"):
            for i in range(10):
                rows.append({"label": "stego", "algorithm": algo, "qf": 90})
                scores.append(0.5 + 0.001 * i)
        rep = per_group_report(rows, scores, "algorithm")
        self.assertEqual(len(rep), 3)
        for row in rep:
            self.assertIn(row["algorithm"], ("juniward", "mipod", "uerd"))
            self.assertEqual(row["n_positive"], 10)
            self.assertEqual(row["n"], 30)          # 10 stego of that embedder + all 20 covers
            self.assertFalse(np.isnan(row["auc"]))
            self.assertAlmostEqual(row["auc"], 1.0)


class TestFolds(unittest.TestCase):
    def test_a_cover_and_its_stegos_share_a_fold(self):
        rows = []
        for c in range(12):
            for k in range(ROWS_PER_COVER):
                rows.append({"cover_id": f"c{c:02d}", "row": c * ROWS_PER_COVER + k,
                             "label": "cover" if k == 0 else "stego",
                             "algorithm": "none" if k == 0 else ("juniward", "mipod", "uerd")[k - 1],
                             "qf": 90})
        cfg = {"folds": 3, "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            folds = make_folds(rows, cfg, td)
            self.assertEqual(len(folds), 3)
            for f in folds:
                self.assertFalse(set(f["train"]) & set(f["test"]))
                self.assertFalse(set(f["val"]) & set(f["test"]))
                self.assertFalse(set(f["train"]) & set(f["val"]))
                # every row of a test cover is reachable, i.e. nothing was split per image
                self.assertEqual(len(rows_for(rows, set(f["test"]))),
                                 len(f["test"]) * ROWS_PER_COVER)
            self.assertEqual(sorted(c for f in folds for c in f["test"]),
                             sorted({r["cover_id"] for r in rows}))


if __name__ == "__main__":
    unittest.main()
