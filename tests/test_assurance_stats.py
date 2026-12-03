"""Statistical helpers of the assurance run, checked against independent references."""

import sys
import unittest
from pathlib import Path

import numpy as np
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from student_dropout.assurance import (  # noqa: E402
    benjamini_hochberg,
    holm,
    top_k_hits,
    wilson,
)


class Helpers(unittest.TestCase):
    def test_holm_matches_statsmodels(self):
        p = np.random.default_rng(1).uniform(0, 0.2, 7)
        self.assertTrue(np.allclose(holm(p), multipletests(p, method="holm")[1]))

    def test_bh_matches_statsmodels(self):
        p = np.random.default_rng(2).uniform(0, 0.1, 20)
        expected = multipletests(p, alpha=0.05, method="fdr_bh")[0]
        self.assertTrue((benjamini_hochberg(p, 0.05) == expected).all())

    def test_top_k_ignores_outcomes_and_breaks_ties_deterministically(self):
        p = np.array([0.9, 0.5, 0.5, 0.1])
        rid = np.array([10, 11, 12, 13])
        y1, y2 = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
        first = top_k_hits(y1, p, rid, 2)
        self.assertEqual(top_k_hits(y1, p, rid, 2), first)
        # Swapping the outcomes of the tied rows changes hits by exactly one.
        self.assertEqual(abs(top_k_hits(y2, p, rid, 2) - first), 1)

    def test_wilson_interval(self):
        lo, hi = wilson(30, 100)
        self.assertAlmostEqual(lo, 0.2189, places=3)
        self.assertAlmostEqual(hi, 0.3958, places=3)


if __name__ == "__main__":
    unittest.main()
