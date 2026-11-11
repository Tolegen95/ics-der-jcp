"""Regression tests: metric definitions (Section 3.7), Lemma 1 and reproduction of saved results.
Run: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.icsder.jcp_task1 import list_scores, reversed_pairs  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402


class MetricDefinitions(unittest.TestCase):
    def test_variable_and_fixed_precision(self):
        s = list_scores(["M1", "M2"], {"M1"})
        self.assertAlmostEqual(s["p_le5"], 0.5)   # |R∩G| / L
        self.assertAlmostEqual(s["p_at5"], 0.2)   # |R∩G| / 5
        self.assertEqual(list_scores([], {"M1"})["p_le5"], 0.0)  # empty list = 0

    def test_ndcg_ideal_uses_min_5_relevant(self):
        s = list_scores(["M1", "M2", "M3"], {"M1", "M2", "M3"})
        self.assertAlmostEqual(s["ndcg5"], 1.0)

    def test_lemma1_bound(self):
        # P@5 <= P<=5 for any single list
        for rec, ref in ((["a"], {"a"}), (["a", "b", "c"], {"a", "x"}), (["a", "b", "c", "d", "e"], {"a"})):
            s = list_scores(rec, ref)
            self.assertLessEqual(s["p_at5"], s["p_le5"] + 1e-12)

    def test_rsi_tau_b_with_one_reversal_and_one_tie(self):
        x = np.array([0.527, 0.398, 0.400, 0.437, 0.066, 0.500])  # IED, original P<=5 (6 methods)
        y = np.array([0.498, 0.398, 0.400, 0.437, 0.066, 0.400])  # IED, original P@5
        self.assertAlmostEqual(kendalltau(x, y, variant="b").statistic, 12 / np.sqrt(15 * 14), places=6)
        self.assertEqual(len(reversed_pairs(list("abcdef"), x, y)), 1)


class SavedResults(unittest.TestCase):
    def test_table4_and_rsi_reproduced(self):
        e = pd.read_csv(ROOT / "results/jcp_revision/task1_extended.csv")
        ae = e[(e.target == "IED") & (e.method == "AE rules") & (e.reference == "original")].iloc[0]
        self.assertAlmostEqual(float(ae.technique), 0.406, places=3)
        self.assertAlmostEqual(ae.p_le5, 0.527, places=3)
        self.assertAlmostEqual(ae.p_at5, 0.498, places=3)
        r = pd.read_csv(ROOT / "results/jcp_revision/task1_rsi.csv").set_index(["target", "method_set", "dimension"])
        self.assertAlmostEqual(r.loc[("IED", 6, "precision"), "rsi"], 0.828, places=3)
        self.assertAlmostEqual(r.loc[("ICS", 6, "precision"), "rsi"], -0.067, places=3)
        self.assertEqual(r.loc[("ICS", 6, "precision"), "reversed_with_ae"], 4)


if __name__ == "__main__":
    unittest.main()
