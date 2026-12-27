import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.upgrade_data import prepare, split_ids, hash_ids
from src.upgrade_metrics import select_threshold, evaluate
from src.upgrade_train import run


class UpgradeTests(unittest.TestCase):
    def test_exact_test_and_threshold_ties(self):
        ids = np.arange(150)
        y = (ids % 5 == 0).astype(int)
        assignments = split_ids(ids, y, normal_fraction=1)
        h = hash_ids(ids, 42)
        for label in (0,1):
            idx = np.flatnonzero(y == label)
            expected = idx[np.argsort(h[idx])[:round(len(idx)*.2)]]
            self.assertEqual(set(expected), set(np.flatnonzero((y==label)&(assignments=="test"))))
        target = select_threshold([1,0,1,0], [.9,.9,.7,.1], .70, .70)
        self.assertFalse(target["target_met"])
        result = evaluate([1,0,1,0], [.9,.9,.7,.1], target["threshold"])
        self.assertEqual(target["flagged"], result["flagged"])

    def test_threshold_feasible_and_impossible_budget(self):
        labels = np.r_[np.ones(6), np.zeros(994)]
        scores = np.linspace(1,0,1000)
        op = select_threshold(labels, scores)
        self.assertTrue(op["target_met"])
        result = evaluate(labels, scores, op["threshold"])
        self.assertAlmostEqual(result["budgets"]["1.0%"]["precision_ceiling"], .6)

    def test_default_threshold_targets_match_requested_floor(self):
        labels = np.r_[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, np.zeros(89)]
        scores = np.arange(len(labels), 0, -1, dtype=float)
        op = select_threshold(labels, scores)
        self.assertTrue(op["target_met"])
        self.assertGreaterEqual(op["precision"], .55)
        self.assertGreaterEqual(op["recall"], .45)

    def test_end_to_end_synthetic(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root/"raw"
            raw.mkdir()
            ids = np.arange(400)
            y = (ids % 5 == 0).astype(int)
            signal = y + rng.normal(0,.1,len(ids))
            pd.DataFrame({"Id":ids,"Response":y,"L0_S0_F0":signal,
                          "L1_S1_F1":np.where(ids%3, signal, np.nan)}).to_csv(
                              raw/"train_numeric.csv",index=False)
            pd.DataFrame({"Id":ids,"L0_S0_D0":ids*.01,"L1_S1_D1":ids*.01+signal}).to_csv(
                raw/"train_date.csv",index=False)
            pd.DataFrame({"Id":ids,"L0_S0_F2":np.where(ids%3,"A","B")}).to_csv(
                raw/"train_categorical.csv",index=False)
            manifest = prepare(raw,root/"prepared",chunksize=73,normal_fraction=1,context=True)
            self.assertEqual(manifest["splits"]["test"]["rows"],80)
            report = run(root/"prepared",root/"results",names=["hist"],estimators=25)
            self.assertTrue((root/"results"/"locked_model.json").exists())
            self.assertEqual(report["test"]["rows"],80)
            self.assertTrue(report["test"]["target_met"])

    def test_misalignment_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ids = np.arange(100)
            pd.DataFrame({"Id":ids,"Response":ids%2,"L0_S0_F0":ids}).to_csv(root/"train_numeric.csv",index=False)
            pd.DataFrame({"Id":ids[::-1],"L0_S0_D0":ids}).to_csv(root/"train_date.csv",index=False)
            with self.assertRaisesRegex(ValueError, "not aligned"):
                prepare(root,root/"prepared")


if __name__ == "__main__":
    unittest.main()
