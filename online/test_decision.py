"""Run with python -m unittest discover -s online -t ."""
import json
import unittest

import numpy as np
import polars as pl

from .stream import prior_events
from .calibration import trailing_rank
from .engineer import prior_z, earlier_count
from .decision import (POLICY, RESULTS, classify, load_policy, select_threshold,
                       sensitivity)


class DecisionTests(unittest.TestCase):
    def test_all_periods_and_ties(self):
        y = np.tile(np.repeat([1, 0], 10), 3)
        t = np.repeat([20, 40, 60], 20)
        z = np.tile([.8]*9 + [.1] + [.8]*3 + [.1]*7, 3)
        cut, rows = select_threshold(y, z, t)
        self.assertEqual(cut, .8)
        for row in rows:
            self.assertTrue(row["joint_feasible"])
            self.assertAlmostEqual(row["precision_equal_prior"], .75)
            self.assertAlmostEqual(row["recall"], .90)

    def test_strict_bounds_and_recall_floor(self):
        for tp, fp, ok in [(14,6,False),(16,4,False),(13,5,False),(14,5,True)]:
            y = np.tile(np.repeat([1, 0], 20), 3)
            z = np.tile([1]*tp + [0]*(20-tp) + [1]*fp + [0]*(20-fp), 3)
            _, rows = select_threshold(y,z,np.repeat([10,20,30],40))
            self.assertEqual(rows[0]["joint_feasible"], ok)

    def test_unseen_and_future_ids_are_indistinguishable(self):
        query = pl.DataFrame({"Id":[10,20], "start":[1.,8.], "end":[8.,8.]})
        log = pl.DataFrame({"Id":[11,21,9], "start":[1.,8.,12.]})
        seen = prior_events(log, query, "starts")
        prefix = prior_events(log.head(1), query, "starts")
        self.assertTrue(seen.equals(prefix))
        self.assertEqual(seen["observed_co_start_plus"].to_list(), [1.,0.])
        changed = log.with_columns(pl.lit(-1).alias("Response"), pl.lit(8000.).alias("end"))
        self.assertTrue(seen.equals(prior_events(changed, query, "starts")))

    def test_closed_blocks_only(self):
        scores = np.array([.4, .1, .8, .2, .5])
        ticks = np.array([100, 130, 240, 240, 600])
        before = trailing_rank(scores, ticks)
        scores[3:] = 1
        np.testing.assert_array_equal(before[:3], trailing_rank(scores, ticks)[:3])
        self.assertEqual(before[0], .5)

    def test_no_future_sensor_context(self):
        t = np.r_[np.arange(50),49,50]
        values = np.sin(t)
        a = prior_z(values, t, 60)
        values[-2:] = 777
        self.assertEqual(a[49],prior_z(values,t,60)[49])
        self.assertEqual(earlier_count(np.ones(len(t)), t)[49],49)

    def test_other_products_and_labels_not_inputs(self):
        spec, policy = load_policy(POLICY)
        frame = pl.DataFrame({c: [0., 1.] for c in spec["columns"]})
        z, ranks, alerts = classify(frame, [300.,301.], [.01,.1], [2.,3.])
        changed = frame.head(1).with_columns(pl.lit(1001).alias("Id"), pl.lit(1).alias("Response"))
        z0, rank0, flag = classify(changed, [300.], [.01,.1], [2.,3.])
        self.assertEqual(z0[0], z[0])
        self.assertEqual(len(alerts), len(frame))
        self.assertEqual(flag[0], ranks[0] >= policy["threshold"])

    def test_sampling_exact(self):
        # 4 draws out of 5 eligible negatives with 1 false positive.
        # TP=3. The band holds iff the one false positive is in the draw.
        result = sensitivity(dict(tp=3, fp=1, tn=4, defects=4))
        self.assertAlmostEqual(result["probability_in_band"], .8)
        self.assertEqual(result["median_precision"], .75)

    def test_release_consistency(self):
        _, spec = load_policy()
        import csv
        import hashlib
        with (RESULTS / "metrics.csv").open(encoding="utf8") as stream:
            primary, reference = list(csv.DictReader(stream))
        self.assertEqual([primary["cohort"], reference["cohort"]], ["1:1", "natural"])
        self.assertEqual(int(primary["products"]), 2 * int(primary["defects"]))
        for field in ("tp", "fn", "threshold"):
            self.assertEqual(primary[field], reference[field])
        self.assertEqual(float(primary["threshold"]), spec["threshold"])
        audit = json.loads((RESULTS / "audit.json").read_text(encoding="utf8"))
        self.assertEqual(audit["model_sha256"], spec["model_sha256"])
        self.assertEqual(audit["policy_sha256"], hashlib.sha256(POLICY.read_bytes()).hexdigest())
        self.assertEqual(audit["duplicate_scores"], 0)
        self.assertEqual(audit["products_scored"], int(reference["products"]))


if __name__ == "__main__":
    unittest.main()
