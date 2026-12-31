"""Small regression tests, no raw data or training needed."""
import unittest

import numpy as np
import polars as pl

from .evaluate import sample_mask
from .features import partition, snapshot, throughput
from .train import choose


class OnlineTests(unittest.TestCase):
    def setUp(self):
        cols = {"Id": [1, 2, 3]}
        for i in range(52):
            tick = {0: [2., 5., 10.], 30: [4., np.nan, np.nan],
                    41: [np.nan, 7., np.nan], 37: [5., 9., 13.]}.get(i, [np.nan] * 3)
            cols[f"first{i}"] = cols[f"last{i}"] = tick
        self.events = pl.DataFrame(cols)
        self.values = pl.DataFrame({"Id": [1, 2, 3], "Response": [0, 1, 0],
                                    "L3_S30_F1": [1., 3., 8.], "L3_S37_F3": [9., 4., 7.],
                                    "L3_S29_F2": [1., 2., 3.]})

    def test_post_trigger_edits(self):
        a = snapshot(self.events, self.values, "line")
        events = self.events.with_columns(pl.lit(20.).alias("first29"),
                                          pl.lit(200.).alias("last37"))
        values = self.values.with_columns(pl.lit(77.).alias("L3_S29_F2"),
                                          pl.lit(99.).alias("L3_S37_F3"),
                                          (1 - pl.col("Response")).alias("Response"))
        b = snapshot(events, values, "line")
        self.assertTrue(a.equals(b))
        self.assertTrue(a.head(1).equals(snapshot(events.head(1), values.head(1), "line")))
        self.assertTrue(np.isnan(a["elapsed"][2]))
        self.assertNotIn("Response", a.columns)
        self.assertNotIn("Id", a.columns)
        self.assertNotIn("L3_S37_F3", a.columns)

    def test_history_excludes_present_and_future(self):
        flow = throughput(self.events, np.array([5., 6., 9., 10.]))
        self.assertEqual(flow["past_exits_5"].to_list(), [0., 1., 1., 2.])

    def test_boundaries(self):
        x = np.arange(11, dtype=float)
        group, cuts = partition(x, x + 1)
        self.assertEqual(cuts, [6, 8])
        self.assertEqual(group.tolist(), [0, 0, 0, 0, 0, -1, 1, -1, 2, 2, 2])

    def test_nested_balanced_sample(self):
        y = np.array([0, 1, 0, 0, 1, 1])
        mask = sample_mask(np.arange(6) < 5, y, 2026)
        self.assertEqual(mask.sum(), 4)
        self.assertEqual(y[mask].sum(), 2)
        self.assertFalse(mask[-1])

    def test_equal_scores_not_split(self):
        y = np.array([1, 0, 0, 0])
        z = np.array([.4, .4, .3, .2])
        self.assertEqual(choose(y, z, False)["precision"], .5)
        self.assertEqual(choose(y, z, True)["precision"], .75)


if __name__ == "__main__":
    unittest.main()
