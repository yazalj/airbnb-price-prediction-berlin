import unittest

import numpy as np
import pandas as pd

from evaluate import CATEGORIES, evaluate, fit, splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"beds": [1., 2., np.nan, 3., 4., 5., 1000., 5000.],
                               **{name: ["a"] * 6 + ["tail", "unseen"] for name in CATEGORIES}})
        self.y = pd.Series([50., 70., 80., 90., 100., 110., 500., 10000.])

    def test_training_statistics_only(self):
        cutoff, model = fit(self.X.iloc[:7], self.y.iloc[:7], trees=3)
        self.assertAlmostEqual(cutoff, self.y.iloc[:7].quantile(.99))
        transforms = model[0].named_transformers_
        self.assertEqual(transforms["numeric"].statistics_[0], 3.)
        for cats in transforms["category"].categories_:
            self.assertEqual(list(cats), ["a"])
        self.assertTrue(np.isfinite(model.predict(self.X.iloc[[7]])).all())

    def test_held_out_prices_do_not_affect_fit(self):
        def run():
            return evaluate(self.X, self.y, [0, 1, 2, 3, 5, 6], [4, 7], trees=3)
        first = run()
        self.y.iloc[7] += 20000.
        second = run()
        self.assertEqual(first["test_n"], 2)
        self.assertEqual(first["typical_n"], 1)
        self.assertEqual(first["cutoff_eur"], second["cutoff_eur"])
        self.assertEqual(first["typical_mae"], second["typical_mae"])
        self.assertAlmostEqual(second["mae"] - first["mae"], 10000.)

    def test_host_separation_and_coverage(self):
        hosts = pd.Series(np.repeat(np.arange(20), 4))
        runs = list(splits(hosts))
        self.assertEqual(len(runs), 10)
        for design, _, train, test in runs:
            self.assertEqual(sorted(np.r_[train, test]), list(range(len(hosts))))
            if design == "host":
                self.assertTrue(set(hosts.iloc[train]).isdisjoint(hosts.iloc[test]))


if __name__ == "__main__":
    unittest.main()

