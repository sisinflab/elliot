import unittest
from types import SimpleNamespace

import pandas as pd

from elliot.splitter.base_splitter import Splitter


class TemporalHoldoutTest(unittest.TestCase):
    def test_latest_interactions_per_user(self):
        data = pd.DataFrame({
            "userId": ["a", "b", "a", "b", "a"],
            "itemId": [1, 2, 3, 4, 5],
            "timestamp": [30, 10, 20, 40, 10],
        })
        for options in ({"test_ratio": 0.5}, {"leave_n_out": 1}):
            with self.subTest(options=options):
                strategy = SimpleNamespace(strategy="temporal_hold_out", **options)
                config = SimpleNamespace(test_splitting=strategy)
                (train, test), = Splitter(data, config).process_splitting()
                expected = [1, 3, 4] if "test_ratio" in options else [1, 4]
                self.assertEqual(test["itemId"].tolist(), expected)
                self.assertEqual(train["itemId"].tolist(), [i for i in range(1, 6) if i not in expected])
