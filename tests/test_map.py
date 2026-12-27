import unittest
from types import SimpleNamespace

from elliot.evaluation.metrics import MAP
from elliot.evaluation.relevance import Relevance


class TestMAP(unittest.TestCase):
    def test_only_relevant_ranks_contribute_precision(self):
        evaluation = SimpleNamespace(cutoff=3, relevance=Relevance({1: {10: 1}, 2: {20: 1, 30: 1}}, 1))
        recommendations = {
            1: [(10, 3), (20, 2), (30, 1)],
            2: [(20, 3), (10, 2), (30, 1)],
        }
        metric = MAP(recommendations, None, None, evaluation)

        scores = metric.eval_user_metric()
        self.assertEqual(scores[1], 1.0)
        self.assertAlmostEqual(scores[2], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(metric.eval(), (1 + 5 / 6) / 2)

    def test_cutoff_limits_hits_and_normalization(self):
        evaluation = SimpleNamespace(cutoff=2, relevance=Relevance({1: {10: 1, 20: 1, 30: 1}}, 1))
        metric = MAP({1: [(10, 3), (40, 2), (20, 1)]}, None, None, evaluation)

        self.assertEqual(metric.eval(), 0.5)

    def test_repeated_recommendations_only_count_once(self):
        evaluation = SimpleNamespace(cutoff=3, relevance=Relevance({1: {10: 1, 20: 1}}, 1))
        metric = MAP({1: [(10, 3), (10, 2), (20, 1)]}, None, None, evaluation)

        self.assertAlmostEqual(metric.eval(), (1 + 2 / 3) / 2)
