import pytest
from types import SimpleNamespace

from elliot.evaluation.evaluator import Evaluator
from elliot.evaluation.metrics import Precision
from elliot.evaluation.protocol import CollectedRecs
from elliot.namespace import EvaluationConfig
from elliot.utils.logging import get_logger


def build_evaluator():
    """An evaluator of Precision@2 on a fold already evaluated: its state is not rebuilt."""
    evaluator = Evaluator.__new__(Evaluator)
    evaluator._user_results = True
    evaluator._accelerate = False
    evaluator._metrics = [Precision()]
    evaluator._rel_threshold = 1
    evaluator._k = [2]
    evaluator._data = SimpleNamespace(train_set=SimpleNamespace(dims=(2, 3)))
    evaluator._pop = None
    evaluator.logger = get_logger("Evaluator")
    return evaluator


class _VariantModel:
    """A model with a variant, `Half`, scoring at half the model."""

    def __init__(self):
        self.scale = 1.0

    def eval_variants(self):
        return ["Half"]

    def set_eval_variant(self, name):
        self.scale = 0.5 if name is not None else 1.0


def score_as_scale(model, dataset, label="test", **kwargs):
    """`Evaluator.score` of a model whose nDCG@10 is its scale."""
    return None, {10: {f"{label}_results": {"nDCG": model.scale}}}


class TestEvaluator:

    @pytest.mark.parametrize("kwargs,metric,cutoffs,top_k", [
        ({}, "nDCG@10", [10], 10),
        ({"top_k": 20}, "nDCG@20", [20], 20),
        ({"metrics": ["HR", "nDCG"], "cutoffs": [5, 10]}, "HR@5", [5, 10], 10),
        ({"cutoffs": [5], "top_k": 50}, "nDCG@5", [5], 50),
        ({"evaluation_config": {"metrics": ["Recall"], "cutoffs": [3]}}, "Recall@3", [3], 3),
        ({"evaluation_config": {"cutoffs": [3], "top_k": 30}}, "nDCG@3", [3], 30),
        # Keywords update the given settings
        ({"evaluation_config": EvaluationConfig(metrics=["Recall"], cutoffs=[3]), "cutoffs": [7]}, "Recall@7", [7], 7),
    ])
    def test_settings(self, kwargs, metric, cutoffs, top_k):
        evaluator = Evaluator(**kwargs)

        assert evaluator.default_metric == metric
        assert evaluator.cutoffs == cutoffs
        assert evaluator._top_k == top_k

    @pytest.mark.parametrize("test", ["paired_ttest", "wilcoxon_test"])
    def test_significance_tests_keep_user_values(self, test):
        evaluator = Evaluator(**{test: True})

        assert getattr(evaluator.evaluation_config, test) is True
        assert evaluator._user_results

    def test_settings_as_keywords(self):
        evaluator = Evaluator(cutoffs=[4], relevance_threshold=2, metrics=["mrr"])

        assert evaluator.default_metric == "MRR@4"
        assert evaluator.evaluation_config.relevance_threshold == 2

    def test_score_variants(self):
        evaluator, model = Evaluator(), _VariantModel()
        evaluator.score = score_as_scale

        results = evaluator.score_variants(model, None, "val")

        # The results of every variant, the model scoring as itself again afterwards
        assert results == {"Half": {10: {"nDCG": 0.5}}}
        assert model.scale == 1.0


class TestEvalCollected:
    """`compute()` takes rows, ground truth and owners only from the collected recs."""

    recommendations = {
        "u1::0": [("i3", 0.9), ("i1", 0.5)],  # hit -> precision@2 = 0.5
        "u1::1": [("i1", 0.9), ("i2", 0.5)],  # miss -> precision@2 = 0.0
        "u2::0": [("i3", 0.9), ("i1", 0.5)],  # hit -> precision@2 = 0.5
    }
    ground_truth = {row: {"i3": 1.0} for row in recommendations}

    def test_multi_row_averages_rows_per_owner(self):
        evaluator = build_evaluator()
        collected = CollectedRecs(
            recs=self.recommendations,
            ground_truth=self.ground_truth,
            owner_map={"u1::0": "u1", "u1::1": "u1", "u2::0": "u2"}
        )

        result = evaluator.compute(collected, dataset=evaluator._data, label="test")[2]

        assert result["test_statistical_results"]["Precision"] == {
            "u1": pytest.approx(0.25), "u2": pytest.approx(0.5)
        }
        assert result["test_results"]["Precision"] == pytest.approx(0.375)

    def test_single_row_averages_rows_directly(self):
        evaluator = build_evaluator()
        collected = CollectedRecs(recs=self.recommendations, ground_truth=self.ground_truth)

        result = evaluator.compute(collected, dataset=evaluator._data, label="test")[2]

        # Without an owner map each row is its own user
        assert result["test_statistical_results"]["Precision"] == {
            "u1::0": pytest.approx(0.5), "u1::1": pytest.approx(0.0), "u2::0": pytest.approx(0.5)
        }
        assert result["test_results"]["Precision"] == pytest.approx(1 / 3)

    def test_empty_ground_truth_yields_no_results(self):
        evaluator = build_evaluator()
        collected = CollectedRecs(recs={}, ground_truth={})

        result = evaluator.compute(collected, dataset=evaluator._data, label="test")[2]

        assert result == {"test_results": None, "test_statistical_results": None}


class TestEvaluatorFailures:

    def test_settings_twice(self):
        with pytest.raises(ValueError):
            Evaluator(EvaluationConfig(), relevance_threshold=2)

    def test_cutoff_over_top_k(self):
        with pytest.raises(Exception, match="top_k"):
            Evaluator(cutoffs=[20], top_k=10)

    def test_variant_dropped_on_error(self):
        evaluator, model = Evaluator(), _VariantModel()
        evaluator.score = lambda *args, **kwargs: 1 / 0

        with pytest.raises(ZeroDivisionError):
            evaluator.score_variants(model, None)

        # The model scores as itself again
        assert model.scale == 1.0


if __name__ == "__main__":
    pytest.main()
