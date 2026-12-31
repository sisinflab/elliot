import math

import pandas as pd
import pytest

from elliot.dataset.dataset import DataSet
from elliot.evaluation import Evaluator
from elliot.evaluation.metrics import (
    EvalContext, SystemMetric, UserMetric, canonical_metric_name, is_minimized
)
from elliot.evaluation.popularity_utils import Popularity
from elliot.evaluation.protocol import CollectedRecs
from elliot.evaluation.relevance import Relevance
from elliot.namespace import EvaluationConfig
from elliot.utils.registry import metric_registry
from tests.evaluation import params_metrics_fail as p

# A fold of 3 users and 6 items (ids as integers, as SRecall's features need):
# users 1 and 2 have relevant test items, user 3 none
train = pd.DataFrame(
    [(1, 1, 5.0), (1, 2, 3.0), (2, 2, 4.0), (2, 3, 2.0), (3, 1, 1.0), (3, 4, 5.0), (3, 5, 4.0), (3, 6, 3.0)],
    columns=["userId", "itemId", "rating"]
).assign(timestamp=0)
test = pd.DataFrame([(1, 3, 4.0), (1, 4, 2.0), (2, 1, 5.0)], columns=["userId", "itemId", "rating"]).assign(timestamp=0)
ground_truth = {1: {3: 4.0, 4: 2.0}, 2: {1: 5.0}}
recommendations = {
    1: [(3, 0.9), (5, 0.8), (4, 0.7), (6, 0.1)],
    2: [(4, 0.9), (1, 0.5), (5, 0.4), (6, 0.2)],
    3: [(2, 0.9), (3, 0.3)],
}


def get_context(cutoff=2):
    dataset = DataSet(train, test)
    num_users, num_items = dataset.train_set.dims
    return EvalContext(
        cutoff=cutoff,
        relevance=Relevance(ground_truth, 1),
        popularity=Popularity(dataset),
        train_data=dataset.train_set,
        num_users=num_users,
        num_items=num_items
    )


def metric_params(name, folder):
    """The parameters every metric of the registry needs, with clustering and feature
    files written to `folder`."""
    users, items = folder / "users.tsv", folder / "items.tsv"
    pd.DataFrame({"id": [1, 2, 3], "c": [0, 1, 0]}).to_csv(users, sep="\t", header=False, index=False)
    pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "c": [0, 1, 0, 1, 0, 1]}).to_csv(items, sep="\t", header=False, index=False)
    features = folder / "features.tsv"
    features.write_text("".join(f"{item}\t{item % 2}\n" for item in range(1, 7)))
    params = {
        "SRecall": {"feature_data": str(features)},
        "UserMADrating": {"clustering_file": str(users)},
        "UserMADranking": {"clustering_file": str(users)},
        "ItemMADrating": {"clustering_file": str(items)},
        "ItemMADranking": {"clustering_file": str(items)},
        "REO": {"clustering_file": str(items)},
        "RSP": {"clustering_file": str(items)},
    }
    if name.startswith("BiasDisparity"):
        return {"user_clustering_file": str(users), "item_clustering_file": str(items)}
    return params.get(name, {})


class _Hits(UserMetric):
    """Hits in the top-k, a user metric written by a user."""

    def user_value(self, user, user_recs, context):
        relevant = context.relevance.binary_relevance
        return float(sum(relevant.get_rel(user, item) for item, _ in user_recs[:context.cutoff]))


class _Recommended(SystemMetric):
    """Distinct items recommended at any cutoff, counting its own computations."""

    uses_cutoff = False
    higher_is_better = False
    factor: float = 1.0

    def __init__(self, **params):
        super().__init__(**params)
        self.calls = 0

    def eval(self, recommendations, context):
        self.calls += 1
        return self.factor * len({item for recs in recommendations.values() for item, _ in recs})


class TestMetrics:

    @pytest.mark.parametrize("name", metric_registry.all())
    def test_every_metric(self, name, tmp_path):
        metric = metric_registry.get(name, **metric_params(name, tmp_path))
        context = get_context()

        values = metric.compute(recommendations, context)

        # Floats by name, the same when the metric is computed again (no state is kept)
        assert values and all(isinstance(value, float) for value in values.values())
        assert metric.compute(recommendations, context).keys() == values.keys()
        if isinstance(metric, UserMetric):
            assert values == {metric.name: metric.aggregate(metric.user_values(recommendations, context),
                                                            recommendations, context)}

    @pytest.mark.parametrize("name,cutoff,expected", [
        # User 1: 1 hit of 2 relevant at 2, 2 at 3; user 2: 1 hit of 1 at 2
        ("Precision", 2, (0.5 + 0.5) / 2),
        ("Recall", 2, (0.5 + 1.0) / 2),
        ("Recall", 3, (1.0 + 1.0) / 2),
        ("HR", 2, 1.0),
        ("MRR", 2, (1.0 + 0.5) / 2),
        ("ItemCoverage", 2, 5.0),
        ("UserCoverage", 2, 3.0),
    ])
    def test_values(self, name, cutoff, expected):
        values = metric_registry.get(name).compute(recommendations, get_context(cutoff))

        assert values[name] == pytest.approx(expected)

    def test_user_metric(self):
        metric, context = _Hits(), get_context()

        # Users with relevant items only, their mean the value
        assert metric.user_values(recommendations, context) == {1: 1.0, 2: 1.0}
        assert metric.eval(recommendations, context) == 1.0
        assert math.isnan(metric.aggregate({}, recommendations, context))

    def test_params(self):
        metric = metric_registry.get("DSC", beta=2)

        assert (metric.beta, metric.metric_0, metric.metric_1) == (2.0, "Precision", "Recall")
        assert _Recommended(factor=3).factor == 3.0

    def test_extended_f1_is_f1(self):
        context = get_context()
        f1 = metric_registry.get("F1")
        extended = metric_registry.get("ExtendedF1")

        assert extended.user_values(recommendations, context) == pytest.approx(f1.user_values(recommendations, context))

    @pytest.mark.parametrize("name,minimized", [("nDCG", False), ("rmse", True), ("ARP", True)])
    def test_direction(self, name, minimized):
        assert is_minimized(name) == minimized

    def test_canonical_name(self):
        assert canonical_metric_name("ndcg") == "nDCG"
        assert EvaluationConfig(metrics=["recall", {"metric": "dsc", "beta": 2}]).metrics[1].metric == "DSC"

    def test_cutoff_free_computed_once(self):
        metric = _Recommended()
        evaluator = Evaluator(cutoffs=[1, 2, 3])
        evaluator._metrics = [metric]

        results = evaluator.compute(CollectedRecs(recs=recommendations, ground_truth=ground_truth), DataSet(train, test))

        assert metric.calls == 1
        assert [results[k]["test_results"]["_Recommended"] for k in (1, 2, 3)] == [6.0] * 3


class TestMetricsFailures:

    @pytest.mark.parametrize("name,params", p["invalid_params"])
    def test_invalid_params(self, name, params):
        with pytest.raises(ValueError, match=name):
            metric_registry.get(name, **params)

    @pytest.mark.parametrize("metric", p["invalid_metrics"])
    def test_invalid_metrics(self, metric):
        with pytest.raises(ValueError, match="Missing"):
            Evaluator(metrics=[metric])

    @pytest.mark.parametrize("field", ["simple_metrics", "complex_metrics"])
    def test_old_metric_lists(self, field):
        with pytest.raises(ValueError, match="evaluation.metrics"):
            EvaluationConfig(**{field: ["nDCG"]})
