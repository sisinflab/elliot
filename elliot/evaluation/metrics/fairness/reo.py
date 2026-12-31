"""
This is the implementation of the Ranking-based Equal Opportunity (REO) metric.
It compares, across item groups, the probability of a relevant item to be ranked in the top-k.
"""

from typing import Optional

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness import read_item_groups
from elliot.utils.registry import metric_registry


@metric_registry.register()
class REO(SystemMetric):
    r"""
    Ranking-based Equal Opportunity

    This class represents the implementation of the Ranking-based Equal Opportunity (REO) recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3397271.3401177>`_

    .. math::
        \mathrm {REO}=\frac{{std}\left(P\left(R @ k \mid g=g_{1}, y=1\right) \ldots P\left(R(a) k=g_{A}, y=1\right)\right)}
        {{mean}\left(P\left(R @ k \mid g=g_{1}, y=1\right) \ldots P\left(R @ k \mid g=g_{A}, y=1\right)\right)}

    :math:`P\left(R @ k \mid g=g_{a}, y=1\right) = \frac{\sum_{u=1}^{N} \sum_{i=1}^{k} G_{g_{a}}\left(R_{u, i}\right) Y\left(u, R_{u, i}\right)}
    {\sum_{u=1}^{N} \sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i) Y(u, i)}`

    :math:`Y\left(u, R_{u, i}\right)` identifies the ground-truth label of a user-item pair `\left(u, R_{u, i}\right)`,
    if item `R_{u, i}` is liked by user 𝑢, returns 1, otherwise 0

    :math:`\sum_{i=1}^{k} G_{g_{a}}\left(R_{u, i}\right) Y\left(u, R_{u, i}\right)`
    counts how many items in test set from group `{g_a}` are ranked in top-𝑘 for user u

    :math:`\sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i) Y(u, i)`
    counts the total number of items from group `{g_a}` 𝑎 in test set for user u

    It gives REO (`REO_items:<clustering_name>`) and the probability of every group
    (`REO-ProbToBeRanked_items:<clustering_name>-<group>`).

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: REO
            clustering_name: ItemPopularity
            clustering_file: ../data/movielens_1m/i_pop.tsv
    """

    # A disparity between the item groups: 0 is no disparity
    higher_is_better = False

    clustering_name: str = ""
    clustering_file: Optional[str] = None

    def __init__(self, **params):
        super().__init__(**params)
        self._n_groups, self._item_groups = read_item_groups(self.clustering_file)

    @property
    def name(self):
        return f"REO_items:{self.clustering_name}"

    def eval(self, recommendations, context):
        return self.compute(recommendations, context)[self.name]

    def compute(self, recommendations, context):
        relevance = context.relevance.binary_relevance
        train_sets = {user: set(user_train) for user, user_train in context.train_data.get_dict().items()}
        num, den = np.zeros(self._n_groups), np.zeros(self._n_groups)
        for user, user_recs in recommendations.items():
            user_relevant_items = set(relevance.get_user_rel(user))
            if not user_relevant_items:
                continue
            user_train = train_sets.get(user, set())
            recommended = {item for item, _ in user_recs[:context.cutoff] if item in user_relevant_items}
            for group, group_items in self._item_groups.items():
                num[group] += len(recommended & group_items)
                den[group] += len((group_items & user_relevant_items) - user_train)

        PR = num / den
        results = {
            f"REO-ProbToBeRanked_items:{self.clustering_name}-{group}": float(PR[group])
            for group in range(self._n_groups)
        }
        results[self.name] = float(np.std(PR) / np.mean(PR))
        return results
