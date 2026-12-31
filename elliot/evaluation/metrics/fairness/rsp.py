"""
This is the implementation of the Ranking-based Statistical Parity (RSP) metric.
It compares, across item groups, the probability of an item to be ranked in the top-k.
"""

from typing import Optional

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness import read_item_groups
from elliot.utils.registry import metric_registry


@metric_registry.register()
class RSP(SystemMetric):
    r"""
    Ranking-based Statistical Parity

    This class represents the implementation of the Ranking-based Statistical Parity (RSP) recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3397271.3401177>`_

    .. math::
        \mathrm {RSP}=\frac{{std}(P(R @ k \mid g=g_{1}), \ldots, P(R @ k \mid g=g_{A}))}
        {{mean}(P(R @ k \mid g=g_{1}), \ldots, P(R @ k \mid g=g_{A}))}

    :math:`P(R @ k \mid g=g_{A})) = \frac{\sum_{u=1}^{N} \sum_{i=1}^{k} G_{g_{a}}(R_{u, i})}
    {\sum_{u=1}^{N} \sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i)}`

    :math:`\sum_{i=1}^{k} G_{g_{a}}(R_{u, i})` calculates how many un-interacted items
    from group `{g_a}` are ranked in top-𝑘 for user u.

    :math:`\sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i)`
    calculates how many un-interacted items belong to group `{g_a}` for u

    It gives RSP (`RSP_items:<clustering_name>`) and the probability of every group
    (`RSP-ProbToBeRanked_items:<clustering_name>-<group>`).

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: RSP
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
        return f"RSP_items:{self.clustering_name}"

    def eval(self, recommendations, context):
        return self.compute(recommendations, context)[self.name]

    def compute(self, recommendations, context):
        train_sets = {user: set(user_train) for user, user_train in context.train_data.get_dict().items()}
        num, den = np.zeros(self._n_groups), np.zeros(self._n_groups)
        for user, user_recs in recommendations.items():
            user_train = train_sets.get(user, set())
            recommended = {item for item, _ in user_recs[:context.cutoff]}
            for group, group_items in self._item_groups.items():
                num[group] += len(recommended & group_items)
                den[group] += len(group_items - user_train)

        PR = num / den
        results = {
            f"RSP-ProbToBeRanked_items:{self.clustering_name}-{group}": float(PR[group])
            for group in range(self._n_groups)
        }
        results[self.name] = float(np.std(PR) / np.mean(PR))
        return results
