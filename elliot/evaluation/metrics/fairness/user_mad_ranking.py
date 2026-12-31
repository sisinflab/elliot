"""
This is the implementation of the User MAD ranking metric.
It averages the nDCG of every user group and compares the groups.
"""

from typing import Optional

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness import mean_absolute_difference, read_clustering
from elliot.utils.registry import metric_registry


@metric_registry.register()
class UserMADranking(SystemMetric):
    r"""
    User MAD Ranking-based

    This class represents the implementation of the User MAD ranking recommendation metric.

    For further details, please refer to the `paper <https://link.springer.com/article/10.1007/s11257-020-09285-1>`_

     .. math::
        \mathrm {MAD}={avg}_{i, j}({MAD}(R^{(i)}, R^{(j)}))

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: UserMADranking
            clustering_name: Happiness
            clustering_file: ../data/movielens_1m/u_happy.tsv
    """

    # A disparity between the user groups: 0 is no disparity
    higher_is_better = False

    clustering_name: str = ""
    clustering_file: Optional[str] = None

    def __init__(self, **params):
        super().__init__(**params)
        self._n_clusters, self._user_clustering = read_clustering(self.clustering_file)

    @property
    def name(self):
        return f"UserMADranking_{self.clustering_name}"

    @staticmethod
    def user_ndcg(relevance, user, user_recs, cutoff: int) -> float:
        """The nDCG of a user's top-k, with graded relevance."""
        gains = sorted(relevance.get_user_rel_gains(user).values(), reverse=True)
        idcg = sum(gains[r] * relevance.logarithmic_ranking_discount(r) for r in range(min(len(gains), cutoff)))
        dcg = sum(relevance.get_rel(user, item) * relevance.logarithmic_ranking_discount(r)
                  for r, (item, _) in enumerate(user_recs[:cutoff]))
        return dcg / idcg if dcg > 0 else 0

    def eval(self, recommendations, context):
        relevance = context.relevance.discounted_relevance
        sums, counts = np.zeros(self._n_clusters), np.zeros(self._n_clusters)
        for user, user_recs in recommendations.items():
            if not relevance.get_user_rel(user):
                continue
            cluster = self._user_clustering.get(user, None)
            if cluster is not None:
                sums[cluster] += self.user_ndcg(relevance, user, user_recs, context.cutoff)
                counts[cluster] += 1
        return mean_absolute_difference(sums, counts)
