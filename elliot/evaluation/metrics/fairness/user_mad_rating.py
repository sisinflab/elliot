"""
This is the implementation of the User MAD rating metric.
It averages the predicted ratings of every user group and compares the groups.
"""

from typing import Optional

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness import mean_absolute_difference, read_clustering
from elliot.utils.registry import metric_registry


@metric_registry.register()
class UserMADrating(SystemMetric):
    r"""
    User MAD Rating-based

    This class represents the implementation of the User MAD rating recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3269206.3271795>`_

    .. math::
        \mathrm {MAD}={avg}_{i, j}({MAD}(R^{(i)}, R^{(j)}))

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: UserMADrating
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
        return f"UserMADrating_{self.clustering_name}"

    def eval(self, recommendations, context):
        relevance = context.relevance.binary_relevance
        sums, counts = np.zeros(self._n_clusters), np.zeros(self._n_clusters)
        for user, user_recs in recommendations.items():
            if not relevance.get_user_rel(user):
                continue
            cluster = self._user_clustering.get(user, None)
            if cluster is not None:
                # The average predicted rating of the user's top-k
                sums[cluster] += np.average([score for _, score in user_recs[:context.cutoff]])
                counts[cluster] += 1
        return mean_absolute_difference(sums, counts)
