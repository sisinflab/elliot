"""
This is the implementation of the Item MAD rating metric.
It averages the predicted ratings of every item group and compares the groups.
"""

from typing import Optional

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness import mean_absolute_difference, read_clustering
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ItemMADrating(SystemMetric):
    r"""
    Item MAD Rating-based

    This class represents the implementation of the Item MAD rating recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3269206.3271795>`_

    .. math::
        \mathrm {MAD}={avg}_{i, j}({MAD}(R^{(i)}, R^{(j)}))

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: ItemMADrating
            clustering_name: ItemPopularity
            clustering_file: ../data/movielens_1m/i_pop.tsv
    """

    # A disparity between the item groups: 0 is no disparity
    higher_is_better = False

    clustering_name: str = ""
    clustering_file: Optional[str] = None

    def __init__(self, **params):
        super().__init__(**params)
        self._n_clusters, self._item_clustering = read_clustering(self.clustering_file)

    @property
    def name(self):
        return f"ItemMADrating_{self.clustering_name}"

    def eval(self, recommendations, context):
        relevance = context.relevance.binary_relevance
        # Times every item is recommended, and its predicted ratings where relevant
        item_count, item_gain = {}, {}
        for user, user_recs in recommendations.items():
            user_relevant_items = relevance.get_user_rel(user)
            if not user_relevant_items:
                continue
            for item, score in user_recs[:context.cutoff]:
                item_count[item] = item_count.get(item, 0) + 1
                item_gain[item] = item_gain.get(item, 0) + (score if item in user_relevant_items else 0)

        sums, counts = np.zeros(self._n_clusters), np.zeros(self._n_clusters)
        for item, gain in item_gain.items():
            cluster = self._item_clustering.get(item, None)
            if cluster is not None:
                sums[cluster] += gain / item_count[item]
                counts[cluster] += 1
        return mean_absolute_difference(sums, counts)
