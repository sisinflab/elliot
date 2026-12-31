"""
This is the implementation of the Bias Disparity - Bias Source metric.
It counts the training items of every item category for every user group.
"""

from typing import Optional

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness import category_bias, read_clustering
from elliot.utils.registry import metric_registry


@metric_registry.register()
class BiasDisparityBS(SystemMetric):
    r"""
    Bias Disparity - Bias Source

    This class represents the implementation of the Bias Disparity - Bias Source recommendation metric.

    For further details, please refer to the `paper <https://arxiv.org/pdf/1811.01461>`_

    .. math::
        \mathrm {B_{S}(G, C)}=\frac{P R_{S}(G, C)}{P(C)}

    It gives a value per user group and item category (1 is no bias), named
    `BiasDisparityBS_users:<user_clustering_name>-<group>_items:<item_clustering_name>-<category>`.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: BiasDisparityBS
            user_clustering_name: Happiness
            user_clustering_file: ../data/movielens_1m/u_happy.tsv
            item_clustering_name: ItemPopularity
            item_clustering_file: ../data/movielens_1m/i_pop.tsv
    """

    # Computed on the training data: the same at every cutoff
    uses_cutoff = False

    user_clustering_name: str = ""
    user_clustering_file: Optional[str] = None
    item_clustering_name: str = ""
    item_clustering_file: Optional[str] = None

    def __init__(self, **params):
        super().__init__(**params)
        self._item_n_clusters, self._item_clustering = read_clustering(self.item_clustering_file)
        self._user_n_clusters, self._user_clustering = read_clustering(self.user_clustering_file)

    @property
    def name(self):
        return f"BiasDisparityBS_users:{self.user_clustering_name}_items:{self.item_clustering_name}"

    def bias(self, context) -> np.ndarray:
        """The bias of the training data, by user group and item category."""
        category_sum = np.zeros((self._user_n_clusters, self._item_n_clusters))
        total_sum = np.zeros(self._user_n_clusters)
        for user, user_train in context.train_data.get_dict().items():
            user_group = self._user_clustering.get(user, None if self._user_clustering else 0)
            if user_group is None:
                continue
            for item in user_train:
                item_category = self._item_clustering.get(item, None if self._item_clustering else 0)
                if item_category is not None:
                    category_sum[user_group, item_category] += 1
                    total_sum[user_group] += 1
        return category_bias(category_sum, total_sum, self._item_clustering, self._item_n_clusters)

    def eval(self, recommendations, context):
        raise NotImplementedError("BiasDisparityBS gives a value per user group and item category: use `compute`.")

    def compute(self, recommendations, context):
        BS = self.bias(context)
        return {
            f"BiasDisparityBS_users:{self.user_clustering_name}-{u_group}"
            f"_items:{self.item_clustering_name}-{i_category}": float(BS[u_group, i_category])
            for u_group in range(self._user_n_clusters)
            for i_category in range(self._item_n_clusters)
        }
