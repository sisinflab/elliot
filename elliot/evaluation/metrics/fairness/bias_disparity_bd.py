"""
This is the implementation of the Bias Disparity metric.
It compares the bias of the recommendations with the bias of the training data.
"""

from typing import Optional

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.evaluation.metrics.fairness.bias_disparity_br import BiasDisparityBR
from elliot.evaluation.metrics.fairness.bias_disparity_bs import BiasDisparityBS
from elliot.utils.registry import metric_registry


@metric_registry.register()
class BiasDisparityBD(SystemMetric):
    r"""
    Bias Disparity - Standard

    This class represents the implementation of the Bias Disparity recommendation metric.

    For further details, please refer to the `paper <https://arxiv.org/pdf/1811.01461>`_

    .. math::
        \mathrm {BD(G, C)}=\frac{B_{R}(G, C)-B_{S}(G, C)}{B_{S}(G, C)}

    It gives a value per user group and item category (0 is no disparity), named
    `BiasDisparityBD_users:<user_clustering_name>-<group>_items:<item_clustering_name>-<category>`.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: BiasDisparityBD
            user_clustering_name: Happiness
            user_clustering_file: ../data/movielens_1m/u_happy.tsv
            item_clustering_name: ItemPopularity
            item_clustering_file: ../data/movielens_1m/i_pop.tsv
    """

    user_clustering_name: str = ""
    user_clustering_file: Optional[str] = None
    item_clustering_name: str = ""
    item_clustering_file: Optional[str] = None

    def __init__(self, **params):
        super().__init__(**params)
        clusterings = dict(
            user_clustering_name=self.user_clustering_name,
            user_clustering_file=self.user_clustering_file,
            item_clustering_name=self.item_clustering_name,
            item_clustering_file=self.item_clustering_file
        )
        self._recommendation_bias = BiasDisparityBR(**clusterings)
        self._source_bias = BiasDisparityBS(**clusterings)

    @property
    def name(self):
        return f"BiasDisparityBD_users:{self.user_clustering_name}_items:{self.item_clustering_name}"

    def eval(self, recommendations, context):
        raise NotImplementedError("BiasDisparityBD gives a value per user group and item category: use `compute`.")

    def compute(self, recommendations, context):
        BR = self._recommendation_bias.bias(recommendations, context)
        BS = self._source_bias.bias(context)
        BD = (BR - BS) / BS
        user_groups, item_categories = BD.shape
        return {
            f"BiasDisparityBD_users:{self.user_clustering_name}-{u_group}"
            f"_items:{self.item_clustering_name}-{i_category}": float(BD[u_group, i_category])
            for u_group in range(user_groups)
            for i_category in range(item_categories)
        }
