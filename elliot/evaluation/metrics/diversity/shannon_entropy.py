"""
This is the implementation of the Shannon Entropy metric.
It directly proceeds from a system-wise computation, and it considers all the users at the same time.
"""

import math

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ShannonEntropy(SystemMetric):
    r"""
    Shannon Entropy

    This class represents the implementation of the Shannon Entropy recommendation metric.

    For further details, please refer to the `book <https://link.springer.com/10.1007/978-1-4939-7131-2_110158>`_

    .. math::
        \mathrm {ShannonEntropy}=-\sum_{i=1}^{n} p(i) \log p(i)

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [ShannonEntropy]
    """

    def eval(self, recommendations, context):
        cutoff = context.cutoff
        item_count = {}
        item_weights = {}
        free_norm = 0
        for user_recs in recommendations.values():
            user_norm = len(user_recs[:cutoff])
            free_norm += user_norm
            for item, _ in user_recs[:cutoff]:
                item_count[item] = item_count.get(item, 0) + 1
                item_weights[item] = item_weights.get(item, 0) + (1 / user_norm)

        ln2 = math.log(2.0)
        return sum(
            weight * (-math.log(item_count[item] / free_norm) / ln2) for item, weight in item_weights.items()
        ) / len(recommendations)
