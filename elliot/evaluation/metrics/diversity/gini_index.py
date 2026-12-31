"""
This is the implementation of the Gini Index metric.
It directly proceeds from a system-wise computation, and it considers all the users at the same time.
"""

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class GiniIndex(SystemMetric):
    r"""
    Gini Index

    This class represents the implementation of the Gini Index recommendation metric.

    For further details, please refer to the `book <https://link.springer.com/10.1007/978-1-4939-7131-2_110158>`_

    .. math::
        \mathrm {GiniIndex}=\frac{1}{n-1} \sum_{j=1}^{n}(2 j-n-1) p\left(i_{j}\right)

    :math:`i_{j}` is the list of items ordered according to increasing `p(i)`

    The value reported is :math:`1 - GiniIndex`: higher values mean recommendations spread
    more evenly over the catalog.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [GiniIndex]
    """

    def eval(self, recommendations, context):
        cutoff, num_items = context.cutoff, context.num_items
        item_count = {}
        free_norm = 0
        for user_recs in recommendations.values():
            free_norm += len(user_recs[:cutoff])
            for item, _ in user_recs[:cutoff]:
                item_count[item] = item_count.get(item, 0) + 1

        n_recommended_items = len(item_count)
        gini = sum(
            (2 * (j + (num_items - n_recommended_items) + 1) - num_items - 1) * (count / free_norm)
            for j, count in enumerate(sorted(item_count.values()))
        )
        gini /= (num_items - 1)
        return 1 - gini
