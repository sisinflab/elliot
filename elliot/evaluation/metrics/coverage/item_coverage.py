"""
This is the implementation of the Item Coverage metric.
It directly proceeds from a system-wise computation, and it considers all the users at the same time.
"""

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ItemCoverage(SystemMetric):
    r"""
    Item Coverage

    This class represents the implementation of the Item Coverage recommendation metric.

    For further details, please refer to the `book <https://link.springer.com/10.1007/978-1-4939-7131-2_110158>`_

    Note:
         The simplest measure of catalog coverage is the percentage of all items that can ever be recommended.
         This measure can be computed in many cases directly given the algorithm and the input data set.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [ItemCoverage]
    """

    def eval(self, recommendations, context):
        """The number of distinct items recommended in the top-k lists."""
        return len({item for user_recs in recommendations.values() for item, _ in user_recs[:context.cutoff]})
