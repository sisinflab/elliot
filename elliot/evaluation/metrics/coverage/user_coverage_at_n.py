"""
This is the implementation of the User Coverage metric.
It directly proceeds from a system-wise computation, and it considers all the users at the same time.
"""

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class UserCoverageAtN(SystemMetric):
    r"""
    User Coverage on Top-N rec. Lists

    This class represents the implementation of the User Coverage recommendation metric.

    For further details, please refer to the `book <https://link.springer.com/10.1007/978-1-4939-7131-2_110158>`_

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [UserCoverageAtN]
    """

    def eval(self, recommendations, context):
        """The number of users with at least `cutoff` recommendations."""
        return sum(1 for user_recs in recommendations.values() if len(user_recs) >= context.cutoff)
