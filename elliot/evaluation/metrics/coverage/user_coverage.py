"""
This is the implementation of the User Coverage metric.
It directly proceeds from a system-wise computation, and it considers all the users at the same time.
"""

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class UserCoverage(SystemMetric):
    r"""
    User Coverage

    This class represents the implementation of the User Coverage recommendation metric.

    For further details, please refer to the `book <https://link.springer.com/10.1007/978-1-4939-7131-2_110158>`_

    Note:
          The proportion of users or user interactions for which the system can recommend items. In many applications
          the recommender may not provide recommendations for some users due to, e.g. low confidence in the accuracy
          of predictions for that user.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [UserCoverage]
    """

    uses_cutoff = False

    def eval(self, recommendations, context):
        """The number of users with at least one recommendation."""
        return sum(1 for user_recs in recommendations.values() if len(user_recs) > 0)
