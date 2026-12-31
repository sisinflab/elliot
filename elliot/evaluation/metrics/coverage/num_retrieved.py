"""
This is the implementation of the NumRetrieved metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class NumRetrieved(UserMetric):
    r"""
    Number of Recommendations Retrieved

    This class represents the implementation of the Number of Recommendations Retrieved recommendation metric.

    For further details, please refer to the `link <https://github.com/RankSys/RankSys/blob/master/RankSys-metrics/src/main/java/es/uam/eps/ir/ranksys/metrics/basic/NumRetrieved.java>`_

    .. code:: yaml

        metrics: [NumRetrieved]
    """

    def user_value(self, user, user_recs, context):
        return len(user_recs[:context.cutoff])
