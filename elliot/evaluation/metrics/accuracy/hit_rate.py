"""
This is the implementation of the Hit Rate metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class HR(UserMetric):
    r"""
    Hit Rate

    This class represents the implementation of the Hit Rate recommendation metric.
    Passing 'HR' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `link <https://medium.com/@rishabhbhatia315/recommendation-system-evaluation-metrics-3f6739288870>`_

    .. math::
        \mathrm {HR@K} =\frac{Number \space of \space Hits @K}{|GT|}

    :math:`HR` is the number of users with a positive sample in the recommendation list.

    :math:`GT` is the total number of samples in the test set.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [HR]
    """

    def user_value(self, user, user_recs, context):
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        return 1 if any(item in relevant for item, _ in user_recs[:context.cutoff]) else 0
