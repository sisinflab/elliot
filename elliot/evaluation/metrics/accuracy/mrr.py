"""
This is the implementation of the Mean Reciprocal Rank metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class MRR(UserMetric):
    r"""
    Mean Reciprocal Rank

    This class represents the implementation of the Mean Reciprocal Rank recommendation metric.
    Passing 'MRR' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `link <https://en.wikipedia.org/wiki/Mean_reciprocal_rank>`_

    .. math::
        \mathrm {MRR} = \frac{1}{|{U}|} \sum_{i=1}^{|{U}|} \frac{1}{rank_i}
    :math:`U` is the number of users, :math:`rank_i` is the rank of the first item in the recommendation list
    in the test set results for user :math:`i`.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [MRR]
    """

    def user_value(self, user, user_recs, context):
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        for rank, (item, _) in enumerate(user_recs[:context.cutoff]):
            if item in relevant:
                return 1 / (rank + 1)
        return 0
