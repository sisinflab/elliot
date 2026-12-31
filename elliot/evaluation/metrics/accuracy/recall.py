"""
This is the implementation of the Recall metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class Recall(UserMetric):
    r"""
    Recall-measure

    This class represents the implementation of the Recall recommendation metric.

    For further details, please refer to the `link <https://en.wikipedia.org/wiki/Precision_and_recall#Recall>`_

    .. math::
        \mathrm {Recall@K} = \frac{|Rel_u\cap Rec_u|}{Rel_u}

    :math:`Rel_u` is the set of items relevant to user :math:`U`,

    :math:`Rec_u` is the top K items recommended to users.

    We obtain the result by calculating the average :math:`Recall@K` of each user.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [Recall]
    """

    def user_value(self, user, user_recs, context):
        relevance = context.relevance.binary_relevance
        hits = sum(relevance.get_rel(user, item) for item, _ in user_recs[:context.cutoff])
        return hits / len(relevance.get_user_rel(user))
