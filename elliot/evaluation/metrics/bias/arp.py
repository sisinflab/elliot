"""
This is the implementation of the Average Recommendation Popularity metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ARP(UserMetric):
    r"""
    Average Recommendation Popularity

    This class represents the implementation of the Average Recommendation Popularity recommendation metric.

    For further details, please refer to the `paper <https://arxiv.org/abs/1205.6700>`_

    .. math::
        \mathrm {ARP}=\frac{1}{\left|U_{t}\right|} \sum_{u \in U_{t}} \frac{\sum_{i \in L_{u}} \phi(i)}{\left|L_{u}\right|}

    :math:`U_{t}` is the number of users in the test set.

    :math:`L_{u}` is the recommended list of items for user u.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [ARP]
    """

    # A popularity bias: the less popular the recommendations, the better
    higher_is_better = False

    def user_values(self, recommendations, context):
        # Every user with recommendations, relevant items or not
        return {user: self.user_value(user, user_recs, context) for user, user_recs in recommendations.items()}

    def user_value(self, user, user_recs, context):
        top_k = user_recs[:context.cutoff]
        pop_items = context.popularity.get_pop_items()
        return sum(pop_items[item] for item, _ in top_k) / len(top_k)
