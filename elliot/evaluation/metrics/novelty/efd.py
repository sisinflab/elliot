"""
This is the implementation of the Expected Free Discovery metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class EFD(UserMetric):
    r"""
    Expected Free Discovery (EFD)

    This class represents the implementation of the Expected Free Discovery recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/pdf/10.1145/2043932.2043955>`_

    Note:
         EFD can be read as the expected ICF of seen recommended items

    .. math::
       \mathrm {EFD}=C \sum_{i_{k} \in R} {disc}(k) p({rel} \mid i_{k}, u)( -\log _{2} p(i \mid {seen}, \theta))

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [EFD]
    """

    def _relevance(self, context):
        return context.relevance.binary_relevance

    def user_value(self, user, user_recs, context):
        relevance = self._relevance(context)
        popularity = context.popularity
        item_novelty, max_novelty = popularity.item_novelty_efd, popularity.max_nov_efd

        novelty = 0
        norm = 0
        for rank, (item, _) in enumerate(user_recs[:context.cutoff]):
            discount = relevance.logarithmic_ranking_discount(rank)
            novelty += relevance.get_rel(user, item) * discount * item_novelty.get(item, max_novelty)
            norm += discount

        return novelty / norm if norm > 0 else novelty
