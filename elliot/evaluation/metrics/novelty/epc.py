"""
This is the implementation of the Expected Popularity Complement metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class EPC(UserMetric):
    r"""
    Expected Popularity Complement (EPC)

    This class represents the implementation of the Expected Popularity Complement recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/pdf/10.1145/2043932.2043955>`_

    Note:
         EPC can be read as the expected number of seen relevant recommended items not previously seen

    .. math::
       \mathrm{EPC}=C \sum_{i_{k} \in R} \operatorname{disc}(k) p\left(r e l \mid i_{k}, u\right)\left(1-p\left(\operatorname{seen} \mid t_{k}\right)\right)

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [EPC]
    """

    def _relevance(self, context):
        return context.relevance.binary_relevance

    def user_value(self, user, user_recs, context):
        relevance = self._relevance(context)
        item_novelty = context.popularity.item_novelty_epc

        novelty = 0
        norm = 0
        for rank, (item, _) in enumerate(user_recs[:context.cutoff]):
            discount = relevance.logarithmic_ranking_discount(rank)
            novelty += relevance.get_rel(user, item) * discount * item_novelty.get(item, 1)
            norm += discount

        return novelty / norm if norm > 0 else novelty
