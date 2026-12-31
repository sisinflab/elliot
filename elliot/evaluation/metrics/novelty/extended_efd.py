"""
This is the implementation of the Expected Free Discovery metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from typing import Literal

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ExtendedEFD(UserMetric):
    r"""
    Extended EFD

    This class represents the implementation of the Extended Expected Free Discovery recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/pdf/10.1145/2043932.2043955>`_

    `relevance` is the relevance of the recommended items: `binary` (default) or
    `discounted` (graded by rating).

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: ExtendedEFD
            relevance: discounted
    """

    relevance: Literal["binary", "discounted"] = "binary"

    def _relevance(self, context):
        if self.relevance == "discounted":
            return context.relevance.discounted_relevance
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
