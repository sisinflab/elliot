"""
This is the implementation of the normalized Discounted Cumulative Gain metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class nDCG(UserMetric):
    r"""
    normalized Discounted Cumulative Gain

    This class represents the implementation of the nDCG recommendation metric.

    For further details, please refer to the `link <https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG>`_

    .. math::
        \begin{gather}
            \mathrm {DCG@K}=\sum_{i=1}^{K} \frac{2^{rel_i}-1}{\log_{2}{(i+1)}}\\
            \mathrm {IDCG@K}=\sum_{i=1}^{K}\frac{1}{\log_{2}{(i+1)}}\\
            \mathrm {NDCG_u@K}=\frac{DCG_u@K}{IDCG_u@K}\\
            \mathrm {NDCG@K}=\frac{\sum \nolimits_{u \in u^{te}NDCG_u@K}}{|u^{te}|}
        \end{gather}


    :math:`K` stands for recommending :math:`K` items.

    And the :math:`rel_i` is the relevance of the item in position :math:`i` in the recommendation list.

    :math:`2^{rel_i}` equals to 1 if the item hits otherwise 0.

    :math:`U^{te}` is for all users in the test set.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [nDCG]
    """

    def user_value(self, user, user_recs, context):
        cutoff = context.cutoff
        relevance = context.relevance.discounted_relevance
        # Ideal DCG: the gains of the relevant items, best first
        gains = sorted(relevance.get_user_rel_gains(user).values(), reverse=True)
        idcg = sum(gain * relevance.logarithmic_ranking_discount(rank) for rank, gain in enumerate(gains[:cutoff]))
        dcg = sum(
            relevance.get_rel(user, item) * relevance.logarithmic_ranking_discount(rank)
            for rank, (item, _) in enumerate(user_recs[:cutoff])
        )
        return dcg / idcg if dcg > 0 else 0
