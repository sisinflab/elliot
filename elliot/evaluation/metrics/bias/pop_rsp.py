"""
This is the implementation of the Popularity-based Ranking-based Statistical Parity (RSP) metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class PopRSP(SystemMetric):
    r"""
    Popularity-based Ranking-based Statistical Parity

    This class represents the implementation of the Popularity-based Ranking-based Statistical Parity (RSP) recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3397271.3401177>`_

     .. math::
        \mathrm {RSP}=\frac{{std}\left(P\left(R @ k \mid g=g_{1}\right), \ldots, P\left(R @ k \mid g=g_{A}\right)\right)}
        {{mean}\left(P\left(R @ k \mid g=g_{1}\right), \ldots, P\left(R @ k \mid g=g_{A}\right)\right)}

    :math `P(R @ k \mid g=g_{A})) = \frac{\sum_{u=1}^{N} \sum_{i=1}^{k} G_{g_{a}}(R_{u, i})}
    {\sum_{u=1}^{N} \sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i)}`

    :math:`\sum_{i=1}^{k} G_{g_{a}}\left(R_{u, i}\right)` calculates how many un-interacted items
    from group `{g_a}` are ranked in top-𝑘 for user u.

    :math:`\sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i)`
    calculates how many un-interacted items belong to group `{g_a}` for u

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [PopRSP]
    """

    # Disparity between the item groups: the lower, the fairer
    higher_is_better = False

    def eval(self, recommendations, context):
        popularity = context.popularity
        short_head, long_tail = set(popularity.get_short_head()), set(popularity.get_long_tail())
        train_sets = {user: set(user_train) for user, user_train in context.train_data.get_dict().items()}

        num, den = [], []
        for user, user_recs in recommendations.items():
            user_train = train_sets.get(user, set())
            recommended_items = {item for item, _ in user_recs[:context.cutoff]}
            num.append([len(recommended_items & short_head), len(recommended_items & long_tail)])
            den.append([len(short_head - user_train), len(long_tail - user_train)])
        pr = np.sum(np.array(num), axis=0) / np.sum(np.array(den), axis=0)
        return np.std(pr) / np.mean(pr)
