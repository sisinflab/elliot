"""
This is the implementation of the Popularity-based Ranking-based Equal Opportunity (REO) metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class PopREO(SystemMetric):
    r"""
    Popularity-based Ranking-based Equal Opportunity

    This class represents the implementation of the Popularity-based Ranking-based Equal Opportunity (REO) recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3397271.3401177>`_

    .. math::
        \mathrm {REO}=\frac{{std}\left(P\left(R @ k \mid g=g_{1}, y=1\right) \ldots P\left(R(a) k=g_{A}, y=1\right)\right)}
        {{mean}\left(P\left(R @ k \mid g=g_{1}, y=1\right) \ldots P\left(R @ k \mid g=g_{A}, y=1\right)\right)}

    :math:`P\left(R @ k \mid g=g_{a}, y=1\right) = \frac{\sum_{u=1}^{N} \sum_{i=1}^{k} G_{g_{a}}\left(R_{u, i}\right) Y\left(u, R_{u, i}\right)}
    {\sum_{u=1}^{N} \sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i) Y(u, i)}`

    :math:`Y\left(u, R_{u, i}\right)` identifies the ground-truth label of a user-item pair `\left(u, R_{u, i}\right)`,
    if item `R_{u, i}` is liked by user 𝑢, returns 1, otherwise 0

    :math:`\sum_{i=1}^{k} G_{g_{a}}\left(R_{u, i}\right) Y\left(u, R_{u, i}\right)`
    counts how many items in test set from group `{g_a}` are ranked in top-𝑘 for user u

    :math:`\sum_{i \in I \backslash I_{u}^{+}} G_{g_{a}}(i) Y(u, i)`
    counts the total number of items from group `{g_a}` 𝑎 in test set for user u

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [PopREO]
    """

    # Disparity between the item groups: the lower, the fairer
    higher_is_better = False

    def eval(self, recommendations, context):
        popularity = context.popularity
        short_head, long_tail = set(popularity.get_short_head()), set(popularity.get_long_tail())
        relevance = context.relevance.binary_relevance
        train_sets = {user: set(user_train) for user, user_train in context.train_data.get_dict().items()}

        num, den = [], []
        for user, user_recs in recommendations.items():
            user_relevant_items = set(relevance.get_user_rel(user))
            if not user_relevant_items:
                continue
            user_train = train_sets.get(user, set())
            recommended_items = {item for item, _ in user_recs[:context.cutoff] if item in user_relevant_items}
            num.append([len(recommended_items & short_head), len(recommended_items & long_tail)])
            den.append([len((short_head & user_relevant_items) - user_train),
                        len((long_tail & user_relevant_items) - user_train)])
        pr = np.sum(np.array(num), axis=0) / np.sum(np.array(den), axis=0)
        return np.std(pr) / np.mean(pr)
