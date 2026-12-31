"""
This is the implementation of the Popularity-based Ranking-based Equal Opportunity (REO) metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ExtendedPopREO(SystemMetric):
    r"""
    Extended Popularity-based Ranking-based Equal Opportunity

    This class represents the implementation of the Extended Popularity-based Ranking-based Equal Opportunity (REO) recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/3397271.3401177>`_

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: ExtendedPopREO
            pop_ratio: 0.8
    """

    # Disparity between the item groups: the lower, the fairer
    higher_is_better = False

    pop_ratio: float = 0.8

    def eval(self, recommendations, context):
        popularity = context.popularity.get_custom_pop_obj(self.pop_ratio)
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
