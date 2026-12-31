"""
This is the implementation of the Root Mean Squared Error metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class RMSE(UserMetric):
    r"""
    Root Mean Squared Error

    This class represents the implementation of the Root Mean Squared Error recommendation metric.

    For further details, please refer to the `link <https://en.wikipedia.org/wiki/Root-mean-square_deviation>`_

    .. math::
        \mathrm{RMSE} = \sqrt{\frac{1}{|{T}|} \sum_{(u, i) \in {T}}(\hat{r}_{u i}-r_{u i})^{2}}

    :math:`T` is the test set, :math:`\hat{r}_{u i}` is the score predicted by the model

    :math:`r_{u i}` the actual score of the test set.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [RMSE]
    """

    needs_full_recommendations = True
    higher_is_better = False
    uses_cutoff = False

    @staticmethod
    def _errors(user, user_recs, context):
        """The sum of the squared errors of the scores of the relevant items of a user."""
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        test = context.relevance.get_test()[user]
        return sum((score - test[item]) ** 2 for item, score in user_recs if item in relevant)

    def user_value(self, user, user_recs, context):
        return np.sqrt(self._errors(user, user_recs, context) / len(context.relevance.binary_relevance.get_user_rel(user)))

    def aggregate(self, user_values, recommendations, context):
        # Over every relevant rating, not the mean of the users' errors
        relevance = context.relevance.binary_relevance
        errors = sum(
            self._errors(user, user_recs, context)
            for user, user_recs in recommendations.items() if relevance.get_user_rel(user)
        )
        total = sum(len(relevance.get_user_rel(user)) for user in recommendations)
        return np.sqrt(errors / total)
