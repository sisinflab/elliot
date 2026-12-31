"""
This is the implementation of the Mean Average Precision metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class MAP(UserMetric):
    r"""
    Mean Average Precision

    This class represents the implementation of the Mean Average Precision recommendation metric.
    Passing 'MAP' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `link <http://sdsawtelle.github.io/blog/output/mean-average-precision-MAP-for-recommender-systems.html#MAP-for-Recommender-Algorithms>`_

    Note:
        In this case the normalization factor used is :math:`\frac{1}{\min (m,N)}`, which prevents your AP score from
        being unfairly suppressed when your number of recommendations couldn't possibly capture all the correct ones.

    .. math::
        \begin{align*}
        \mathrm{AP@N} &= \frac{1}{\mathrm{min}(m,N)}\sum_{k=1}^N P(k) \cdot rel(k) \\
        \mathrm{MAP@N}& = \frac{1}{|U|}\sum_{u=1}^{|U|}(\mathrm{AP@N})_u
        \end{align*}

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [MAP]
    """

    def user_value(self, user, user_recs, context):
        cutoff = context.cutoff
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        hits = [item in relevant for item, _ in user_recs[:cutoff]]
        # Average of the precision at every position up to the cutoff
        return np.average([sum(hits[:n + 1]) / (n + 1) for n in range(cutoff)])
