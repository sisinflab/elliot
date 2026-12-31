"""
This is the implementation of the Mean Average Recall metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class MAR(UserMetric):
    r"""
    Mean Average Recall

    This class represents the implementation of the Mean Average Recall recommendation metric.
    Passing 'MAR' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `link <http://sdsawtelle.github.io/blog/output/mean-average-precision-MAP-for-recommender-systems.html#So-Why-Did-I-Bother-Defining-Recall?>`_

    .. math::
        \begin{align*}
        \mathrm{Recall@N} &= \frac{1}{\mathrm{min}(m,|rel(k)|)}\sum_{k=1}^N P(k) \cdot rel(k) \\
        \mathrm{MAR@N}& = \frac{1}{|U|}\sum_{u=1}^{|U|}(\mathrm{Recall@N})_u
        \end{align*}

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [MAR]
    """

    def user_value(self, user, user_recs, context):
        cutoff = context.cutoff
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        hits = [item in relevant for item, _ in user_recs[:cutoff]]
        # Average of the recall at every position up to the cutoff
        return np.average([sum(hits[:n + 1]) / len(relevant) for n in range(cutoff)])
