"""
This is the implementation of the global AUC metric.
It proceeds from a system-wise computation.
"""

import numpy as np

from elliot.evaluation.metrics.base_metric import SystemMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class AUC(SystemMetric):
    r"""
    Area Under the Curve

    This class represents the implementation of the global AUC recommendation metric.
    Passing 'AUC' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `AUC <https://en.wikipedia.org/wiki/Receiver_operating_characteristic#Area_under_the_curve>`_

    Note:
        This metric does not calculate group-based AUC which considers the AUC scores
        averaged across users. It is also not limited to k. Instead, it calculates the
        scores on the entire prediction results regardless the users.

    .. math::
        \mathrm {AUC} = \frac{\sum\limits_{i=1}^M rank_{i}
        - \frac {{M} \times {(M+1)}}{2}} {{{M} \times {N}}}

    :math:`M` is the number of positive samples.

    :math:`N` is the number of negative samples.

    :math:`rank_i` is the ascending rank of the ith positive sample.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [AUC]
    """

    needs_full_recommendations = True
    uses_cutoff = False

    def eval(self, recommendations, context):
        relevance = context.relevance.binary_relevance
        train = context.train_data.get_dict()
        values = []
        for user, user_recs in recommendations.items():
            relevant = relevance.get_user_rel(user)
            if relevant:
                neg_num = context.num_items - len(train[user]) - len(relevant) + 1
                pos_ranks = [r for r, (item, _) in enumerate(user_recs) if item in relevant]
                values.extend((neg_num - r_r + p_r) / neg_num for p_r, r_r in enumerate(pos_ranks))
        return np.average(values)
