"""
This is the implementation of the Limited AUC metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class LAUC(UserMetric):
    r"""
    Limited Area Under the Curve

    This class represents the implementation of the Limited AUC recommendation metric.
    Passing 'LAUC' to the metrics list will enable the computation of the metric.

    "Setting Goals and Choosing Metrics for Recommender System Evaluations" by Gunnar Schröder, et al.

    For further details, please refer to the `paper <https://wiki.epfl.ch/edicpublic/documents/Candidacy%20exam/Evaluation.pdf>`_


    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [LAUC]

    """

    def user_value(self, user, user_recs, context):
        cutoff = context.cutoff
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        neg_num = context.num_items - len(context.train_data.get_dict()[user]) - len(relevant) + 1
        pos_ranks = [r for r, (item, _) in enumerate(user_recs[:cutoff]) if item in relevant]
        return sum((neg_num - r_r + p_r) / neg_num for p_r, r_r in enumerate(pos_ranks)) / min(cutoff, len(relevant))
