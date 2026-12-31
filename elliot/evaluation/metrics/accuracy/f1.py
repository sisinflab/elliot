"""
This is the implementation of the F-score metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class F1(UserMetric):
    r"""
    F-Measure

    This class represents the implementation of the F-score recommendation metric.
    Passing 'F1' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `paper <https://link.springer.com/chapter/10.1007/978-1-4899-7637-6_8>`_

    .. math::
        \mathrm {F1@K} = \frac{1+\beta^{2}}{\frac{1}{\text { precision@k }}+\frac{\beta^{2}}{\text { recall@k }}}

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [F1]
    """

    def user_value(self, user, user_recs, context):
        cutoff = context.cutoff
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        hits = sum(1 for item, _ in user_recs[:cutoff] if item in relevant)
        # F-score is the Sørensen-Dice (DSC) coefficient with beta equal to 1
        p, r = hits / cutoff, hits / len(relevant)
        den = p + r
        return 2 * p * r / den if den != 0 else 0
