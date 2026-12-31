"""
This is the implementation of the Sørensen–Dice coefficient metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class DSC(UserMetric):
    r"""
    Sørensen–Dice coefficient

    This class represents the implementation of the Sørensen–Dice coefficient recommendation metric.
    Passing 'DSC' to the metrics list will enable the computation of the metric.

    For further details, please refer to the `page <https://en.wikipedia.org/wiki/S%C3%B8rensen%E2%80%93Dice_coefficient>`_

    .. math::
        \mathrm {DSC@K} = \frac{1+\beta^{2}}{\frac{1}{\text { metric_0@k }}+\frac{\beta^{2}}{\text { metric_1@k }}}

    Args:
        beta: the beta coefficient (default: 1)
        metric_0: First considered metric (default: Precision)
        metric_1: Second considered metric (default: Recall)

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: DSC
            beta: 2
            metric_0: Precision
            metric_1: Recall

    """

    beta: float = 1.0
    metric_0: str = "Precision"
    metric_1: str = "Recall"

    def __init__(self, **params):
        super().__init__(**params)
        # The two metrics combined, built once: both must have values per user
        self._metrics = [self._sub_metric(self.metric_0), self._sub_metric(self.metric_1)]

    def _sub_metric(self, name):
        from elliot.evaluation.metrics import canonical_metric_name
        metric = metric_registry.get_class(canonical_metric_name(name))()
        if not isinstance(metric, UserMetric):
            raise ValueError(f"{self.__class__.__name__} combines metrics with a value per user, not {name}.")
        return metric

    def user_values(self, recommendations, context):
        values_0, values_1 = (metric.user_values(recommendations, context) for metric in self._metrics)
        squared_beta = self.beta ** 2
        values = {}
        for user in values_0.keys() & values_1.keys():
            num = (1 + squared_beta) * values_0[user] * values_1[user]
            den = squared_beta * values_0[user] + values_1[user]
            values[user] = num / den if den != 0 else 0
        return values
