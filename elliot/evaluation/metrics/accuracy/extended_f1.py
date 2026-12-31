"""
This is the implementation of the F-score metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.accuracy.dsc import DSC
from elliot.utils.registry import metric_registry


@metric_registry.register()
class ExtendedF1(DSC):
    r"""
    Extended F-Measure

    This class represents the implementation of the F-score recommendation metric.
    Passing 'ExtendedF1' to the metrics list will enable the computation of the metric.

    "Evaluating Recommender Systems" Gunawardana, Asela and Shani, Guy, In Recommender systems handbook pages 265--308, 2015

    For further details, please refer to the `paper <https://link.springer.com/chapter/10.1007/978-1-4899-7637-6_8>`_

    .. math::
        \mathrm {ExtendedF1@K} =\frac{2}{\frac{1}{\text { metric_0@k }}+\frac{1}{\text { metric_1@k }}}

    It is the Sørensen–Dice coefficient (DSC) with beta equal to 1.

    Args:
        metric_0: First considered metric (default: Precision)
        metric_1: Second considered metric (default: Recall)

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: ExtendedF1
            metric_0: Precision
            metric_1: Recall

    """
