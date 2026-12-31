"""
The metrics.

Every metric derives from `UserMetric` (a value per user, e.g. Precision) or
`SystemMetric` (a value over every recommendation, e.g. ItemCoverage), both in
`base_metric.py`, and is registered with `@metric_registry.register()` under its class
name: see Precision for a metric per user, ItemCoverage for one over the whole system,
DSC for one with parameters, REO for one giving several values.
"""

from .base_metric import BaseMetric, UserMetric, SystemMetric, EvalContext, Recommendations

from .accuracy import (
    AUC, GAUC, LAUC, DSC, F1, ExtendedF1, HR, MAP, MAR, MRR, nDCG, nDCGRendle2020, Precision, Recall
)
from .bias import ACLT, APLT, ARP, PopREO, ExtendedPopREO, PopRSP, ExtendedPopRSP
from .coverage import ItemCoverage, NumRetrieved, UserCoverage, UserCoverageAtN
from .diversity import GiniIndex, ShannonEntropy, SRecall
from .fairness import (
    BiasDisparityBR, BiasDisparityBS, BiasDisparityBD, UserMADrating, ItemMADrating, UserMADranking,
    ItemMADranking, REO, RSP
)
from .novelty import EFD, ExtendedEFD, EPC, ExtendedEPC
from .rating import MAE, MSE, RMSE

from elliot.utils.registry import metric_registry


def canonical_metric_name(name: str) -> str:
    """The registered name of a metric, whatever its case (e.g. `ndcg` -> `nDCG`).

    Args:
        name (str): The name of the metric, without cutoff.

    Returns:
        str: Its registered name.

    Raises:
        ValueError: If no metric is registered under that name.
    """
    registered = metric_registry.all()
    if name in registered:
        return name
    matches = [registered_name for registered_name in registered if registered_name.lower() == name.lower()]
    if len(matches) != 1:
        raise ValueError(f"Unknown metric '{name}': register it with `@metric_registry.register()` "
                         f"(registered: {', '.join(sorted(registered, key=str.lower))}).")
    return matches[0]


def is_minimized(name: str) -> bool:
    """Whether a metric is minimized by model selection and early stopping (its class
    sets `higher_is_better = False`, e.g. RMSE).

    Args:
        name (str): The name of the metric, without cutoff.

    Returns:
        bool: True if lower values are better.

    Raises:
        ValueError: If no metric is registered under that name.
    """
    return not metric_registry.get_class(canonical_metric_name(name)).higher_is_better
