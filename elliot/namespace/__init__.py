"""
Module description:

"""


import importlib
import pkgutil
from typing import Optional, Tuple

# Metrics where lower is better: every other metric is maximized
MINIMIZED_METRICS = frozenset({"MSE", "RMSE", "MAE"})


def split_metric(metric: str) -> Tuple[str, Optional[int]]:
    """Split a metric name such as `nDCG@10` into its name and cutoff (None without `@k`)."""
    split = metric.split("@")
    metric_name = split[0]
    top_k = split[1] if len(split) > 1 else ""
    top_k = int(top_k) if top_k else None
    return metric_name, top_k


def import_submodules(package_name: str):
    """Import all submodules of a given package.

    Args:
        package_name (str): Name of the package to import submodules from.
    """
    package = importlib.import_module(package_name)

    for _, module_name, _ in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        importlib.import_module(module_name)


from .common import check_range
from .config import ExperimentConfig, build_namespace
from .data_config import DataConfig, SideInformationConfig
from .evaluation_config import (
    NegativeSamplingConfig,
    UserFilterConfig,
    ProtocolConfig,
    EvaluationConfig
)
from .models_config import RecommenderConfig, MetaConfig, EarlyStoppingConfig
from .prefiltering_config import PreFilteringConfig
from .read_config import (
    BaseReaderConfig,
    TabularReaderConfig,
    InteractionsReaderConfig,
    SequenceReaderConfig,
    ModelReaderConfig,
    GeneralReaderConfig
)
from .results_config import ResultsConfig
from .write_config import (
    BaseWriterConfig,
    TabularWriterConfig,
    SequenceWriterConfig,
    ModelWriterConfig
)
from .splitting_config import SplittingConfig, SplittingSingleConfig
from .wandb_config import WandBConfig
