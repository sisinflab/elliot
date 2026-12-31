"""
Module description:

"""

import importlib
import pkgutil


def import_submodules(package_name: str):
    """Import all submodules of a given package.

    Args:
        package_name (str): Name of the package to import submodules from.
    """
    package = importlib.import_module(package_name)

    for _, module_name, _ in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        importlib.import_module(module_name)


from .common import (
    as_config,
    split_metric,
    normalize_ext,
    requires_hyperopt,
    check_range,
    build_fields_from_annotations
)
from .config import ExperimentConfig, build_namespace
from .data_config import DataConfig, SideInformationConfig
from .evaluation_config import (
    NegativeSamplingConfig,
    UserFilterConfig,
    ProtocolConfig,
    MetricConfig,
    EvaluationConfig
)
from .external_recs_config import ExternalRecsConfig
from .models_config import (
    RecommenderConfig,
    MetaConfig,
    EarlyStoppingConfig,
    MODEL_FIELD,
    recommender_config_class
)
from .logging_config import LoggingConfig
from .output_config import OutputConfig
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
