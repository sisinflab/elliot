"""
Module description:

"""

import importlib
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator, create_model

from elliot import __version__
from elliot.namespace import split_metric, import_submodules
from elliot.namespace.common import BaseConfig, build_fields_from_annotations
from elliot.namespace.data_config import DataConfig
from elliot.namespace.evaluation_config import EvaluationConfig
from elliot.namespace.models_config import RecommenderConfig, MODEL_FIELD
from elliot.namespace.prefiltering_config import PreFilteringConfig
from elliot.namespace.results_config import ResultsConfig
from elliot.namespace.splitting_config import SplittingConfig
from elliot.namespace.wandb_config import WandBConfig
from elliot.utils.enums import DataLoadingStrategy, EvalTarget, SessionStrategy, SplittingStrategy
from elliot.utils.folder import set_config_folder, parent_dir, path_joiner, path_resolver, file_ext
from elliot.utils.hydra_config import load_config
from elliot.utils.read import Reader
from elliot.utils.registry import model_registry

reader = Reader()


class ExperimentConfig(BaseConfig):
    """Experiment configuration.

    Attributes:
        version (str): Elliot version the configuration targets; it must be the running
            one. Defaults to the current version.
        dataset (str): Dataset name.
        data_config (DataConfig): Dataset loading configuration.
        binarize (bool): Whether to binarize interaction values. Defaults to False.
        verbose (bool): Enable verbose logging. Defaults to True.
        random_seed (int): Random seed for reproducibility. Defaults to 42.
        align_side_with_train (bool): Align side information with training split. Defaults to True.
        prefiltering (List[PreFilteringConfig]): List of pre-filtering configurations. Defaults to [].
        splitting (SplittingConfig, optional): Dataset splitting configuration.
        top_k (int): Number of recommended items per user. Defaults to 10.
        evaluation (EvaluationConfig): Evaluation configuration.
        results (ResultsConfig): Results handling configuration.
        gpu (int, optional): GPU device index (do not set for CPU).
        device (str, optional): Device to use (automatically picked if not set).
        torch_device (str, optional): Torch device to use (automatically picked if not set).
        backend (List[str]): List of supported training backends. Defaults to ["tensorflow"].
        path_output_rec_result (str): Path to the folder for recommendation results output.
        path_output_rec_weight (str): Path to the folder for learned model weights output.
        path_output_rec_performance (str): Path to the folder for performance metrics output.
        models (Dict[str, Any]): Dictionary of recommender model configurations. Defaults to {}.
    """

    version: str = __version__
    dataset: str
    data_config: DataConfig
    binarize: bool = False
    verbose: bool = True
    random_seed: int = 42
    align_side_with_train: bool = True
    prefiltering: List[PreFilteringConfig] = []
    splitting: Optional[SplittingConfig] = None
    wandb: Optional[WandBConfig] = None
    top_k: int = 10
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    results: ResultsConfig = Field(default_factory=ResultsConfig)
    gpu: Optional[int] = None
    device: Optional[str] = None
    torch_device: Optional[str] = None
    backend: List[str] = ["tensorflow"]
    path_output_rec_result: str = path_joiner("..", "results", "{0}", "recs")
    path_output_rec_weight: str = path_joiner("..", "results", "{0}", "weights")
    path_output_rec_performance: str = path_joiner("..", "results", "{0}", "performance")
    models: Dict[str, Any] = {}

    @model_validator(mode="before")
    @classmethod
    def reject_removed_fields(cls, data: Any) -> Any:
        """Refuse the fields Elliot no longer supports, which would otherwise be kept
        as extra fields and silently ignored.

        Args:
            data (Any): Raw configuration data.

        Returns:
            Any: The data itself.
        """
        if isinstance(data, dict) and "config_test" in data:
            raise ValueError(
                "`config_test` has been removed: the configuration is validated when it is "
                "loaded. Remove the field."
            )
        return data

    @field_validator("version")
    @classmethod
    def check_version(cls, value: str) -> str:
        """Refuse a configuration written for another version of Elliot.

        Args:
            value (str): The version the configuration targets.

        Returns:
            str: The version itself.
        """
        if value != __version__:
            raise ValueError(
                f"The configuration targets Elliot {value}, but this is Elliot {__version__}: "
                f"results may change between versions and some features may be deprecated. "
                f"Download the latest version at https://github.com/sisinflab/elliot/releases"
            )
        return value

    @model_validator(mode="after")
    def resolve_paths(self) -> "ExperimentConfig":
        """Resolve dataset-dependent paths inside the configuration.

        Returns:
            ExperimentConfig: The object itself with resolved paths.
        """
        excluded = {
            "reader", "rec_reader", "model_reader",
            "writer", "rec_writer", "model_writer", "version"
        }

        def _resolve(obj: Any) -> Any:
            if isinstance(obj, str):
                return path_resolver(obj, self.dataset)
            if isinstance(obj, list):
                return [_resolve(v) for v in obj]
            if isinstance(obj, dict):
                return {k: _resolve(v) if k not in excluded else v for k, v in obj.items()}
            if isinstance(obj, BaseModel):
                all_fields = set(obj.model_fields.keys()) | set((obj.model_extra or {}).keys())
                for name in all_fields:
                    value = getattr(obj, name)
                    if value is not None and name not in excluded:
                        setattr(obj, name, _resolve(value))
            return obj

        _resolve(self)
        return self

    @model_validator(mode="after")
    def handle_evaluation_metrics_and_cutoffs(self) -> "ExperimentConfig":
        """Adjust evaluation metrics and cutoff values after model validation.

        If no simple metrics are specified, the metric list will be set to ["nDCG"].

        Returns:
            ExperimentConfig: The object itself with modified evaluation settings.
        """
        cutoff_k = self.evaluation.cutoffs or [self.top_k]
        self.evaluation.cutoffs = cutoff_k

        metrics = self.evaluation.simple_metrics
        self.evaluation.simple_metrics = metrics or ["nDCG"]
        self.results.default_metric = self.evaluation.simple_metrics[0] + "@" + str(cutoff_k[0])

        return self

    @model_validator(mode="after")
    def parse_models(self) -> "ExperimentConfig":
        """Parse and instantiate recommender model configurations.

        Returns:
            ExperimentConfig: The object itself with instantiated model configs.
        """
        # Import the models (registered by `elliot.recommender`) and the samplers
        if self.models:
            importlib.import_module("elliot.recommender")
            import_submodules("elliot.dataset.samplers")

        # Handle 'RecommendationFolder'...
        if "RecommendationFolder" in self.models:
            self.handle_recommendation_folder()

        parsed_models = {}

        # ...and all the other models
        for model_name, model_data in self.models.items():
            is_proxy = model_name.startswith("Proxy")
            if is_proxy:
                cls_name = "ProxyRecommender"
                field_type_alias = None
            else:
                cls_name = model_name
                field_type_alias = MODEL_FIELD

            # If the model is not registered, skip it...
            if cls_name not in model_registry.all():
                self.logger.warning(
                    f"The model {cls_name} is not registered in the model registry. "
                    f"Therefore, it will not be loaded and it will not be available for the experiment. "
                    f"Check the configuration file."
                )
                continue

            # ...otherwise, load it
            cls = model_registry.get_class(cls_name)

            fields = build_fields_from_annotations(cls, field_type_alias=field_type_alias)

            # Build recommender config dynamically
            model_config = create_model(
                f"{cls.__name__}Config",
                __base__=RecommenderConfig,
                **fields
            )

            model_cfg = model_config(**model_data)

            # Handle validation metric
            metric = self._check_metric(
                metric=model_cfg.meta.validation_metric,
                default=self.results.default_metric
            )
            model_cfg.meta.validation_metric = metric

            # Handle early stopping metric
            if model_cfg.early_stopping is not None:
                metric = self._check_metric(
                    metric=model_cfg.early_stopping.monitor,
                    default=model_cfg.meta.validation_metric
                )
                model_cfg.early_stopping.monitor = metric

            parsed_models[model_name] = model_cfg

        self.models = parsed_models
        return self

    @property
    def session_only_models(self) -> List[str]:
        """Names of the models trained and evaluated on sessions (SESSION_ONLY)."""
        return [
            name for name, model_cfg in self.models.items()
            if model_cfg.meta.session_strategy == SessionStrategy.SESSION_ONLY
        ]

    @property
    def mixes_session_strategies(self) -> bool:
        """Whether SESSION_ONLY models are evaluated alongside other (FLAT or
        non-sequential) ones in this experiment."""
        return 0 < len(self.session_only_models) < len(self.models)

    @model_validator(mode="after")
    def validate_evaluation_target(self) -> "ExperimentConfig":
        """Resolve the single evaluation target shared by every model, then check it
        against the models' session strategies and the splitting:

        - only FLAT and non-sequential models: any target;
        - only SESSION_ONLY models: "last", "random" or "successive" (a session has
          no context before its first item);
        - SESSION_ONLY models mixed with other ones: only "last", with a test set
          holding each user's last session (`temporal_holdout` with `leave_n_out: 1`).
          With any other combination the two kinds of models are scored on
          different rows, so their results are not comparable;
        - any target but "all" needs a temporal splitting.

        Returns:
            ExperimentConfig: The object itself, with `evaluation.protocol.target` resolved.
        """
        session_models = self.session_only_models

        if self.evaluation.protocol.target is None:
            self.evaluation.protocol.target = EvalTarget.LAST if session_models else EvalTarget.ALL
        target = self.evaluation.protocol.target

        if session_models:
            if self.data_config.session_strategy != SessionStrategy.SESSION_ONLY:
                raise ValueError(f"SESSION_ONLY models {session_models} need a dataset segmented "
                                 f"into sessions: set `data_config.session_strategy: session_only`.")

            if target in (EvalTarget.ALL, EvalTarget.FIRST):
                raise ValueError(f"Evaluation target '{target.value}' is not available "
                                 f"for SESSION_ONLY models: {session_models}.")

        if self.mixes_session_strategies:
            if target != EvalTarget.LAST:
                raise ValueError(f"Experiments mixing SESSION_ONLY models {session_models} with other models "
                                 f"only support evaluation target '{EvalTarget.LAST.value}', not '{target.value}': "
                                 f"any other target scores them on different rows, so results are not comparable.")
            self._check_last_session_holdout(session_models)

        if target == EvalTarget.ALL:
            return self

        random_splitting_strategies = (
            SplittingStrategy.RAND_HOLDOUT,
            SplittingStrategy.RAND_SUB_SMP,
            SplittingStrategy.RAND_CV
        )

        # Any other target needs eval items that follow their history in time
        if self.splitting is not None:
            for split_cfg in (self.splitting.test_splitting, self.splitting.validation_splitting):
                if split_cfg is not None and split_cfg.strategy in random_splitting_strategies:
                    raise ValueError(f"Evaluation target '{target.value}' requires a temporal splitting, "
                                     f"not '{split_cfg.strategy.value}'.")

        return self

    def handle_recommendation_folder(self):
        """Expand a folder-based recommender configuration into multiple proxy models.

        This method processes a special meta-model named "RecommendationFolder".
        Each file found in the specified folder is converted into a separate
        proxy recommender configuration, inheriting the original settings and
        overriding the input path.

        Raises:
            AttributeError: If the required 'folder' field is missing.
        """
        recommender_name = "RecommendationFolder"
        model_data = self.models[recommender_name]

        folder_path = model_data.get("folder")
        if folder_path is None:
            raise AttributeError(f"{recommender_name} meta-model must expose the `folder` field.")

        rec_reader = model_data.get("rec_reader", {})

        files = reader.read_folder(
            folder=folder_path,
            patterns=rec_reader.get("patterns"),
            ext=rec_reader.get("ext")
        )

        # Create one 'ProxyRecommender' configuration for each file
        for i, file_ in enumerate(files):
            single_data = {k: v for k, v in model_data.items() if k != "folder" and k != "rec_reader"}
            single_data["path"] = file_
            single_data["meta"] = {"rec_reader": {"ext": file_ext(file_)}}
            self.models[f"ProxyRecommender{i+1}"] = single_data

        # Remove 'RecommendationFolder' entry
        self.models.pop(recommender_name)

    def _check_metric(self, metric: str, default: str) -> str:
        """Check and validate a metric name and cutoff value combination.

        Args:
            metric (str): Metric string to validate. Can be a combination of metric name
                and cutoff value (e.g., 'precision@5').
            default (str): Default metric string to use if parts of the given metric are missing.

        Returns:
            str: Final validated metric string in the format 'metric_name@cutoff_value'.

        Raises:
            ValueError: If the metric name is not one of the simple metrics in `self.evaluation.simple_metrics`,
                or if the cutoff value is not one of the cutoffs in `self.evaluation.cutoffs`.
        """
        metric_name, top_k = split_metric(metric)
        default_name, default_k = split_metric(default)

        # Pick the metric and cutoff value to use
        final_name = metric_name or default_name
        final_k = top_k or default_k

        if final_name.lower() not in [m.lower() for m in self.evaluation.simple_metrics]:
            raise ValueError(f"Metric '{final_name}' is not in the list of simple metrics.")

        if final_k not in self.evaluation.cutoffs:
            raise ValueError(f"Cutoff {final_k} is not in general cutoff values.")

        return final_name + "@" + str(final_k)

    def _check_last_session_holdout(self, session_models: List[str]):
        """Check that the test set holds each user's last session only, so that the
        "last" target is the same item for SESSION_ONLY and FLAT models alike.

        Args:
            session_models (List[str]): Names of the SESSION_ONLY models.

        Raises:
            ValueError: If the test splitting is not `temporal_holdout` with `leave_n_out: 1`.
        """
        # Pre-split data can't be checked here
        if self.data_config.strategy != DataLoadingStrategy.DATASET or self.splitting is None:
            self.logger.warning(
                f"Experiments mixing SESSION_ONLY models {session_models} with other models are only "
                f"comparable if each user's test set holds a single session: "
                f"this can't be checked on already split data."
            )
            return

        test_cfg = self.splitting.test_splitting
        if (
            test_cfg.strategy != SplittingStrategy.TEMP_HOLDOUT
            or test_cfg.test_ratio is not None
            or test_cfg.leave_n_out != 1
        ):
            raise ValueError(f"Experiments mixing SESSION_ONLY models {session_models} with other models "
                             f"need a test set holding each user's last session only: set `test_splitting` "
                             f"to strategy '{SplittingStrategy.TEMP_HOLDOUT.value}' with `leave_n_out: 1`.")


def build_namespace(
    config_path: str,
    config_overrides: Optional[List[str]] = None,
    config_data: Optional[dict] = None
) -> ExperimentConfig:
    """Build the experiment namespace from configuration sources.

    Args:
        config_path (str): Path to the main configuration file.
        config_overrides (List[str], optional): Optional override directives.
        config_data (dict, optional): Optional pre-loaded configuration data.

    Returns:
        ExperimentConfig: Fully initialized experiment configuration.
    """
    set_config_folder(parent_dir(config_path))

    if config_data is not None:
        config = config_data
    else:
        config = load_config(config_path, overrides=config_overrides)

    return ExperimentConfig(**config["experiment"])
