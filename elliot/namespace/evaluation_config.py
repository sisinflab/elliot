from typing import Any, Dict, List, Optional, Literal
from pydantic import Field, model_validator

from elliot.namespace import import_submodules
from elliot.namespace.common import BaseConfig
from elliot.namespace.read_config import TabularReaderConfig
from elliot.namespace.write_config import TabularWriterConfig
from elliot.utils.enums import EvalTarget, NegativeSamplingStrategy
from elliot.utils.folder import path_joiner
from elliot.utils.registry import metric_registry


class NegativeSamplingConfig(BaseConfig):
    """Negative sampling configuration.

    Attributes:
        strategy (NegativeSamplingStrategy): Negative sampling strategy to use.
        num_negatives (int): Number of negative samples. Defaults to 99, min is 1.
        save_on_disk (bool): Whether to save sampling results to disk. Defaults to False.
        save_folder (str, optional): Path to the folder where negative samples files will be saved.
        read_folder (str, optional): Path to the folder containing negative samples files;
            required for `fixed` strategy.
        reader (TabularReaderConfig): Reading configuration.
        writer (TabularWriterConfig): Writing configuration.
    """

    strategy: NegativeSamplingStrategy
    num_negatives: int = Field(default=99, ge=1)
    save_on_disk: bool = False
    save_folder: Optional[str] = path_joiner("..", "data", "{0}")
    read_folder: Optional[str] = None
    reader: TabularReaderConfig = Field(default_factory=TabularReaderConfig, exclude=True)
    writer: TabularWriterConfig = Field(default_factory=TabularWriterConfig, exclude=True)

    @model_validator(mode="after")
    def validate_strategy_fields(self) -> "NegativeSamplingConfig":
        """Ensure required fields are set for the selected negative sampling strategy.

        Returns:
            NegativeSamplingConfig: The object itself.
        """
        if self.strategy == NegativeSamplingStrategy.FIXED and self.read_folder is None:
            raise AttributeError(f"Attribute `read_folder` must be provided "
                                 f"with '{self.strategy.value}' strategy.")

        return self


class UserFilterConfig(BaseConfig):
    """User filter configuration.

    Attributes:
        path (str, optional): Path to a file specifying users to include in evaluation.
        id_space (Literal["public", "private"]): Identifier space for the user filter file.
            Defaults to "public".
        reader (TabularReaderConfig): Reader configuration.
    """

    path: Optional[str] = None
    id_space: Literal["public", "private"] = "public"
    reader: TabularReaderConfig = Field(default_factory=TabularReaderConfig, exclude=True)


class ProtocolConfig(BaseConfig):
    """Protocol configuration.

    Attributes:
        target (EvalTarget, optional): Which eval item(s) each evaluation row predicts, 
            given everything known before them. Defaults to None.
        mask_seen (bool): Whether to exclude already seen items from full-ranking recommendations.
            Defaults to True.
        negative_sampling (NegativeSamplingConfig, optional): Negative sampling configuration.
            Defaults to None.
        user_filter (UserFilterConfig): User filter configuration. Defaults to no filter
            (every user is evaluated).
    """

    target: Optional[EvalTarget] = None
    mask_seen: bool = True
    negative_sampling: Optional[NegativeSamplingConfig] = None
    user_filter: UserFilterConfig = Field(default_factory=UserFilterConfig)


class MetricConfig(BaseConfig):
    """A metric of the evaluation: its registered name and its parameters (the other
    fields), validated against the metric's class. Written as its name alone when it
    takes none.

    Attributes:
        metric (str): The registered name of the metric (any case: it is made the
            registered one).
    """

    metric: str

    @property
    def params(self) -> Dict[str, Any]:
        """The parameters of the metric."""
        return dict(self.model_extra or {})

    @model_validator(mode="before")
    @classmethod
    def from_name(cls, value: Any) -> Any:
        """A metric given by its name alone."""
        return {"metric": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_metric(self) -> "MetricConfig":
        """Make the name the registered one and validate the parameters.

        Returns:
            MetricConfig: The object itself.

        Raises:
            ValueError: If the metric is not registered, or its parameters are invalid.
        """
        from elliot.evaluation.metrics import canonical_metric_name

        self.metric = canonical_metric_name(self.metric)
        metric_registry.get_class(self.metric).validate_params(self.params)
        return self


class EvaluationConfig(BaseConfig):
    """Evaluation configuration.

    Attributes:
        protocol (ProtocolConfig): Protocol-level configuration.
        cutoffs (List[int]): List of cutoff values used for evaluation metrics. Defaults to [].
        top_k (int, optional): Length of the recommendation lists collected for every user
            at least the largest cutoff. Defaults to the largest cutoff.
        metrics (List[MetricConfig]): The metrics, computed at every cutoff: names, or
            the name (`metric`) with the parameters of a metric that takes some.
            Defaults to [] (nDCG).
        relevance_threshold (int): Minimum relevance value to consider an interaction relevant. Defaults to 0.
        paired_ttest (bool): Whether to compare the models with paired t-tests on the values
            per user of their metrics (`UserMetric`). Defaults to False.
        wilcoxon_test (bool): Whether to compare them with Wilcoxon signed-rank tests.
            Defaults to False.
        accelerate (bool, optional): Whether to use accelerate for mixed precision training. Defaults to None.
        accelerate_verify (bool): Whether to verify the model after training. Defaults to True.
        accelerate_verify_once (bool): Whether to verify the model only once. Defaults to True.
        accelerate_tolerance (float): Tolerance for the verification check. Defaults to 1e-6.
        accelerate_device (str, optional): Device to use for accelerate. Defaults to None.
    """
    
    protocol: ProtocolConfig = Field(default_factory=ProtocolConfig)
    cutoffs: List[int] = []
    top_k: Optional[int] = None
    metrics: List[MetricConfig] = []
    relevance_threshold: int = 0
    paired_ttest: bool = False
    wilcoxon_test: bool = False
    accelerate: Optional[bool] = None
    accelerate_verify: bool = True
    accelerate_verify_once: bool = True
    accelerate_tolerance: float = 1e-6
    accelerate_device: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def refuse_old_metric_fields(cls, value: Any) -> Any:
        """Refuse the metric lists of previous versions, merged into `metrics`."""
        if isinstance(value, dict):
            old = [name for name in ("simple_metrics", "complex_metrics") if name in value]
            if old:
                raise ValueError(f"`{'`, `'.join(old)}` became a single list, `evaluation.metrics`: "
                                 f"names, or `- metric: <name>` with its parameters.")
            import_submodules("elliot.evaluation.metrics")
        return value

    @model_validator(mode="after")
    def validate_top_k(self) -> "EvaluationConfig":
        """Check that the recommendation lists reach every cutoff.

        Returns:
            EvaluationConfig: The object itself.
        """
        if self.top_k is not None and self.cutoffs and self.top_k < max(self.cutoffs):
            raise ValueError(f"The recommendation lists (top_k = {self.top_k}) must reach "
                             f"every cutoff (up to {max(self.cutoffs)}).")
        return self
