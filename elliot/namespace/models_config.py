import functools
from typing import Any, List, Optional, Type, TypeAlias, TypeVar, Union
from ast import literal_eval
from pydantic import Field, create_model, model_validator, field_validator
from pydantic_core.core_schema import ValidationInfo

from elliot.namespace.common import BaseConfig, build_fields_from_annotations, check_type, requires_hyperopt
from elliot.namespace.read_config import ModelReaderConfig
from elliot.namespace.write_config import TabularWriterConfig, ModelWriterConfig
from elliot.utils.enums import SearchSpace, OptimizationAlgorithm, SessionStrategy

T = TypeVar("T")
MODEL_FIELD: TypeAlias = Union[T, List[Union[str, T]]]


class MetaConfig(BaseConfig):
    """Meta configuration.

    Attributes:
        restore (bool): Whether to build the model with the weights it was saved with
            (`save_weights`) in the weights folder, in place of its training. Defaults to False.
        save_weights (bool): Whether to save model weights after training. Defaults to False.
        save_pretrained (bool): Whether to save the weights of a model with a pretraining
            (e.g. AMF, IRGAN) once pretrained, before its training. Defaults to False.
        load_pretrained (str, optional): Weights of the model saved by Elliot
            (`save_pretrained`) to start its training from, its pretraining skipped.
            Defaults to None.
        save_recs (bool): Whether to save generated recommendations. Defaults to False.
        validation_metric (str): Metric used for validation (automatically set if not provided).
            Defaults to None.
        validation_rate (int): Frequency (in epochs) of validation runs. Defaults to 1, min is 1.
        optimization_target (str, optional): Target metric or loss to optimize.
        optimize_internal_loss (bool): Whether to optimize the internal loss. Defaults to False.
        hyper_max_evals (int, optional): Maximum number of hyperparameter evaluations.
        hyper_opt_alg (OptimizationAlgorithm): Hyperparameter optimization algorithm. Defaults to "tpe".
        session_strategy (SessionStrategy): Strategy for session training and evaluation. Defaults to "flat".
        model_reader (ModelReaderConfig): Model reading configuration.
        model_writer (ModelWriterConfig): Model writing configuration.
        rec_writer (TabularWriterConfig): Recommendation writing configuration.
    """

    restore: bool = False
    save_weights: bool = False
    save_pretrained: bool = False
    load_pretrained: Optional[str] = None
    save_recs: bool = False
    validation_metric: str = ""
    validation_rate: int = Field(default=1, ge=1)
    optimization_target: Optional[str] = None
    optimize_internal_loss: bool = False
    hyper_max_evals: Optional[int] = None
    hyper_opt_alg: OptimizationAlgorithm = OptimizationAlgorithm.TPE
    session_strategy: SessionStrategy = SessionStrategy.FLAT
    model_reader: ModelReaderConfig = Field(default_factory=ModelReaderConfig, exclude=True)
    model_writer: ModelWriterConfig = Field(default_factory=ModelWriterConfig, exclude=True)
    rec_writer: TabularWriterConfig = Field(default_factory=TabularWriterConfig, exclude=True)

    @model_validator(mode="after")
    def validate_optimization_target(self) -> "MetaConfig":
        """Validate and initialize the optimization target.

        Returns:
            MetaConfig: The object itself.
        """
        if self.optimize_internal_loss and self.optimization_target is None:
            self.optimization_target = "internal_loss"
        self.optimization_target = self.optimization_target or "validation_metric"
        return self

    @model_validator(mode="after")
    def validate_pretrained(self) -> "MetaConfig":
        """Check that the pretrained weights are loaded only when the model is
        trained, and not saved again.

        Returns:
            MetaConfig: The object itself.
        """
        if self.load_pretrained is not None:
            if self.restore:
                raise ValueError("`load_pretrained` starts a training: it cannot be combined with `restore`.")
            if self.save_pretrained:
                raise ValueError("`load_pretrained` skips the pretraining: there is nothing to `save_pretrained`.")
        return self


class EarlyStoppingConfig(BaseConfig):
    """Early stopping configuration.

    Attributes:
        monitor (str): Metric or quantity to monitor. Defaults to "".
        patience (int): Number of epochs with no improvement before stopping. Defaults to 0.
        mode (str, optional): Optimization mode ("min" or "max"). Defaults to None.
        min_delta (int, optional): Minimum absolute change to qualify as an improvement. Defaults to None.
        rel_delta (int, optional): Minimum relative change to qualify as an improvement. Defaults to None.
        baseline (int, optional): Baseline value for the monitored quantity. Defaults to None.
    """

    monitor: str = ""
    patience: int = Field(default=0, ge=0)
    mode: Optional[str] = None
    min_delta: Optional[float] = Field(default=None, ge=0)
    rel_delta: Optional[float] = Field(default=None, ge=0)
    baseline: Optional[float] = Field(default=None, ge=0)

    @field_validator("mode", mode="before")
    @classmethod
    def check_mode(cls, value: Any) -> Any:
        """Validate the "mode" configuration field.

        Args:
            value (Any): Raw field value from the configuration.

        Returns:
            Any: Validated field value.

        Raises:
            ValueError: If the value of "mode" is not None and not one of ['min', 'max', 'auto'].
        """
        allowed = ["min", "max", "auto"]

        if value is not None and value not in allowed:
            raise ValueError(f"Attribute `mode` must be one of {allowed}.")

        return value


class RecommenderConfig(BaseConfig):
    """Base recommender configuration.

    Attributes:
        meta (MetaConfig): Meta-level training configuration.
        early_stopping (Optional[EarlyStoppingConfig]): Early stopping configuration.
        epochs (MODEL_FIELD(int)): Number of training epochs (or search space). Defaults to 1.
        batch_size (MODEL_FIELD(int)): Training batch size (or search space). Defaults to 1024.
        eval_batch_size (MODEL_FIELD(int)): Evaluation batch size (or search space). Defaults to None.
        best_iteration (int): Best epoch selected during training (automatically set).
        name (str): Recommender instance name (automatically set).
    """

    meta: MetaConfig = Field(default_factory=MetaConfig)
    early_stopping: Optional[EarlyStoppingConfig] = Field(default=None, exclude=True)
    epochs: MODEL_FIELD[int] = 1
    batch_size: MODEL_FIELD[int] = 1024
    eval_batch_size: MODEL_FIELD[int] | None = None
    best_iteration: int | None = None
    name: str | None = None

    warn_on_extra_fields = True

    @field_validator("*", mode="before")
    @classmethod
    def eval_tuple_fields(cls, value: Any, info: ValidationInfo) -> Any:
        """Parse tuple-like configuration fields.

        Args:
            value (Any): Raw field value from the configuration.
            info (ValidationInfo): Pydantic field metadata.

        Returns:
            Any: Parsed and validated field value.
        """
        field = cls.model_fields[info.field_name]
        hint = field.annotation

        if check_type(hint, tuple):
            if isinstance(value, str):
                value = literal_eval(value)
            elif isinstance(value, list):
                search, parse = ([value[0]], value[1:]) if value[0] in SearchSpace else ([], value)
                parse = [literal_eval(t) for t in parse]
                value = search + parse

        return value

    @model_validator(mode="after")
    def validate_restore(self) -> "RecommenderConfig":
        """Check that a model to restore (`meta.restore`) has fixed hyperparameters:
        its weights are those saved for a single configuration, not a search.

        Returns:
            RecommenderConfig: The object itself.
        """

        if self.meta.restore and requires_hyperopt(self):
            raise ValueError("`restore` loads the weights of a single configuration: "
                             "fix the hyperparameters searched (the lists).")
        return self

    def prepare_fields_for_search(self):
        """Prepare configuration fields for hyperparameter search.

        Convert scalar values into search space definitions when
        required and ensure compatibility with optimization engines.
        """
        for name, field in self.model_fields.items():
            hint = field.annotation
            value = getattr(self, name)

            if check_type(hint, list):
                if not isinstance(value, list):
                    value = [value]
                if not value[0] in SearchSpace:
                    value = [SearchSpace.CHOICE.value] + value

            setattr(self, name, value)


@functools.cache
def recommender_config_class(model_class: type) -> Type[RecommenderConfig]:
    """The configuration class of a recommender: `RecommenderConfig` with a field for
    each hyperparameter the class declares (its annotations), which may also be a
    search space (a list), built once per class. A model is configured with it from a
    configuration file (`parse_models`) as when built by hand.

    Args:
        model_class (type): The recommender class.

    Returns:
        Type[RecommenderConfig]: The configuration class.
    """
    fields = build_fields_from_annotations(model_class, field_type_alias=MODEL_FIELD)
    return create_model(f"{model_class.__name__}Config", __base__=RecommenderConfig, **fields)
