"""
Training, hyperparameter search and test of a model: `train`, `tune` and `evaluate`
for Elliot as a library, `run_fold` (and `run_restore`) for an experiment, translating its
configuration into their arguments.
"""

from typing import Callable, List, Optional, Union, TYPE_CHECKING
from dataclasses import dataclass
from functools import partial
import numpy as np

from elliot.dataset import DataSet
from elliot.evaluation import Evaluator, EvalProtocol, default_evaluator, score_model
from elliot.hyperoptimization import get_trainer
from elliot.hyperoptimization.engine import HyperOptEngine
from elliot.hyperoptimization.model_coordinator import ModelCoordinator, build_model
from elliot.namespace import (
    RecommenderConfig, ExperimentConfig, OutputConfig, as_config, recommender_config_class, requires_hyperopt
)
from elliot.result_handler import evaluation_report
from elliot.utils import model_file_name, wandb_logger
from elliot.utils.read import Reader
from elliot.utils.registry import model_registry

if TYPE_CHECKING:
    from elliot.hyperoptimization import Trainer
    from elliot.recommender import AbstractRecommender


@dataclass(frozen=True)
class RunOutcome:
    """The outcome of `train`, `tune` or `run_fold`: the trained model of the best
    configuration (`model`, tested with `evaluate(outcome.model, test_fold, ...)`), its
    hyperparameters and results and, for a search, its trials. `trainer` is the trainer
    that trained it."""
    trainer: "Trainer"
    best_params: Optional[dict]
    results: dict
    trials: Optional[object]
    all_trial_results: list

    @property
    def model(self) -> "AbstractRecommender":
        """The trained model, to test."""
        return self.trainer.model


def train(
    model_class: type,
    model_config: Union[RecommenderConfig, dict],
    fold: DataSet,
    evaluator: Optional[Evaluator] = None,
    seed: int = 42,
    output_config: Optional[Union[OutputConfig, dict]] = None,
    validate: bool = True
) -> RunOutcome:
    """Train a model with fixed hyperparameters on a fold, validating it on the fold's
    eval rows (the epoch with the best validation metric is the one kept).

    Args:
        model_class (type): The recommender class, e.g. `ItemKNN`.
        model_config (RecommenderConfig | dict): Its hyperparameters, with fixed values.
        fold (DataSet): The fold to train on; without an evaluation protocol it gets
            the default one (`EvalProtocol(fold)`).
        evaluator (Evaluator, optional): The evaluator validating the model; without
            it, only the model's `meta.validation_metric` is computed.
        seed (int): The random seed of the model.
        output_config (OutputConfig | dict, optional): The folders to write to, needed only
            to save recommendations or weights.
        validate (bool): Whether to validate on the fold while training.

    Returns:
        RunOutcome: The trained model (`outcome.model`), with its validation report
            as results.
    """
    _with_protocol(fold)
    model = build_model(model_class, model_config, fold, seed)
    trainer = get_trainer(model)(model, evaluator=evaluator, output_config=output_config)
    report = trainer.train(fold, validate=validate)
    return RunOutcome(
        trainer=trainer,
        best_params=model.model_config.model_dump(),
        results=report,
        trials=None,
        all_trial_results=[]
    )


def tune(
    model_class: type,
    search_space: Union[RecommenderConfig, dict],
    val_folds: Union[DataSet, List[DataSet]],
    test_fold: Optional[DataSet] = None,
    evaluator: Optional[Evaluator] = None,
    seed: int = 42,
    output_config: Optional[Union[OutputConfig, dict]] = None,
    on_trial: Optional[Callable[..., None]] = None
) -> RunOutcome:
    """Search the hyperparameters of a model on its validation folds, then train the
    best configuration on the test fold.

    The search space is written as in a configuration file: a list is a set of
    choices, `[distribution, ...]` a hyperopt distribution, and `meta` sets the search
    (`hyper_opt_alg`, `hyper_max_evals`, `validation_metric`). Fixed hyperparameters
    make a single trial.

    Args:
        model_class (type): The recommender class, e.g. `ItemKNN`.
        search_space (RecommenderConfig | dict): The hyperparameters to search, left
            as they are.
        val_folds (DataSet | List[DataSet]): The validation folds every configuration
            is trained and validated on (its results averaged over them).
        test_fold (DataSet, optional): The test fold, whose whole training set trains
            the best configuration (unless it is the training set of the single
            validation fold); None to keep the model of the best trial, with a single
            validation fold.
        evaluator (Evaluator, optional): The evaluator validating every configuration;
            without it, only the model's `meta.validation_metric` is computed.
        seed (int): The random seed of the models and of the search.
        output_config (OutputConfig | dict, optional): The folders to write to, needed only
            to save recommendations or weights.
        on_trial (Callable, optional): Called after every configuration with its
            `trial_index`, `hyperparams`, `objective` and `payload`.

    Returns:
        RunOutcome: The trained model of the best configuration (`outcome.model`),
            its hyperparameters (`best_params`) and results, and the trials of the search.

    Raises:
        ValueError: Without a test fold, with several validation folds.
        RuntimeError: If every trial of the search failed.
    """
    val_folds = [val_folds] if isinstance(val_folds, DataSet) else list(val_folds)
    if test_fold is None and len(val_folds) > 1:
        raise ValueError("Several validation folds train several models: "
                         "give the test fold to train the best configuration on.")
    for fold in [*val_folds, test_fold]:
        if fold is not None:
            _with_protocol(fold)

    if isinstance(search_space, dict):
        model_config = recommender_config_class(model_class)(**search_space)
    else:
        model_config = search_space.model_copy(deep=True)

    coordinator = ModelCoordinator(
        model_class, model_config, val_folds, test_fold, evaluator, seed, output_config, on_trial
    )

    if not requires_hyperopt(model_config):
        results = coordinator.single()
        trainer = results.pop("trainer", None)
        best_params, trials = results["params"], None
    else:
        model_config.prepare_fields_for_search()
        tuning = HyperOptEngine(rstate=np.random.default_rng(seed)).optimize(
            coordinator=coordinator,
            model_config=model_config
        )
        if tuning.best_trial is None:
            raise RuntimeError(
                f"Every hyperparameter trial of {model_class.__name__} failed: no configuration to train."
            )
        results, best_params, trials = tuning.best_trial["result"], tuning.best_params, tuning.trials
        trainer = tuning.best_trainer

    if trainer is None:
        trainer = coordinator.train(best_params)

    return RunOutcome(
        trainer=trainer,
        best_params=best_params,
        results=results,
        trials=trials,
        all_trial_results=trials.results if trials is not None else []
    )


def evaluate(
    model: "AbstractRecommender",
    fold: DataSet,
    evaluator: Optional[Evaluator] = None,
    output_config: Optional[Union[OutputConfig, dict]] = None
) -> dict:
    """Test a model on a fold: the metrics of its recommendations and of its variants
    (`eval_variants`, e.g. AMF under attack), its recommendations written if it saves
    them (`meta.save_recs`).

    Args:
        model (AbstractRecommender): The model, trained (`outcome.model`).
        fold (DataSet): The fold to test on; without an evaluation protocol it gets the
            default one (`EvalProtocol(fold)`).
        evaluator (Evaluator, optional): Computes the metrics; without it, only the
            model's `meta.validation_metric` is computed.
        output_config (OutputConfig | dict, optional): The folders to write to, needed only
            to save the recommendations.

    Returns:
        dict: The report of the test (`evaluation_report`): the model's `name` and
            `params`, its `test_results` and `test_statistical_results` by cutoff and,
            if any, its `test_variant_results`.

    Raises:
        ValueError: If the model saves its recommendations, without `output_config`.
    """
    if model.model_config.meta.save_recs and output_config is None:
        raise ValueError(f"{model.name} saves its recommendations (`save_recs`): "
                         f"give the folders to write them to (`output_config`).")
    _with_protocol(fold)
    evaluator = evaluator if evaluator is not None else default_evaluator(model)
    output_config = as_config(OutputConfig, output_config) if output_config is not None else None
    results, variant_results = score_model(model, fold, evaluator, output_config)
    return evaluation_report(model.run_name, model.model_config.model_dump(), results, "test", variant_results)


def _with_protocol(fold: DataSet):
    """Attach the default evaluation protocol to a fold that has none."""
    if not fold.has_protocol:
        fold.protocol = EvalProtocol(fold)


def run_restore(
    main_data: DataSet,
    config: ExperimentConfig,
    model_config: RecommenderConfig,
    model_name: str,
    evaluator: Evaluator
) -> RunOutcome:
    """Build a model on a test fold with the weights it was saved with
    (`meta.save_weights`), in place of its training (`meta.restore`): the weights are
    read from the experiment's weights folder, under the name the model was trained with.

    Args:
        main_data (DataSet): The test fold.
        config (ExperimentConfig): Experiment configuration.
        model_config (RecommenderConfig): Configuration of the model, with fixed
            hyperparameters.
        model_name (str): Name of the model.
        evaluator (Evaluator): The evaluator of the experiment, which tests the model.

    Returns:
        RunOutcome: The trainer of the restored model, without a loss.

    Raises:
        FileNotFoundError: If no weights of the model are in the weights folder.
        ValueError: If the weights were trained on other users or items.
    """
    model = build_model(
        model_registry.get_class(model_name), model_config.model_copy(deep=True), main_data, config.random_seed
    )

    # The trainer normalizes the configuration as when the weights were saved (e.g. the
    # epochs of a traditional model), so that the model gets the name it was saved with
    trainer = get_trainer(model)(model, evaluator=evaluator, output_config=config.output)
    reader = Reader()
    folder = config.output.weights
    name = model_file_name(trainer.name)
    ext = model.model_config.meta.model_reader.ext
    path = reader.find_file(folder, name, ext=ext)
    if not path:
        raise FileNotFoundError(f"No weights '{name}' of {model_name} in folder '{folder}' "
                                f"to restore: save them first, training it with `meta.save_weights`.")
    model.load_checkpoint(reader.read_model(path=path, ext=ext), source=path)

    params = model.model_config.model_dump()
    return RunOutcome(
        trainer=trainer,
        best_params=params,
        results={"name": trainer.name, "params": params, "loss": None},
        trials=None,
        all_trial_results=[]
    )


def run_fold(
    val_data: List[DataSet],
    main_data: DataSet,
    config: ExperimentConfig,
    model_config: RecommenderConfig,
    model_name: str,
    test_fold_index: int,
    evaluator: Evaluator
) -> RunOutcome:
    """Train a configured model on a test fold: a model to restore is built with its
    saved weights (`run_restore`), any other is tuned on the validation folds (`tune`,
    a single trial with fixed hyperparameters) and trained on the test fold.

    Args:
        val_data (List[DataSet]): The validation folds of the test fold.
        main_data (DataSet): The test fold.
        config (ExperimentConfig): Experiment configuration.
        model_config (RecommenderConfig): Configuration of the model.
        model_name (str): Name of the model.
        test_fold_index (int): Index of the test fold.
        evaluator (Evaluator): The evaluator of the experiment, shared by every trainer:
            it validates the configurations and, through the trainer of the outcome,
            tests the best one (`evaluate(outcome.model, main_data, evaluator)`).

    Returns:
        RunOutcome: The trainer of the best model, and its results.
    """
    if model_config.meta.restore:
        return run_restore(main_data, config, model_config, model_name, evaluator)
    return tune(
        model_registry.get_class(model_name),
        model_config,
        val_data,
        main_data,
        evaluator=evaluator,
        seed=config.random_seed,
        output_config=config.output,
        # Every configuration gets its own W&B run
        on_trial=partial(
            wandb_logger.log_trial, config=config, model_name=model_name, test_fold_index=test_fold_index
        )
    )
