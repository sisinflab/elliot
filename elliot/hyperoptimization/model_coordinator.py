"""
Module description:

"""


from typing import Callable, List, Optional, Union
import numpy as np
import time
from hyperopt import STATUS_OK
from pydantic import BaseModel, TypeAdapter

from elliot.dataset import DataSet
from elliot.evaluation import Evaluator
from elliot.evaluation.metrics import canonical_metric_name, is_minimized
from elliot.hyperoptimization import get_trainer
from elliot.namespace import OutputConfig, RecommenderConfig, split_metric
from elliot.result_handler import aggregate_val_folds_results
from elliot.utils import logging


def build_model(model_class, model_config, fold, seed: int):
    """Build a model of `model_class` with the hyperparameters `model_config` on the training
    data of `fold`: its interactions, sessions and side information.

    Args:
        model_class (type): The recommender class.
        model_config (RecommenderConfig | dict): Its hyperparameters, with fixed values.
        fold (DataSet): The fold the model trains on.
        seed (int): The random seed.

    Returns:
        AbstractRecommender: The model, not trained yet.
    """
    return model_class(
        model_config=model_config,
        seed=seed,
        interactions=fold.train_set,
        sessions=fold.train_sessions,
        side_info=fold.side_info
    )


class ModelCoordinator(object):
    """Trains the configurations of a model on its validation folds, for the
    hyperparameter search (`objective`, the loss of a configuration to minimize) or for
    a model with fixed hyperparameters (`single`), and the best one on the whole
    training set of the test fold (`train`). It takes the arguments of the search, not
    the experiment configuration: `tune` builds it.
    """

    def __init__(
        self,
        model_class: type,
        model_config: RecommenderConfig,
        val_folds: List[DataSet],
        test_fold: Optional[DataSet] = None,
        evaluator: Optional[Evaluator] = None,
        seed: int = 42,
        output_config: Optional[Union[OutputConfig, dict]] = None,
        on_trial: Optional[Callable[..., None]] = None
    ):
        """
        Args:
            model_class (type): The recommender class.
            model_config (RecommenderConfig): Configuration of the model, a search space
                or fixed hyperparameters.
            val_folds (List[DataSet]): The validation folds, the configurations are
                trained and validated on.
            test_fold (DataSet, optional): The test fold, the best configuration is
                trained on (`train`); None to keep the model trained on the single
                validation fold.
            evaluator (Evaluator, optional): The evaluator given to every trainer.
            seed (int): The random seed of the models.
            output_config (OutputConfig | dict, optional): The folders the trainers write to.
            on_trial (Callable, optional): Called after every configuration with its
                `trial_index`, `hyperparams` (None for fixed hyperparameters),
                `objective` and `payload` (e.g. the W&B logging of an experiment).
        """
        self.logger = logging.get_logger(self.__class__.__name__)
        self.model_class = model_class
        self.model_config = model_config
        self.val_folds = val_folds
        self.test_fold = test_fold
        self.evaluator = evaluator
        self.seed = seed
        self.output_config = output_config
        self.on_trial = on_trial
        self.model_config_index = 0

    def run(self, args: Optional[dict] = None) -> dict:
        phase = "Exploration" if args is not None else "Training"
        model_config = self.model_config.model_copy(deep=True)

        if args is not None:
            self.logger.info("Hyperparameter tuning exploration:")
            for k, v in args.items():
                self.logger.info(f"{phase} for '{k}'. Value extracted: {v}")
            self._apply_params(model_config, args)

        internal_losses = []
        reports = []
        fold_trends = []

        # The trainer (its trained model) is kept only if it trained on the test fold's
        # own train (or there is no test fold); otherwise `train()` retrains it
        save_model = len(self.val_folds) == 1 and (
            self.test_fold is None or self.val_folds[0].train_set is self.test_fold.train_set
        )

        for val_index, val_fold in enumerate(self.val_folds):
            if args is not None:
                self.logger.info(f"{phase}: Hyperparameter exploration number {self.model_config_index + 1}")
            self.logger.info(f"{phase}: Train-Validation Fold number {val_index + 1}")

            model = build_model(self.model_class, model_config, val_fold, self.seed)
            trainer = self._trainer(model)

            tic = time.perf_counter()
            report = trainer.train(val_fold)
            toc = time.perf_counter()

            report["time"] = toc - tic
            reports.append(report)
            internal_losses.append(self._get_internal_loss(trainer))
            fold_trends.append(self._extract_fold_trend(trainer))

        self.model_config_index += 1

        aggregated_results = aggregate_val_folds_results(reports)
        aggregated_results["status"] = STATUS_OK

        objective = self._compute_objective(
            aggregated_results.get("val_results", {}),
            internal_losses,
            model_config
        )

        payload = {
            "loss": objective["loss"],
            "objective": objective["meta"],
            **aggregated_results
        }

        if save_model:
            payload["trainer"] = trainer

        if objective["meta"]["target"] == "validation_metric":
            metric = objective["meta"]["metric"]
            k = objective["meta"]["k"]
            if metric is not None and k in aggregated_results.get("val_results", {}):
                payload["val_metric"] = aggregated_results["val_results"][k].get(metric)

        trend = self._aggregate_fold_trends(fold_trends, objective["meta"])
        if trend:
            payload["trend"] = trend

        # Every configuration, a trial of a search as the single one of a model with
        # fixed hyperparameters
        if self.on_trial is not None:
            self.on_trial(
                trial_index=self.model_config_index,
                hyperparams=args,
                objective=objective["meta"],
                payload=payload,
            )

        return payload

    def objective(self, args):
        """
        This function respect the signature, and the return format required for HyperOpt optimization
        :param args: a Dictionary that contains the new hyper-parameter values that will be used in the current run
        :return: it returns a Dictionary with loss, and status being required by HyperOpt,
        and params, and results being required by the framework
        """
        return self.run(args)

    def single(self):
        """Train the fixed configuration of the model, as a single trial."""
        return self.run()

    def train(self, args):
        """Train the model with the hyperparameters `args` on the whole training set of
        the test fold, without validation, and return its trainer."""
        self.logger.info("Training on the test fold")

        model_config = self.model_config.model_copy(deep=True)
        self._apply_params(model_config, args)

        model = build_model(self.model_class, model_config, self.test_fold, self.seed)
        trainer = self._trainer(model)

        trainer.train(self.test_fold, validate=False)

        return trainer

    def _trainer(self, model):
        """The trainer of `model`, evaluating with the evaluator of the search and
        writing to its output folders."""
        return get_trainer(model)(model, evaluator=self.evaluator, output_config=self.output_config)

    @classmethod
    def _apply_params(cls, config: BaseModel, params: dict):
        """Overwrite `config` fields with `params`, merging nested configs in place.

        `params` may be a full `model_dump()` (where nested configs such as `meta`
        are plain dicts): assigning those dicts directly would replace the nested
        pydantic objects and drop their `exclude=True` fields.
        Values of declared fields are validated against their type, so that e.g. a
        float sampled by a q-distribution (`quniform`, ...) for an int field becomes an int.
        """
        fields = type(config).model_fields
        for k, v in params.items():
            current = getattr(config, k, None)
            if isinstance(current, BaseModel) and isinstance(v, dict):
                cls._apply_params(current, v)
            elif k in fields:
                setattr(config, k, TypeAdapter(fields[k].annotation).validate_python(v))
            else:
                setattr(config, k, v)

    def _get_internal_loss(self, model):
        losses = getattr(model, "_losses", None)
        if losses:
            return float(np.min(losses))
        get_loss = getattr(model, "get_loss", None)
        loss = get_loss() if callable(get_loss) else None
        return float(loss) if loss is not None else None

    @staticmethod
    def _safe_float(value):
        if value is None:
            return None
        try:
            casted = float(value)
        except (TypeError, ValueError):
            return None
        return casted if np.isfinite(casted) else None

    def _extract_fold_trend(self, trainer) -> dict:
        train_history = list(getattr(trainer, "_epoch_train_history", []) or [])
        validation_history = list(getattr(trainer, "_validation_history", []) or [])
        pretrain_history = list(getattr(trainer, "_pretrain_history", []) or [])
        train_points = []
        validation_points = []
        pretrain_points = [
            {"epoch": int(point["epoch"]), "pretrain_loss": self._safe_float(point.get("pretrain_loss"))}
            for point in pretrain_history if point.get("epoch") is not None
        ]

        for point in train_history:
            epoch = point.get("epoch")
            if epoch is None:
                continue
            train_points.append(
                {
                    "epoch": int(epoch),
                    "train_loss": self._safe_float(point.get("train_loss")),
                }
            )

        for point in validation_history:
            epoch = point.get("epoch")
            if epoch is None:
                continue
            validation_points.append(
                {
                    "epoch": int(epoch),
                    "val_metric": self._safe_float(point.get("val_metric")),
                    "val_loss": self._safe_float(point.get("val_loss")),
                    "variant_metrics": {
                        label: self._safe_float(value)
                        for label, value in (point.get("variant_metrics") or {}).items()
                    },
                }
            )

        return {"train": train_points, "validation": validation_points, "pretrain": pretrain_points}

    def _aggregate_fold_trends(self, fold_trends: list, objective_meta: dict) -> dict:
        if not fold_trends:
            return {}

        metric = objective_meta.get("metric")
        k = objective_meta.get("k")
        metric_name = f"{metric}@{k}" if metric is not None and k is not None else None

        bucket = {}
        val_bucket = {}
        pretrain_bucket = {}
        for fold_points in fold_trends:
            train_points = fold_points.get("train", []) if isinstance(fold_points, dict) else []
            validation_points = fold_points.get("validation", []) if isinstance(fold_points, dict) else []
            pretrain_points = fold_points.get("pretrain", []) if isinstance(fold_points, dict) else []

            for point in pretrain_points:
                if point.get("pretrain_loss") is not None:
                    pretrain_bucket.setdefault(point["epoch"], []).append(point["pretrain_loss"])

            for point in train_points:
                epoch = point.get("epoch")
                if epoch is None:
                    continue
                bucket.setdefault(epoch, {"train_loss": []})
                train_loss = point.get("train_loss")
                if train_loss is not None:
                    bucket[epoch]["train_loss"].append(train_loss)

            for point in validation_points:
                epoch = point.get("epoch")
                if epoch is None:
                    continue
                val_bucket.setdefault(epoch, {"val_metric": [], "val_loss": [], "variants": {}})
                val_metric = point.get("val_metric")
                val_loss = point.get("val_loss")
                if val_metric is not None:
                    val_bucket[epoch]["val_metric"].append(val_metric)
                if val_loss is not None:
                    val_bucket[epoch]["val_loss"].append(val_loss)
                for label, value in (point.get("variant_metrics") or {}).items():
                    if value is not None:
                        val_bucket[epoch]["variants"].setdefault(label, []).append(value)

        if not bucket and not val_bucket:
            return {}

        epochs = sorted(bucket.keys())
        val_epochs = sorted(val_bucket.keys())

        def avg_or_none(values):
            return float(np.mean(values)) if values else None

        train_loss = [avg_or_none(bucket[epoch]["train_loss"]) for epoch in epochs]
        val_metric_values = [avg_or_none(val_bucket[epoch]["val_metric"]) for epoch in val_epochs]
        val_loss_values = [avg_or_none(val_bucket[epoch]["val_loss"]) for epoch in val_epochs]

        trend = {
            "epochs": epochs,
            "train_loss": train_loss,
            "val_epochs": val_epochs,
            "val_metric": val_metric_values,
            "val_loss": val_loss_values,
            "val_metric_name": metric_name,
        }

        # The validation metric of every variant of the model, at the same epochs
        labels = sorted({label for epoch in val_epochs for label in val_bucket[epoch]["variants"]})
        if labels:
            trend["val_variant_metrics"] = {
                label: [avg_or_none(val_bucket[epoch]["variants"].get(label, [])) for epoch in val_epochs]
                for label in labels
            }

        # The loss of every pretraining epoch, numbered apart from the training ones
        if pretrain_bucket:
            pretrain_epochs = sorted(pretrain_bucket)
            trend["pretrain_epochs"] = pretrain_epochs
            trend["pretrain_loss"] = [avg_or_none(pretrain_bucket[epoch]) for epoch in pretrain_epochs]

        return trend

    def _compute_objective(self, val_results: dict, internal_losses: list, model_config: RecommenderConfig):
        target = model_config.meta.optimization_target

        internal_loss = None
        valid_internal = [l for l in internal_losses if l is not None and np.isfinite(l)]
        if valid_internal:
            internal_loss = float(np.average(valid_internal))

        if target == "internal_loss":
            loss = internal_loss if internal_loss is not None else np.inf
            meta = {
                "target": "internal_loss",
                "metric": None,
                "k": None,
                "direction": "minimize",
                "value": loss if np.isfinite(loss) else None,
            }
            return {"loss": loss, "meta": meta}

        metric, k = split_metric(model_config.meta.validation_metric)
        metric = canonical_metric_name(metric)
        metric_value = val_results[k].get(metric)

        if is_minimized(metric):
            loss = float(metric_value)
            direction = "minimize"
        else:
            loss = float(-metric_value)
            direction = "maximize"

        meta = {
            "target": target,
            "metric": metric,
            "k": k,
            "direction": direction,
            "value": metric_value,
        }
        return {"loss": loss, "meta": meta}

    # @staticmethod
    # def _std_results(results_list):
    #     ks = list(results_list[0].keys())
    #     eval_result_types = ["val_results"]
    #     metrics = list(results_list[0][ks[0]]["val_results"].keys())
    #     return {k: {type_: {metric: np.std([fold_result[k][type_][metric] for fold_result in results_list])
    #                         for metric in metrics}
    #                 for type_ in eval_result_types}
    #             for k in ks}