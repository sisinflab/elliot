"""
The evaluator: it collects the recommendations of a model on the eval rows of a fold and
computes their metrics, at every cutoff.
"""

import dataclasses
import math
from time import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from elliot.dataset import DataSet
from elliot.evaluation.metrics import BaseMetric, EvalContext, UserMetric
from elliot.evaluation.popularity_utils import Popularity
from elliot.evaluation.relevance import Relevance
from elliot.evaluation.accelerated_metrics import (
    compute_accelerated_metrics,
    is_accelerated,
    prepare_accelerated_inputs
)
from elliot.evaluation.protocol import collect, CollectedRecs
from elliot.namespace import EvaluationConfig, MetricConfig, as_config
from elliot.utils import logging, paused_gc
from elliot.utils.enums import SessionStrategy
from elliot.utils.device import get_device
from elliot.utils.registry import metric_registry


class Evaluator(object):
    """Evaluates models on the eval rows of a fold: `score` collects their
    recommendations (`collect`) and computes their metrics at every cutoff (`compute`).

    It receives only the evaluation settings, so it can be built without an experiment:
    `Evaluator(config.evaluation)` from a configuration, or
    `Evaluator(metrics=["nDCG", "Recall"], cutoffs=[10])` by hand. Anything with the
    `predict` of a model is scored as one (e.g. a `RecommendationFile`). Its metrics are
    built once, with their parameters, and computed at every evaluation.

    Args:
        evaluation_config (EvaluationConfig | dict, optional): The evaluation settings.
            Defaults to the ones `evaluation_options` give.
        metrics (list, optional): The metrics, in place of `evaluation_config.metrics`:
            names, or dicts with the name (`metric`) and the parameters of a metric
            (e.g. `{"metric": "DSC", "beta": 2}`). Defaults to nDCG when none is given.
        cutoffs (List[int], optional): The cutoffs, in place of
            `evaluation_config.cutoffs`. Defaults to `[evaluation_config.top_k]`, or `[10]`.
        **evaluation_options (Any): Other fields of `EvaluationConfig` (e.g. `top_k`,
            `relevance_threshold`), without `evaluation_config`.
    """

    evaluation_config: EvaluationConfig

    def __init__(
        self,
        evaluation_config: Optional[Union[EvaluationConfig, dict]] = None,
        *,
        metrics: Optional[List[Union[str, dict, MetricConfig]]] = None,
        cutoffs: Optional[List[int]] = None,
        **evaluation_options
    ):
        self.logger = logging.get_logger(self.__class__.__name__)

        if evaluation_config is not None and evaluation_options:
            raise ValueError("Give the evaluation settings either as `evaluation_config` or as keywords, not both.")
        evaluation_config = as_config(
            EvaluationConfig, evaluation_config if evaluation_config is not None else evaluation_options
        )
        updates = {}
        if metrics is not None:
            updates["metrics"] = list(metrics)
        if cutoffs is not None:
            updates["cutoffs"] = list(cutoffs)
        if updates:
            # Fields as they are (not dumped: excluded ones, e.g. readers, would be lost)
            fields = {name: getattr(evaluation_config, name) for name in EvaluationConfig.model_fields}
            evaluation_config = EvaluationConfig.model_validate({**fields, **updates})
        self.evaluation_config = evaluation_config

        # Lists as long as the largest cutoff, unless longer ones are requested
        top_k = self.evaluation_config.top_k
        self._k = self.evaluation_config.cutoffs or [top_k or 10]
        self._top_k = top_k if top_k is not None else max(self._k)

        self._rel_threshold = self.evaluation_config.relevance_threshold
        # Values per user are kept for the significance tests
        self._user_results = self.evaluation_config.paired_ttest or self.evaluation_config.wilcoxon_test

        # Every metric built once, with its parameters
        self._metrics: List[BaseMetric] = [
            metric_registry.get_class(metric.metric)(**metric.params)
            for metric in self.evaluation_config.metrics or [MetricConfig(metric="nDCG")]
        ]

        selected_device = str(get_device())
        configured_accelerate = self.evaluation_config.accelerate
        self._accelerate = (
            selected_device in {"cuda", "mps"}
            if configured_accelerate is None
            else bool(configured_accelerate)
        )
        self._accelerate_verify = self.evaluation_config.accelerate_verify
        self._accelerate_verify_once = self.evaluation_config.accelerate_verify_once
        self._accelerate_tolerance = self.evaluation_config.accelerate_tolerance
        self._accelerate_device = str(self.evaluation_config.accelerate_device or selected_device)
        self._accelerate_verified = False

        # Whether some metric needs every item ranked, not only the top-k ones
        self._needs_full_recommendations = any(metric.needs_full_recommendations for metric in self._metrics)
        for metric in self._metrics:
            if metric.needs_full_recommendations:
                self.logger.warning(f"Metric {metric.name} requires full length recommendations")

        self._data = None

    @property
    def cutoffs(self) -> List[int]:
        """The cutoffs the metrics are computed at."""
        return list(self._k)

    @property
    def metric_names(self) -> List[str]:
        """The names of the metrics, as in the results (without cutoff)."""
        return [metric.name for metric in self._metrics]

    @property
    def default_metric(self) -> str:
        """The first metric at the first cutoff (e.g. `nDCG@10`): the validation
        metric of a model that does not name one."""
        return f"{self._metrics[0].name}@{self._k[0]}"

    def _init_state(self, dataset):
        # The state of the fold the recommendations come from (its popularity)
        self._data = dataset
        self._pop = Popularity(dataset)

    def score(
        self,
        model,
        dataset: DataSet,
        label: str = "test",
        batch_size: Optional[int] = None,
        session_strategy: Optional[SessionStrategy] = None
    ) -> Tuple[CollectedRecs, dict]:
        """Score `model` on the eval rows of a fold and compute the metrics of its
        recommendations: the rows are requested to the fold's protocol
        (`dataset.protocol`) with the model's session strategy, its recommendations
        collected (`collect`) and evaluated (`compute`).

        Args:
            model (AbstractRecommender): The model, or anything with its `predict`.
            dataset (DataSet): The fold, its protocol attached (`dataset.protocol`).
            label (str): "val" or "test", the prefix of the results. Defaults to "test".
            batch_size (int, optional): Eval rows per batch. Defaults to the model's
                `eval_batch_size`, or its `batch_size` (1024 without a configuration).
            session_strategy (SessionStrategy, optional): How the eval rows are built
                (FLAT or SESSION_ONLY). Defaults to the model's `meta.session_strategy`
                (FLAT without a configuration, e.g. a `RecommendationFile`).

        Returns:
            Tuple[CollectedRecs, dict]: The recommendations and their results, by cutoff.
        """
        model_config = getattr(model, "model_config", None)
        if model_config is None:
            batch_size = batch_size or 1024
            session_strategy = session_strategy or SessionStrategy.FLAT
        else:
            batch_size = batch_size or model_config.eval_batch_size or model_config.batch_size
            session_strategy = session_strategy or model_config.meta.session_strategy
        dataloader = dataset.protocol.get_eval_dataloader(
            batch_size=batch_size,
            session_strategy=session_strategy
        )
        if isinstance(model, torch.nn.Module):
            model.eval()

        # Recs, ground truth and metric inputs are millions of small objects: pause the
        # cyclic GC while building them, or its full collections dominate eval time
        with paused_gc(), torch.no_grad():
            collected = collect(model, dataloader, dataset.protocol, self.get_needed_recommendations(dataset))
            results = self.compute(collected, dataset, label)
        return collected, results

    def score_variants(
        self,
        model,
        dataset: DataSet,
        label: str = "test",
        batch_size: Optional[int] = None,
        session_strategy: Optional[SessionStrategy] = None
    ) -> dict:
        """Score the variants of `model` (`AbstractRecommender.eval_variants`) on the
        eval rows of a fold, as `score` scores the model: before each one
        `model.set_eval_variant(name)`, after it `set_eval_variant(None)`, even on error.

        Args:
            model (AbstractRecommender): The model.
            dataset (DataSet): The fold, its protocol attached (`dataset.protocol`).
            label (str): "val" or "test", the prefix of the results. Defaults to "test".
            batch_size (int, optional): Eval rows per batch, as in `score`.
            session_strategy (SessionStrategy, optional): As in `score`.

        Returns:
            dict: The results of every variant, by name and cutoff (`{name: {k:
                {metric: value}}}`); empty if the model has none.
        """
        results_key = f"{label}_results"
        variant_results = {}
        for name in model.eval_variants():
            model.set_eval_variant(name)
            try:
                _, results = self.score(
                    model, dataset, label=label, batch_size=batch_size, session_strategy=session_strategy
                )
            finally:
                # The model scores as itself again, whatever happened
                model.set_eval_variant(None)
            variant_results[name] = {k: result[results_key] for k, result in results.items()}
        return variant_results

    def compute(self, collected: CollectedRecs, dataset: DataSet, label: str = "test") -> dict:
        """Compute the metrics of the recommendations collected over the eval rows of
        a fold, at every cutoff.

        Args:
            collected (CollectedRecs): The recommendations (`collect`).
            dataset (DataSet): The fold they were collected on.
            label (str): "val" or "test", the prefix of the results. Defaults to "test".

        Returns:
            dict: The results, by cutoff (`{k: {"<label>_results": {metric: value},
                "<label>_statistical_results": {...}}}`).
        """

        if dataset is None:
            raise ValueError("Argument `dataset` cannot be None")

        if self._data is not dataset:
            self._init_state(dataset)

        recommendations = collected.recs
        eval_data = collected.ground_truth
        self._row_owner_map = collected.owner_map
        self._multi_row = self._row_owner_map is not None

        if not eval_data:
            return {k: {f"{label}_results": None, f"{label}_statistical_results": None} for k in self._k}

        num_users, num_items = self._data.train_set.dims
        context = EvalContext(
            cutoff=self._k[0],
            relevance=Relevance(eval_data, self._rel_threshold),
            popularity=self._pop,
            train_data=self._data.train_set,
            num_users=num_users,
            num_items=num_items
        )

        # Accelerated metrics read relevance tensors built once, at the largest
        # cutoff, and sliced for every cutoff
        accel_inputs = None
        if self._accelerate and any(map(is_accelerated, self._metrics)):
            try:
                accel_inputs = prepare_accelerated_inputs(
                    recommendations=recommendations,
                    test_data=eval_data,
                    max_cutoff=max(self._k),
                    relevance_threshold=self._rel_threshold,
                    device=self._accelerate_device or str(get_device()),
                )
            except Exception:
                # Left to `_compute_at`, which logs it and falls back to the metrics
                pass

        # Values of the metrics independent of the cutoff, computed at the first one
        cutoff_free = {}
        result_dict = {}
        for k in self._k:
            results, user_results = self._compute_at(
                recommendations, eval_data, dataclasses.replace(context, cutoff=k), label, accel_inputs, cutoff_free
            )
            result_dict[k] = {
                f"{label}_results": results,
                f"{label}_statistical_results": user_results,
            }

        return result_dict

    def _aggregate_rows_to_users(self, per_entity_values):
        """Group per-(virtual eval-row) metric values by their real owning
        user and average within each user, so the final scalar (and any
        per-user statistical results) are computed per user, not per row."""
        if not per_entity_values:
            return per_entity_values

        grouped = {}
        for row_id, value in per_entity_values.items():
            owner = self._row_owner_map.get(row_id, row_id)
            grouped.setdefault(owner, []).append(value)

        return {owner: float(np.mean(values)) for owner, values in grouped.items()}

    def _metric_values(
        self,
        metric: BaseMetric,
        recommendations: dict,
        context: EvalContext
    ) -> Tuple[Dict[str, float], Optional[Dict[Any, float]]]:
        """The values of a metric, and its values per user (None for a `SystemMetric`):
        those of a `UserMetric` per real user (its eval rows averaged), their aggregate
        its value."""
        if not isinstance(metric, UserMetric):
            return metric.compute(recommendations, context), None
        user_values = metric.user_values(recommendations, context)
        if self._multi_row:
            user_values = self._aggregate_rows_to_users(user_values)
        return {metric.name: float(metric.aggregate(user_values, recommendations, context))}, user_values

    def _compute_at(self, recommendations, eval_data, context, label, accel_inputs, cutoff_free):
        """The results of every metric at the cutoff of `context`, and the values per
        user of the `UserMetric`s (when significance tests need them, or rows are
        grouped by user)."""
        eval_start_time = time()

        accelerated = self._accelerated_values(recommendations, eval_data, context, label, accel_inputs)

        results = {}
        user_results = {}
        for metric in self._metrics:
            if metric in accelerated:
                values, user_values = accelerated[metric]
            elif not metric.uses_cutoff and metric in cutoff_free:
                values, user_values = cutoff_free[metric]
            else:
                values, user_values = self._metric_values(metric, recommendations, context)
                if not metric.uses_cutoff:
                    cutoff_free[metric] = values, user_values
            results.update(values)
            if self._user_results and user_values is not None:
                user_results[metric.name] = user_values

        if accelerated and not self._multi_row and self._should_verify_accelerated():
            # The accelerated-vs-legacy cross-check compares flat per-row
            # means; it doesn't apply once eval rows are aggregated to
            # per-user values first, so it's skipped for multi-row evaluation.
            self._verify_accelerated_results(list(accelerated), recommendations, context, results, user_results)

        self.logger.info("")
        self.logger.info(f"{label} Evaluation results")
        self.logger.info(f"Cut-off: {context.cutoff}")
        self.logger.info(f"Eval Time: {time() - eval_start_time}")
        self.logger.info("Results")
        for name, value in results.items():
            self.logger.info(f"{name}\t{round(value, 5)}")

        return results, user_results

    def _accelerated_values(self, recommendations, eval_data, context, label, accel_inputs) -> dict:
        """The values of the metrics computed on tensors (`is_accelerated`), by metric:
        none when acceleration is off, or failed (the metrics then compute them)."""
        metrics = [metric for metric in self._metrics if self._accelerate and is_accelerated(metric)]
        if not metrics:
            return {}
        names = [metric.name for metric in metrics]
        try:
            accel = compute_accelerated_metrics(
                recommendations=recommendations,
                test_data=eval_data,
                cutoff=context.cutoff,
                relevance_threshold=self._rel_threshold,
                metric_names=names,
                device=self._accelerate_device or str(get_device()),
                return_user_metrics=self._user_results or self._multi_row,
                prepared=accel_inputs,
            )
        except Exception as ex:
            self.logger.warning(
                "Accelerated metric evaluation failed, falling back to legacy pipeline",
                extra={"context": {"error": str(ex)}}
            )
            return {}

        self.logger.info(
            "Accelerated simple metrics enabled",
            extra={"context": {"phase": label, "device": accel.device, "users": accel.users, "metrics": names}}
        )
        values = {}
        for metric in metrics:
            user_values = accel.user_results.get(metric.name) if (self._user_results or self._multi_row) else None
            if self._multi_row:
                # Per eval row here: the value is the mean over the real users of the
                # mean of their rows, not the flat mean over the rows
                user_values = self._aggregate_rows_to_users(user_values)
                value = float(np.mean(list(user_values.values()))) if user_values else float("nan")
            else:
                value = accel.results[metric.name]
            values[metric] = {metric.name: value}, user_values
        return values

    def _should_verify_accelerated(self) -> bool:
        if not self._accelerate_verify:
            return False
        if self._accelerate_verify_once and self._accelerate_verified:
            return False
        return True

    def _verify_accelerated_results(self, metrics, recommendations, context, scalar_results, user_results):
        """Check the accelerated values against those the metrics compute, keeping the
        latter where they differ."""
        mismatch_found = False
        for metric in metrics:
            values, legacy_user = self._metric_values(metric, recommendations, context)
            legacy_value = values[metric.name]

            if not self._is_close(scalar_results.get(metric.name), legacy_value):
                mismatch_found = True
                self.logger.error(
                    "Accelerated metric mismatch, using legacy value",
                    extra={"context": {
                        "metric": metric.name,
                        "accelerated": scalar_results.get(metric.name),
                        "legacy": legacy_value,
                        "tolerance": self._accelerate_tolerance,
                    }}
                )
                scalar_results[metric.name] = legacy_value

            if self._user_results and not self._is_user_metric_close(user_results.get(metric.name, {}), legacy_user):
                mismatch_found = True
                self.logger.error(
                    "Accelerated user-wise metric mismatch, using legacy values",
                    extra={"context": {"metric": metric.name}}
                )
                user_results[metric.name] = legacy_user

        self._accelerate_verified = not mismatch_found

    def _is_user_metric_close(self, left, right) -> bool:
        if set(left.keys()) != set(right.keys()):
            return False
        return all(self._is_close(left[u], right[u]) for u in left.keys())

    def _is_close(self, left, right) -> bool:
        if left is None or right is None:
            return False
        if isinstance(left, np.generic):
            left = left.item()
        if isinstance(right, np.generic):
            right = right.item()
        try:
            if np.isnan(left) and np.isnan(right):
                return True
        except TypeError:
            return False
        return math.isclose(
            float(left),
            float(right),
            rel_tol=self._accelerate_tolerance,
            abs_tol=self._accelerate_tolerance
        )

    def get_needed_recommendations(self, dataset: DataSet) -> int:
        """The length of the recommendation lists to collect on a fold: every item
        if some metric needs full recommendations, `top_k` otherwise.

        Args:
            dataset (DataSet): The evaluated fold.

        Returns:
            int: The number of recommendations per eval row.
        """
        if self._needs_full_recommendations:
            return dataset.train_set.dims[1]
        return self._top_k
