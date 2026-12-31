"""
The superclasses of the metrics, and the context they are computed in.

A metric is built once, with its parameters, and computed at every evaluation on the
recommendations of the eval rows and their `EvalContext`:

- `UserMetric`: a value per user (e.g. Precision, nDCG), averaged over the users; its
  values per user feed the significance tests.
- `SystemMetric`: a value over every recommendation at once (e.g. ItemCoverage).

Either may give several values (`compute` returning more names, e.g. REO per item group).
"""

from typing import Any, Dict, List, Tuple, Type
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from elliot.evaluation.popularity_utils import Popularity
from elliot.evaluation.relevance import Relevance

# Recommendations of the eval rows: {row: [(item, score), ...]}, best first, public ids
Recommendations = Dict[Any, List[Tuple[Any, float]]]


@dataclass(frozen=True)
class EvalContext:
    """What a metric may read besides the recommendations, at one evaluation.

    Attributes:
        cutoff (int): The length of the recommendation lists evaluated.
        relevance (Relevance): The ground truth of the eval rows (`relevance.get_test()`,
            {row: {item: rating}}), as binary (`relevance.binary_relevance`) or graded
            (`relevance.discounted_relevance`) relevance, above the relevance threshold.
        popularity (Popularity): The popularity of the items in the training set.
        train_data (Interactions): The training set of the fold (`get_dict()`:
            {user: {item: rating}}, public ids).
        num_users (int): The number of users of the training set.
        num_items (int): The number of items of the training set.
    """

    cutoff: int
    relevance: Relevance
    popularity: Popularity
    train_data: Any
    num_users: int
    num_items: int


class BaseMetric(ABC):
    """The base of every metric. Subclass `UserMetric` or `SystemMetric`, never this.

    Parameters are class-level annotated attributes, with their default (none if
    required), validated when the metric is built (`validate_params`): e.g.
    `beta: float = 1.0`. Flags that are not parameters stay unannotated.

    Class flags:
        higher_is_better (bool): Whether a higher value is a better one: model selection
            and early stopping maximize the metric, or minimize it. Defaults to True.
        needs_full_recommendations (bool): Whether the metric needs every item ranked,
            not only the top-k ones (e.g. error metrics on the scores). Defaults to False.
        uses_cutoff (bool): Whether the metric depends on the cutoff: one that does not
            is computed once per evaluation, its value repeated at every cutoff.
            Defaults to True.
    """

    higher_is_better = True
    needs_full_recommendations = False
    uses_cutoff = True

    def __init__(self, **params: Any):
        """Build the metric with its parameters.

        Args:
            **params (Any): Its parameters (the annotated attributes of its class).

        Raises:
            ValueError: If a parameter is unknown, missing, or of the wrong type.
        """
        for name, value in self.validate_params(params).items():
            setattr(self, name, value)

    @classmethod
    def validate_params(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate parameters against the annotated attributes of the metric's class.

        Args:
            params (dict): The parameters.

        Returns:
            dict: Every parameter, the missing ones at their default.

        Raises:
            ValueError: If a parameter is unknown, missing, or of the wrong type.
        """
        try:
            return _params_class(cls)(**params).model_dump()
        except ValidationError as error:
            raise ValueError(f"Invalid parameters of metric {cls.__name__}: {error}") from None

    @property
    def name(self) -> str:
        """The name of the metric in the results: its class name, unless its parameters
        tell instances apart (e.g. a clustering)."""
        return self.__class__.__name__

    @abstractmethod
    def eval(self, recommendations: Recommendations, context: EvalContext) -> float:
        """The value of the metric.

        Args:
            recommendations (Recommendations): The recommendations of the eval rows.
            context (EvalContext): The context of the evaluation.

        Returns:
            float: The value.
        """

    def compute(self, recommendations: Recommendations, context: EvalContext) -> Dict[str, float]:
        """The values of the metric by name: what the evaluator reads. A single one,
        `{name: eval(...)}`, unless overridden by a metric giving several.

        Args:
            recommendations (Recommendations): The recommendations of the eval rows.
            context (EvalContext): The context of the evaluation.

        Returns:
            Dict[str, float]: The values, by name.
        """
        return {self.name: float(self.eval(recommendations, context))}


class UserMetric(BaseMetric):
    """A metric with a value per user (eval row), averaged over the users (`aggregate`).

    A subclass implements `user_value`, computed for every user with at least one
    relevant item; it overrides `user_values` to compute them otherwise (e.g. all at
    once), and `aggregate` for a value that is not their mean (e.g. RMSE over every
    rating).
    """

    def user_value(self, user: Any, user_recs: List[Tuple[Any, float]], context: EvalContext) -> float:
        """The value of the metric for a user.

        Args:
            user (Any): The user (eval row).
            user_recs (List[Tuple[Any, float]]): Its recommendations, best first.
            context (EvalContext): The context of the evaluation.

        Returns:
            float: The value.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} implements neither `user_value` nor `user_values`."
        )

    def user_values(self, recommendations: Recommendations, context: EvalContext) -> Dict[Any, float]:
        """The value of the metric for every user with at least one relevant item.

        Args:
            recommendations (Recommendations): The recommendations of the eval rows.
            context (EvalContext): The context of the evaluation.

        Returns:
            Dict[Any, float]: The values, by user.
        """
        relevance = context.relevance.binary_relevance
        return {
            user: self.user_value(user, user_recs, context)
            for user, user_recs in recommendations.items()
            if relevance.get_user_rel(user)
        }

    def aggregate(
        self,
        user_values: Dict[Any, float],
        recommendations: Recommendations,
        context: EvalContext
    ) -> float:
        """The value of the metric from its values per user: their mean (NaN without
        users).

        Args:
            user_values (Dict[Any, float]): The values per user (per real user when the
                evaluator groups the eval rows of a user).
            recommendations (Recommendations): The recommendations of the eval rows.
            context (EvalContext): The context of the evaluation.

        Returns:
            float: The value.
        """
        return float(np.mean(list(user_values.values()))) if user_values else float("nan")

    def eval(self, recommendations: Recommendations, context: EvalContext) -> float:
        return self.aggregate(
            self.user_values(recommendations, context), recommendations, context
        )


class SystemMetric(BaseMetric):
    """A metric over every recommendation at once (e.g. a coverage, a concentration
    index), without values per user: it implements `eval`, or `compute` to give
    several values."""


@lru_cache(maxsize=None)
def _params_class(metric_class: Type[BaseMetric]) -> Type[BaseModel]:
    """The pydantic model of the parameters of a metric class: its annotated attributes
    and those of its bases, below `BaseMetric`."""
    fields = {}
    
    for klass in reversed(metric_class.__mro__):
        if (
            not (isinstance(klass, type) and issubclass(klass, BaseMetric)) 
            or klass in (BaseMetric, UserMetric, SystemMetric)
        ):
            continue
        for name, annotation in klass.__dict__.get("__annotations__", {}).items():
            if name.startswith("_"):
                continue
            default = getattr(metric_class, name, ...)
            fields[name] = (annotation, default)
    
    return create_model(
        f"{metric_class.__name__}Params",
        __config__=ConfigDict(extra="forbid", arbitrary_types_allowed=True),
        **fields
    )
