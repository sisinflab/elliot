from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import torch


_SUPPORTED_METRICS = (
    "Precision",
    "Recall",
    "HR",
    "MRR",
    "MAP",
    "MAR",
    "F1",
    "nDCG",
)
_LOWER_TO_CANONICAL = {name.lower(): name for name in _SUPPORTED_METRICS}


@dataclass(frozen=True)
class AcceleratedMetricsResult:
    results: Dict[str, float]
    user_results: Dict[str, Dict[Any, float]]
    users: int
    device: str


def supported_metric_names() -> List[str]:
    return list(_SUPPORTED_METRICS)


def canonical_metric_name(name: str) -> Optional[str]:
    return _LOWER_TO_CANONICAL.get(str(name).lower())


def is_supported_metric(name: str) -> bool:
    return canonical_metric_name(name) is not None


def is_accelerated(metric) -> bool:
    """Whether a metric is computed on tensors here: one of Elliot's own metrics with
    an accelerated implementation (never a user's metric, whatever its name)."""
    return (
        metric.name in _SUPPORTED_METRICS
        and type(metric).__name__ == metric.name
        and type(metric).__module__.startswith("elliot.evaluation.metrics.")
    )


def _resolve_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        name = str(requested).strip().lower()
        if name in {"gpu", "cuda"}:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if name in {"mps", "apple", "metal"}:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if name in {"cpu"}:
            return torch.device("cpu")
        return torch.device(name)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ensure_supported(metric_names: Iterable[str]) -> List[str]:
    canonical = []
    for metric in metric_names:
        parsed = canonical_metric_name(metric)
        if parsed is None:
            raise ValueError(f"Unsupported accelerated metric '{metric}'")
        if parsed not in canonical:
            canonical.append(parsed)
    return canonical


def _empty_result(
    metrics: List[str],
    users: List[Any],
    device: torch.device,
    return_user_metrics: bool,
) -> AcceleratedMetricsResult:
    results = {metric: float("nan") for metric in metrics}
    user_results = {metric: {} for metric in metrics} if return_user_metrics else {}
    return AcceleratedMetricsResult(
        results=results,
        user_results=user_results,
        users=len(users),
        device=str(device),
    )


@dataclass(frozen=True)
class AcceleratedInputs:
    """Per-user relevance of the recommendations, built once up to `max_cutoff` and
    sliced for every smaller cutoff (a cutoff's top-k is a prefix of the longer one).

    Attributes:
        users (List[Any]): Users with at least one relevant test item, in row order.
        gains (torch.Tensor): (users x max_cutoff) relevance gain of each recommended
            item (0 for non-relevant items and for padding past a short list).
        ideal_gains (torch.Tensor): (users x max_cutoff) relevant gains sorted in
            decreasing order, 0-padded.
        rel_count (torch.Tensor): Number of relevant test items per user.
        max_cutoff (int): Width of `gains` and `ideal_gains`.
        relevance_threshold (float): Threshold the gains were computed with.
        device (torch.device): Device holding the tensors.
    """
    users: List[Any]
    gains: torch.Tensor
    ideal_gains: torch.Tensor
    rel_count: torch.Tensor
    max_cutoff: int
    relevance_threshold: float
    device: torch.device


def prepare_accelerated_inputs(
    recommendations: Dict[Any, List[tuple]],
    test_data: Dict[Any, Dict[Any, float]],
    max_cutoff: int,
    relevance_threshold: float,
    device: Optional[str] = None,
) -> AcceleratedInputs:
    """Build the relevance tensors of `recommendations` up to `max_cutoff`, so that
    `compute_accelerated_metrics` can evaluate every cutoff <= `max_cutoff` on them.

    Args:
        recommendations (Dict[Any, List[tuple]]): Ranked (item, score) list per user.
        test_data (Dict[Any, Dict[Any, float]]): {item: rating} ground truth per user.
        max_cutoff (int): Largest cutoff the inputs will be evaluated at.
        relevance_threshold (float): Minimum rating for a test item to be relevant.
        device (str, optional): Device for the tensors. Defaults to the best available.

    Returns:
        AcceleratedInputs: The prepared inputs.
    """
    if max_cutoff <= 0:
        raise ValueError("Accelerated metrics require cutoff > 0.")

    target_device = _resolve_device(device)
    dtype = torch.float32 if target_device.type in {"cuda", "mps"} else torch.float64

    active_users = []
    flat_gains = []
    flat_ideal = []
    rel_counts = []

    for user, user_recs in recommendations.items():
        test_items = test_data.get(user)
        if not test_items:
            continue

        rel_gains = {
            item: float(2 ** (score - relevance_threshold + 1) - 1)
            for item, score in test_items.items()
            if score >= relevance_threshold
        }
        if not rel_gains:
            continue

        # Gains are >= 1 for relevant items, so hits are recovered as `gains > 0`
        top = user_recs[:max_cutoff]
        flat_gains.extend([rel_gains.get(item, 0.0) for item, _ in top])
        if len(top) < max_cutoff:
            flat_gains.extend([0.0] * (max_cutoff - len(top)))

        ideal = sorted(rel_gains.values(), reverse=True)[:max_cutoff]
        flat_ideal.extend(ideal)
        if len(ideal) < max_cutoff:
            flat_ideal.extend([0.0] * (max_cutoff - len(ideal)))

        active_users.append(user)
        rel_counts.append(float(len(rel_gains)))

    # Flat lists convert far faster than nested ones
    n_users = len(active_users)
    return AcceleratedInputs(
        users=active_users,
        gains=torch.tensor(flat_gains, dtype=dtype).view(n_users, max_cutoff).to(target_device),
        ideal_gains=torch.tensor(flat_ideal, dtype=dtype).view(n_users, max_cutoff).to(target_device),
        rel_count=torch.tensor(rel_counts, dtype=dtype).to(target_device),
        max_cutoff=max_cutoff,
        relevance_threshold=relevance_threshold,
        device=target_device,
    )


def compute_accelerated_metrics(
    recommendations: Dict[Any, List[tuple]],
    test_data: Dict[Any, Dict[Any, float]],
    cutoff: int,
    relevance_threshold: float,
    metric_names: Iterable[str],
    device: Optional[str] = None,
    return_user_metrics: bool = False,
    prepared: Optional[AcceleratedInputs] = None,
) -> AcceleratedMetricsResult:
    """Compute the supported metrics at `cutoff`, on GPU/MPS when available.

    Args:
        recommendations (Dict[Any, List[tuple]]): Ranked (item, score) list per user.
        test_data (Dict[Any, Dict[Any, float]]): {item: rating} ground truth per user.
        cutoff (int): Metric cutoff.
        relevance_threshold (float): Minimum rating for a test item to be relevant.
        metric_names (Iterable[str]): Metrics to compute.
        device (str, optional): Device to compute on. Defaults to the best available.
        return_user_metrics (bool): Whether to also return per-user values. Defaults to False.
        prepared (AcceleratedInputs, optional): Inputs already built from these
            `recommendations` and `test_data` (see `prepare_accelerated_inputs`), reused
            when they cover `cutoff` with the same threshold. Defaults to None.

    Returns:
        AcceleratedMetricsResult: The metric values.
    """
    if cutoff <= 0:
        raise ValueError("Accelerated metrics require cutoff > 0.")

    metrics = _ensure_supported(metric_names)

    if (
        prepared is None
        or prepared.max_cutoff < cutoff
        or prepared.relevance_threshold != relevance_threshold
    ):
        prepared = prepare_accelerated_inputs(
            recommendations, test_data, cutoff, relevance_threshold, device
        )

    target_device = prepared.device
    active_users = prepared.users

    if not active_users:
        return _empty_result(metrics, active_users, target_device, return_user_metrics)

    with torch.inference_mode():
        gains = prepared.gains[:, :cutoff]
        ideal_gains = prepared.ideal_gains[:, :cutoff]
        rel_count = prepared.rel_count
        dtype = gains.dtype
        hits = (gains > 0).to(dtype)

        ranks = torch.arange(1, cutoff + 1, dtype=dtype, device=target_device)
        discounts = 1.0 / torch.log2(torch.arange(2, cutoff + 2, dtype=dtype, device=target_device))

        cumulative_hits = torch.cumsum(hits, dim=1)
        hits_at_k = cumulative_hits[:, -1]

        precision = hits_at_k / float(cutoff)
        recall = hits_at_k / rel_count
        hr = (hits_at_k > 0).to(dtype)

        precision_prefix = cumulative_hits / ranks.unsqueeze(0)
        map_metric = precision_prefix.mean(dim=1)
        mar_metric = (cumulative_hits / rel_count.unsqueeze(1)).mean(dim=1)

        first_hit_idx = torch.argmax((hits > 0).to(torch.int64), dim=1) + 1
        has_hit = torch.any(hits > 0, dim=1)
        mrr = torch.where(has_hit, 1.0 / first_hit_idx.to(dtype), torch.zeros_like(precision))

        dcg = torch.sum(gains * discounts.unsqueeze(0), dim=1)
        idcg = torch.sum(ideal_gains * discounts.unsqueeze(0), dim=1)
        ndcg = torch.where(
            dcg > 0,
            dcg / torch.clamp(idcg, min=torch.finfo(dtype).eps),
            torch.zeros_like(dcg),
        )

        f1_den = precision + recall
        f1 = torch.where(f1_den > 0, 2.0 * precision * recall / f1_den, torch.zeros_like(f1_den))

        tensor_by_metric = {
            "Precision": precision,
            "Recall": recall,
            "HR": hr,
            "MRR": mrr,
            "MAP": map_metric,
            "MAR": mar_metric,
            "F1": f1,
            "nDCG": ndcg,
        }

        results = {
            metric: float(torch.mean(tensor_by_metric[metric]).detach().cpu().item())
            for metric in metrics
        }

        user_results: Dict[str, Dict[Any, float]] = {}
        if return_user_metrics:
            for metric in metrics:
                values = tensor_by_metric[metric].detach().cpu().tolist()
                user_results[metric] = {
                    user: float(value)
                    for user, value in zip(active_users, values)
                }

    return AcceleratedMetricsResult(
        results=results,
        user_results=user_results,
        users=len(active_users),
        device=str(target_device),
    )
