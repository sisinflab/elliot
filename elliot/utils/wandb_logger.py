"""
Optional Weights & Biases tracking.

An experiment is tracked inside `tracking(config, config_path)`, which logs in (online
mode), groups the runs of the experiment and, at its end, logs a summary run comparing
the best test results of every model. Within it:
- every configuration trained on a test fold gets its own run (`log_trial`), with its
  training and validation trends averaged over the validation folds: every trial of a
  hyperparameter search, and the single configuration of a model with fixed
  hyperparameters;
- `collect_best_model_result` collects the best test results of a model for the summary.
Outside it, or with W&B disabled, every function is a no-op.
"""

from __future__ import annotations

import json
import os
import platform
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Literal

from elliot.utils import logging


@dataclass
class _WandBState:
    mode: Optional[Literal["online", "offline", "disabled"]] = None
    project: Optional[str] = None
    experiment_group: Optional[str] = None
    summary_rows: list = None
    summary_metric_keys: set = None


STATE = _WandBState()


def _sanitize(value: Any) -> Any:
    """Convert values to W&B-safe primitives for logging.

    Primitive values are returned unchanged. Non-primitive values are
    serialized to JSON when possible, with a final string fallback to avoid
    runtime failures during logging.

    Args:
        value (Any): Value to sanitize before logging.

    Returns:
        Any: A W&B-compatible value (primitive or stringified representation).
    """

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return json.dumps(value, ensure_ascii=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _timestamp() -> str:
    """Return a UTC timestamp string used to build unique W&B names.

    Returns:
        str: Timestamp in the format YYYYMMDD-HHMMSS.
    """

    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _top_k(config) -> int:
    """The length of the recommendation lists of the experiment: `evaluation.top_k`,
    or its largest cutoff."""
    evaluation = config.evaluation
    return evaluation.top_k if evaluation.top_k is not None else max(evaluation.cutoffs or [10])


def _base_name(config) -> str:
    """Build the base name used for W&B run and group naming.

    If a custom run prefix/name is provided in the W&B config, it is used;
    otherwise the default pattern ``elliot-{dataset}`` is applied.

    Args:
        config (ExperimentConfig): Experiment configuration namespace.

    Returns:
        str: Base name for W&B run/group identifiers.
    """

    custom_name = getattr(config.wandb, "run_prefix", None)
    if isinstance(custom_name, str):
        custom_name = custom_name.strip() or None
    return custom_name or f"elliot-{config.dataset}"


def _slugify(value: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.=@")
    return "".join(ch if ch in allowed else "-" for ch in value)


def _trial_hparams_label(hyperparams: Optional[dict], max_len: int = 120) -> str:
    # No sampled hyperparameters: the configuration of a model with fixed ones
    if not isinstance(hyperparams, dict) or not hyperparams:
        return "fixed"
    parts = []
    for key in sorted(hyperparams.keys()):
        value = hyperparams.get(key)
        parts.append(f"{key}={value}")
    label = "__".join(parts)
    label = _slugify(label)
    if len(label) > max_len:
        return label[:max_len]
    return label


def _setup_metrics(wandb):
    """Reserved hook for metric setup."""
    return None


def _collect_system_metrics() -> dict:
    metrics = {}

    # 1) Cross-platform baseline via psutil (macOS/Linux/Windows).
    try:
        import psutil

        process = psutil.Process(os.getpid())
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()

        metrics["system.cpu"] = float(psutil.cpu_percent(interval=None))
        metrics["system.memory"] = float(vm.percent)
        metrics["system.memory.usedGB"] = float(vm.used / (1024 ** 3))
        metrics["system.memory.availableGB"] = float(vm.available / (1024 ** 3))
        metrics["system.swap"] = float(swap.percent)
        metrics["proc.memory.rssMB"] = float(process.memory_info().rss / (1024 ** 2))
        metrics["proc.cpu"] = float(process.cpu_percent(interval=None))
        metrics["proc.cpu.threads"] = int(process.num_threads())
        metrics["system.disk"] = float(psutil.disk_usage("/").percent)
        return metrics
    except Exception:
        pass

    # 2) Fallback when psutil is unavailable.
    try:
        cpu_count = os.cpu_count() or 1
        load_avg_1m = os.getloadavg()[0]
        metrics["system.cpu"] = float((load_avg_1m / cpu_count) * 100.0)
    except Exception:
        pass

    try:
        total_pages = os.sysconf("SC_PHYS_PAGES")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_bytes = float(total_pages * page_size)
        avail_bytes = float(avail_pages * page_size)
        used_bytes = max(total_bytes - avail_bytes, 0.0)
        metrics["system.memory"] = float((used_bytes / total_bytes) * 100.0) if total_bytes else 0.0
        metrics["system.memory.usedGB"] = used_bytes / (1024 ** 3)
        metrics["system.memory.availableGB"] = avail_bytes / (1024 ** 3)
    except Exception:
        pass

    # 3) Optional NVIDIA GPU telemetry.
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            for gpu_id in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                metrics[f"system.gpu.{gpu_id}.gpu"] = float(util.gpu)
                metrics[f"system.gpu.{gpu_id}.memory"] = float(util.memory)
                metrics[f"system.gpu.{gpu_id}.memoryAllocatedGB"] = float(mem.used / (1024 ** 3))
                metrics[f"system.gpu.{gpu_id}.memoryTotalGB"] = float(mem.total / (1024 ** 3))
                metrics[f"system.gpu.{gpu_id}.temp"] = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    # 4) Optional CUDA memory from torch (works even without pynvml).
    try:
        import torch

        if torch.cuda.is_available():
            for gpu_id in range(torch.cuda.device_count()):
                metrics[f"system.gpu.{gpu_id}.memoryAllocatedGB"] = float(
                    torch.cuda.memory_allocated(gpu_id) / (1024 ** 3)
                )
                metrics[f"system.gpu.{gpu_id}.memoryReservedGB"] = float(
                    torch.cuda.memory_reserved(gpu_id) / (1024 ** 3)
                )
    except Exception:
        pass

    # 5) Apple Silicon hint for runs on macOS where detailed GPU telemetry is unavailable.
    try:
        if platform.system().lower() == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
            metrics["system.gpu.0.backend"] = "mps"
    except Exception:
        pass

    return metrics


@contextmanager
def tracking(config, config_path: str = ""):
    """Track the experiment on W&B, as `config.wandb` says, for the duration of the
    block: on entering, log in (online mode) and group the runs of the experiment; on
    leaving without errors, log the summary run. The tracking state is reset in any case.

    Args:
        config (ExperimentConfig): Experiment configuration.
        config_path (str): Path of the configuration file, whose folder may hold the
            `.env` file with `WANDB_API_KEY`.
    """
    try:
        _start(config, config_path)
        yield
        _log_summary_table(config)
    finally:
        _reset()


def _enabled() -> bool:
    return STATE.mode in {"online", "offline"}


def _start(config, config_path: str):
    logger = logging.get_logger(__name__)
    STATE.mode = config.wandb.mode if config.wandb is not None else "disabled"
    if not _enabled():
        logger.info("W&B disabled by configuration")
        return

    STATE.project = config.wandb.project
    STATE.experiment_group = f"{_base_name(config)}-{_timestamp()}"
    STATE.summary_rows = []
    STATE.summary_metric_keys = set()
    if STATE.mode == "online":
        _login(config_path)
    logger.info(
        f"Weights & Biases tracking enabled in mode {STATE.mode}",
        extra={"context": {"project": STATE.project, "group": STATE.experiment_group}},
    )


def _reset():
    STATE.mode = None
    STATE.project = None
    STATE.experiment_group = None
    STATE.summary_rows = None
    STATE.summary_metric_keys = None


def _login(config_path: str):
    """Log in to W&B with `WANDB_API_KEY`, read from the environment or, failing that,
    from a `.env` file in the working directory or beside the configuration file."""
    import wandb

    if not _has_online_connectivity():
        raise RuntimeError(
            "W&B online mode requires internet connectivity: unable to reach api.wandb.ai:443."
        )

    if not os.environ.get("WANDB_API_KEY"):
        _load_dotenv(Path.cwd() / ".env")
        if config_path:
            _load_dotenv(Path(config_path).resolve().parent / ".env")

    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        raise RuntimeError("W&B online mode requires WANDB_API_KEY in the environment variables.")
    if not wandb.login(key=api_key):
        raise RuntimeError("W&B login failed with the provided WANDB_API_KEY.")

    logging.get_logger(__name__).info(
        "W&B online login successful", extra={"context": {"project": STATE.project}}
    )


def _has_online_connectivity(host: str = "api.wandb.ai", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _load_dotenv(dotenv_path: Path):
    """Set, from the `KEY=value` lines of a `.env` file, the environment variables not
    already set (a missing file is ignored)."""
    if not dotenv_path.is_file():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if not key:
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]

        os.environ.setdefault(key, value)


def log_trial(
    *,
    config,
    model_name: str,
    test_fold_index: int,
    trial_index: int,
    hyperparams: Optional[dict],
    objective: Optional[dict],
    payload: Optional[dict],
):
    """Log a configuration trained on a test fold to a dedicated W&B run, with its
    training and validation trends averaged over the validation folds: a trial of a
    hyperparameter search or, `hyperparams` None, the single configuration of a model
    with fixed hyperparameters.

    Logging is skipped when tracking is disabled.
    """

    if not _enabled():
        return

    metric = objective.get("metric") if objective else None
    k = objective.get("k") if objective else None
    metric_label = f"{metric}@{k}" if metric is not None and k is not None else None

    import wandb

    run_name = (
        f"{_base_name(config)}-{model_name}-fold{int(test_fold_index)+1}-trial{int(trial_index)}"
        f"-{_trial_hparams_label(hyperparams)}-{_timestamp()}"
    )
    run_config = {
        "dataset": config.dataset,
        "top_k": _top_k(config),
        "random_seed": config.random_seed,
        "model_name": model_name,
        "test_fold": int(test_fold_index) + 1,
        "trial_index": int(trial_index),
    }

    run = wandb.init(
        project=STATE.project,
        group=STATE.experiment_group,
        name=run_name,
        config=run_config,
        tags=[model_name, "trial"],
        job_type="trial",
        reinit=True,
        mode=STATE.mode
    )

    _setup_metrics(wandb)

    try:
        trend = payload.get("trend") if payload else None
        if isinstance(trend, dict):
            epochs = trend.get("epochs", [])
            train_losses = trend.get("train_loss", [])
            val_epochs = trend.get("val_epochs", [])
            val_losses = trend.get("val_loss", [])
            val_metrics = trend.get("val_metric", [])
            val_variant_metrics = trend.get("val_variant_metrics") or {}
            pretrain_epochs = trend.get("pretrain_epochs") or []
            pretrain_losses = trend.get("pretrain_loss") or []
            trend_metric_name = trend.get("val_metric_name") or metric_label

            train_map = {}
            for idx in range(max(len(epochs), len(train_losses))):
                step = int(epochs[idx]) if idx < len(epochs) and epochs[idx] is not None else idx + 1
                if idx < len(train_losses) and train_losses[idx] is not None:
                    train_map[step] = _sanitize(train_losses[idx])

            val_loss_map = {}
            val_metric_map = {}
            variant_map = {}
            for idx in range(max(len(val_epochs), len(val_losses), len(val_metrics))):
                step = int(val_epochs[idx]) if idx < len(val_epochs) and val_epochs[idx] is not None else idx + 1
                if idx < len(val_losses) and val_losses[idx] is not None:
                    val_loss_map[step] = _sanitize(val_losses[idx])
                if idx < len(val_metrics) and val_metrics[idx] is not None:
                    val_metric_map[step] = _sanitize(val_metrics[idx])
                for label, values in val_variant_metrics.items():
                    if idx < len(values) and values[idx] is not None:
                        variant_map.setdefault(step, {})[label] = _sanitize(values[idx])

            # Pretraining epochs are numbered apart: they share the steps of the training
            # ones, with their own x axis
            pretrain_map = {
                int(epoch): _sanitize(loss)
                for epoch, loss in zip(pretrain_epochs, pretrain_losses) if loss is not None
            }
            if pretrain_map:
                wandb.define_metric("pretrain/epoch")
                wandb.define_metric("pretrain/loss", step_metric="pretrain/epoch")

            all_steps = sorted(
                set(train_map.keys()) | set(val_loss_map.keys()) | set(val_metric_map.keys())
                | set(variant_map.keys()) | set(pretrain_map.keys())
            )
            for step in all_steps:
                point = {}
                if step in pretrain_map:
                    point["pretrain/epoch"] = step
                    point["pretrain/loss"] = pretrain_map[step]
                if step in train_map:
                    point["train/loss"] = train_map[step]
                if step in val_loss_map:
                    point["validation/loss"] = val_loss_map[step]
                if step in val_metric_map:
                    if trend_metric_name:
                        point[f"validation/{trend_metric_name}"] = val_metric_map[step]
                    else:
                        point["validation/metric"] = val_metric_map[step]
                for label, value in variant_map.get(step, {}).items():
                    point[f"validation/{label}/{trend_metric_name or 'metric'}"] = value

                point.update(_collect_system_metrics())
                if point:
                    wandb.log(point, step=step)
    finally:
        run.finish()


def _flatten_test_results(test_results: Optional[dict]) -> dict:
    """Flatten nested test metrics into ``metric@cutoff`` key-value pairs.

    Args:
        test_results (dict, optional): Nested test results as
            ``{cutoff: {metric_name: value}}``.

    Returns:
        dict: Flattened mapping as ``{f"{metric}@{cutoff}": value}``.
    """
    out = {}
    if not isinstance(test_results, dict):
        return out
    for cutoff, metrics in test_results.items():
        if not isinstance(metrics, dict):
            continue
        for metric_name, value in metrics.items():
            out[f"{metric_name}@{cutoff}"] = value
    return out


def _params_label(params: Optional[dict]) -> str:
    """Build a compact, human-readable label from selected model parameters.

    Internal/meta keys are skipped and only primitive values are included.
    The final string is truncated to avoid excessively long table row names.

    Args:
        params (dict, optional): Model parameter dictionary.

    Returns:
        str: Compact parameter label string.
    """
    if not isinstance(params, dict):
        return ""
    parts = []
    for key in sorted(params.keys()):
        if key in {"meta", "name", "best_iteration"}:
            continue
        value = params.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            parts.append(f"{key}={value}")
    label = ", ".join(parts)
    if len(label) > 180:
        return label[:177] + "..."
    return label


def collect_best_model_result(model_name: str, best_eval: Optional[dict], selected_test_fold: int):
    """Collect the best evaluation result of a model for final summary logging.

    The function stores one normalized row per model in in-memory summary
    buffers, to be later exported as a W&B comparison table.

    Collection is skipped when tracking mode is disabled or when the provided
    evaluation payload is invalid.

    Args:
        model_name (str): Name of the evaluated model.
        best_eval (dict, optional): Best evaluation payload returned by Elliot.
        selected_test_fold (int): 1-based index of the selected best test fold.
    """

    if not _enabled():
        return
    if not isinstance(best_eval, dict):
        return

    params = best_eval.get("params", {})
    flattened_metrics = _flatten_test_results(best_eval.get("test_results", {}))
    STATE.summary_metric_keys.update(flattened_metrics.keys())

    params_label = _params_label(params)
    row_name = model_name if not params_label else f"{model_name} | {params_label}"

    STATE.summary_rows.append(
        {
            "row_name": row_name,
            "model_name": model_name,
            "selected_test_fold": int(selected_test_fold),
            "evaluation_source": "elliot.test_results",
            "best_params": _sanitize(params),
            "metrics": flattened_metrics,
        }
    )


def _log_summary_table(config):
    """Log a final W&B comparison table with best test results per model.

    A dedicated summary run is created in the current experiment group, where
    a ``comparison/test_results_table`` artifact is logged with one row per
    selected best model result.

    Logging is skipped when tracking mode is disabled or when no summary rows
    were collected.

    Args:
        config (ExperimentConfig): Experiment configuration namespace.
    """

    if not _enabled() or not STATE.summary_rows:
        return

    import wandb

    run_name = f"{_base_name(config)}-summary-{_timestamp()}"
    run = wandb.init(
        project=STATE.project,
        group=STATE.experiment_group,
        name=run_name,
        config={
            "dataset": config.dataset,
            "top_k": _top_k(config),
            "random_seed": config.random_seed,
            "summary_type": "test_results_comparison",
        },
        tags=["summary", "comparison"],
        job_type="summary",
        reinit=True,
        mode=STATE.mode
    )
    try:
        metric_columns = sorted(STATE.summary_metric_keys)
        columns = ["row_name", "model_name", "selected_test_fold", "evaluation_source", "best_params"] + metric_columns
        table = wandb.Table(columns=columns)

        for row in STATE.summary_rows:
            values = [
                row["row_name"],
                row["model_name"],
                row["selected_test_fold"],
                row["evaluation_source"],
                row["best_params"],
            ]
            metric_values = [row["metrics"].get(metric_name) for metric_name in metric_columns]
            table.add_data(*(values + metric_values))

        wandb.log({"comparison/test_results_table": table})
        logging.get_logger(__name__).info(
            "Weights & Biases comparison table logged",
            extra={
                "context": {
                    "project": STATE.project,
                    "group": STATE.experiment_group,
                    "run_name": run_name,
                    "rows": len(STATE.summary_rows),
                    "metric_columns": len(metric_columns),
                }
            },
        )
    finally:
        run.finish()

