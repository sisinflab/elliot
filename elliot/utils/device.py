from typing import Optional
import os
import re
import torch

_DEVICE = None


def _auto_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _normalize_device_name(value):
    if value is None:
        return None
    name = str(value).strip().lower()
    if name in {"auto", ""}:
        return None
    if name in {"gpu", "cuda"}:
        return "cuda"
    if name in {"mps", "apple", "metal"}:
        return "mps"
    if name in {"cpu"}:
        return "cpu"
    return name


def set_device(requested=None):
    global _DEVICE
    env_value = os.environ.get("ELLIOT_DEVICE", None)
    name = _normalize_device_name(requested if requested is not None else env_value)
    if name is None:
        _DEVICE = _auto_device()
        return _DEVICE
    if name == "cuda":
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return _DEVICE
    if name == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            _DEVICE = torch.device("mps")
        else:
            _DEVICE = torch.device("cpu")
        return _DEVICE
    _DEVICE = torch.device(name)
    return _DEVICE


def get_device():
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = set_device(None)
    return _DEVICE


def configure_device(device: Optional[str] = None) -> torch.device:
    """Select the torch device of an experiment. `cuda:<n>` makes the n-th GPU the
    only one visible to CUDA (`CUDA_VISIBLE_DEVICES`), so that every computation,
    the accelerated metrics' included, runs on it as `cuda`; it must be selected before
    CUDA is first used.

    Args:
        device (str, optional): `auto`, `cpu`, `mps`, `cuda` or `cuda:<n>`. Defaults to
            the `ELLIOT_DEVICE` environment variable, or to the first available among
            CUDA, MPS and CPU.

    Returns:
        torch.device: The selected torch device.
    """
    gpu = re.fullmatch(r"cuda:(\d+)", str(device).strip().lower()) if device is not None else None
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.group(1)
        device = "cuda"
    return set_device(device)
