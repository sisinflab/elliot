import os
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


def configure_device(config):
    """Select the devices of an experiment: the GPU visible to CUDA (`gpu`), then the
    torch device (`device`, or `torch_device`; `ELLIOT_DEVICE` or auto-detection if
    neither is set).

    Args:
        config (ExperimentConfig): Experiment configuration.

    Returns:
        torch.device: The selected torch device.
    """
    if config.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config.gpu)
    return set_device(config.device or config.torch_device)
