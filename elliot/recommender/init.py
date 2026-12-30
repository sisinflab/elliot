import numpy as np
import torch
from torch import nn
from torch.nn.init import xavier_normal_, xavier_uniform_, zeros_, normal_, uniform_


def _zero_padding_row(module: nn.Embedding):
    """Re-zero the padding row overwritten by a full-matrix init.

    The padding row gets no gradient, so a random init would stay a fixed
    vector inside every padded sequence (as `nn.Embedding.reset_parameters` does).
    """
    if module.padding_idx is not None:
        with torch.no_grad():
            module.weight[module.padding_idx].zero_()


def zeros_init(module):
    if isinstance(module, nn.Embedding):
        zeros_(module.weight.data)
    elif isinstance(module, np.ndarray):
        module.fill(0.0)


def normal_init(module, mean=0.0, std=0.1):
    if isinstance(module, nn.Embedding):
        normal_(module.weight.data, mean=mean, std=std)
        _zero_padding_row(module)
    elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        normal_(module.weight.data, mean=mean, std=std)
        if module.bias is not None:
            zeros_(module.bias.data)
    elif isinstance(module, nn.Parameter):
        normal_(module.data, mean=mean, std=std)
    elif isinstance(module, np.ndarray):
        module[:] = np.random.normal(loc=mean, scale=std, size=module.shape)


def uniform_init(module, low=0.0, high=1.0):
    if isinstance(module, nn.Embedding):
        uniform_(module.weight.data, a=low, b=high)
        _zero_padding_row(module)
    elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        uniform_(module.weight.data, a=low, b=high)
        if module.bias is not None:
            zeros_(module.bias.data)
    elif isinstance(module, nn.Parameter):
        uniform_(module.data, a=low, b=high)
    elif isinstance(module, np.ndarray):
        module[:] = np.random.uniform(low=low, high=high, size=module.shape)


def xavier_normal_init(module):
    if isinstance(module, nn.Embedding):
        xavier_normal_(module.weight.data)
        _zero_padding_row(module)
    elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        xavier_normal_(module.weight.data)
        if module.bias is not None:
            zeros_(module.bias.data)
    elif isinstance(module, nn.Parameter):
        xavier_normal_(module.data)
    elif isinstance(module, np.ndarray):
        module[:] = xavier_init(module.shape, init=np.random.normal)


def xavier_uniform_init(module):
    if isinstance(module, nn.Embedding):
        xavier_uniform_(module.weight.data)
        _zero_padding_row(module)
    elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        xavier_uniform_(module.weight.data)
        if module.bias is not None:
            zeros_(module.bias.data)
    elif isinstance(module, nn.Parameter):
        xavier_uniform_(module.data)
    elif isinstance(module, np.ndarray):
        module[:] = xavier_init(module.shape, init=np.random.uniform)


def xavier_init(shape, init=np.random.normal, fan_in=None, fan_out=None, gain=1.0, dtype=np.float32):
    if fan_in is None or fan_out is None:
        if len(shape) < 2:
            raise ValueError("Both `fan_in` and `fan_out` are required with `shape` length less than 2.")
        fan_out = shape[0]
        fan_in = shape[1]
    limit = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return init(-limit, limit, size=shape).astype(dtype)
