"""
Module description:

"""


from typing import Any, Dict, Optional, Union

import numpy as np
import hyperopt
from hyperopt import anneal

from elliot.utils.enums import ModelType


def get_trainer(model):
    """Return the trainer class of `model`, the one of its type (its training procedure).
    Trainers belong to the framework: models never define their own."""
    match model.__class__.type:
        case ModelType.ITERATIVE:
            return Trainer
        case ModelType.TRADITIONAL:
            return TraditionalTrainer
        case ModelType.GRADIENT:
            return GradientTrainer
        case ModelType.PRETRAIN:
            return PretrainTrainer
        case ModelType.GAN:
            return GANTrainer
        case _:
            raise ValueError(f"Unknown model type '{model.__class__.type}'")


def to_native(params: Dict[str, Any]) -> Dict[str, Any]:
    """Return `params` with every numpy scalar value converted to its Python equivalent."""
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in params.items()}


def patch_hyperopt():
    """Patch hyperopt in place. Idempotent: patched functions are applied only once."""
    _patch_anneal()


def hyperopt_rstate(
    rstate: Optional[np.random.Generator]
) -> Union[np.random.Generator, np.random.RandomState, None]:
    """Return the random state to hand `hyperopt.fmin`: `rstate` itself, a `Generator`,
    from hyperopt 0.2.7 on; before it, a `RandomState` seeded from `rstate`, which is
    what `fmin` drew its seeds from (with `randint`).

    Args:
        rstate (Optional[np.random.Generator]): The random state of the search, None
            for hyperopt's default.

    Returns:
        Union[np.random.Generator, np.random.RandomState, None]: The random state for
            `fmin`.
    """
    version = tuple(int(part) for part in hyperopt.__version__.split(".")[:3] if part.isdigit())
    if rstate is None or version >= (0, 2, 7):
        return rstate
    return np.random.RandomState(rstate.integers(2 ** 32 - 1))


def _patch_anneal():
    # hyperopt 0.2.7's `AnnealingAlgo.choose_ltv` casts a 1-element array with `int()`, an error
    # with numpy >= 2 (fixed in 0.3.0): replicate its single-draw branch, delegating the draw
    # itself as a sized one. On 0.3.0 this behaves exactly as the original
    original = anneal.AnnealingAlgo.choose_ltv
    if getattr(original, "_elliot_patched", False):
        return

    def choose_ltv(self, label, size):
        if size != 1:
            return original(self, label, size)
        tids = self.node_tids[label]
        for tid in self.best_tids:
            if tid in tids:
                return self.tid_losses_dct[tid], tid, self.node_vals[label][tids.index(tid)]
        loss, tid, val = original(self, label, (1,))
        self.best_tids.append(int(tid[0]))
        return loss, tid, val

    choose_ltv._elliot_patched = True
    anneal.AnnealingAlgo.choose_ltv = choose_ltv


from .early_stopping import EarlyStopping
from .trainer import (
    Trainer, TraditionalTrainer, GradientTrainer, PhasedTrainer, PretrainTrainer, GANTrainer
)
from .engine import HyperOptEngine, TuningResult
from .model_coordinator import ModelCoordinator
from .runner import (
    RunOutcome,
    train,
    tune,
    evaluate,
    run_restore,
    run_fold
)
from elliot.namespace import requires_hyperopt
