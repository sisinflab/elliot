import copy
import random
import time

import torch
import numpy as np
from collections.abc import Sized
from functools import cached_property
from typing import Callable, Optional, Tuple, Union, TYPE_CHECKING

from elliot.namespace import RecommenderConfig, OutputConfig, as_config, split_metric
from elliot.dataset import DataSet
from elliot.evaluation import Evaluator, default_evaluator, score_model
from elliot.evaluation.metrics import is_minimized
from elliot.hyperoptimization.early_stopping import EarlyStopping
from elliot.result_handler import evaluation_report
from elliot.utils.read import Reader
from elliot.utils.write import Writer
from elliot.utils import logging, require_memory

if TYPE_CHECKING:
    from elliot.recommender import AbstractRecommender


class Trainer:
    """Trains the models of one type (`ModelType`, see `get_trainer`). Trainers belong
    to the framework: a model only provides the steps its type asks for.

    This one trains `ModelType.ITERATIVE` models (numpy), which update themselves in
    `train_step` at every batch; the trainers of the other types derive from it.

    It receives only what it uses, so it can be built without an experiment:
    `get_trainer(model)(model, evaluator)`.

    Args:
        model (AbstractRecommender): The model to train, its hyperparameters (epochs,
            batch size, validation, early stopping, savings) in `model.model_config`.
        evaluator (Evaluator, optional): Computes the metrics of every evaluation.
            Defaults to nDCG at the model's validation cutoff, or at 10.
        output_config (OutputConfig | dict, optional): The folders the model's outputs (`meta.save_recs`,
            `meta.save_weights`, `meta.save_pretrained`) are written to; needed only
            by a model saving some.
    """

    model_config: RecommenderConfig
    model: "AbstractRecommender"

    # Whether the procedure pretrains the model, before its training: only then
    # its weights can be saved once pretrained, or loaded in place of the pretraining
    pretrains = False

    def __init__(
        self,
        model: "AbstractRecommender",
        evaluator: Optional[Evaluator] = None,
        output_config: Optional[Union[OutputConfig, dict]] = None,
        *args,
        **kwargs
    ):
        self.model_config = model.model_config
        self.model = model
        self.output_config = as_config(OutputConfig, output_config) if output_config is not None else None

        # Logger
        self.logger = logging.get_logger_model(self.model.name)
        self.model.logger = self.logger

        self.reader = Reader()
        self.writer = Writer()

        # Evaluator, and the validation metric: the evaluator's first one, if not named
        meta = self.model_config.meta
        self.evaluator = evaluator if evaluator is not None else default_evaluator(model)
        if not meta.validation_metric:
            meta.validation_metric = self.evaluator.default_metric
        self._val_metric, self._val_k = self._resolve_validation_metric(meta.validation_metric)
        meta.validation_metric = f"{self._val_metric}@{self._val_k}"
        self._minimize = is_minimized(self._val_metric)

        if self.model_config.epochs < self.model_config.meta.validation_rate:
            raise ValueError(f"The first validation epoch ({self.model_config.meta.validation_rate}) "
                             f"is later than the overall number of epochs ({self.model_config.epochs}).")

        if (meta.save_pretrained or meta.load_pretrained is not None) and not self.pretrains:
            raise ValueError(f"{self.model.name} has no pretraining: `save_pretrained` and "
                             f"`load_pretrained` only apply to models with one (e.g. AMF, IRGAN).")

        saved = [flag for flag in ("save_recs", "save_weights", "save_pretrained") if getattr(meta, flag)]
        if saved and output_config is None:
            raise ValueError(f"{self.model.name} saves its outputs ({', '.join(saved)}): "
                             f"give the trainer the folders to write them to (`output_config`).")

        # Evaluation batch size, set here since it is part of the name
        if self.model_config.eval_batch_size is None:
            self.model_config.eval_batch_size = self.model_config.batch_size

        # Early stopping
        self._early_stopping = EarlyStopping(self.model_config.early_stopping)

        # Set seed
        np.random.seed(self.model.seed)
        random.seed(self.model.seed)

    def _resolve_validation_metric(self, validation_metric: str) -> Tuple[str, int]:
        """The validation metric as the evaluator names it in its results (any case),
        and its cutoff (the evaluator's first if not given).

        Raises:
            ValueError: If the evaluator does not compute it, at that cutoff.
        """
        name, k = split_metric(validation_metric)
        k = k or self.evaluator.cutoffs[0]
        names = {metric_name.lower(): metric_name for metric_name in self.evaluator.metric_names}
        if name.lower() not in names or k not in self.evaluator.cutoffs:
            raise ValueError(
                f"The validation metric of {self.model.name}, {validation_metric}, is not computed "
                f"by its evaluator (metrics {self.evaluator.metric_names}, cutoffs {self.evaluator.cutoffs})."
            )
        return names[name.lower()], k

    @property
    def name(self):
        return self.model.run_name

    def _init_train(self, disable_early_stopping=False):
        self._best_metric_value = 0
        self._losses = []
        self._val_results = []
        self._val_variant_results = []
        self._params_list = []
        self._epoch_train_history = []
        self._validation_history = []
        self._best_state = None

        if disable_early_stopping:
            self._early_stopping.active = False

    def train(self, dataset: DataSet, validate=True):
        self._init_train(disable_early_stopping=not validate)
        evaluation_set = "val"

        self.logger.info(
            "Loaded training dataset",
            extra={"context": {"transactions": dataset.train_set.transactions}}
        )

        for it in self.iterate():
            self.logger.debug(
                "Starting iteration",
                extra={"context": {"iteration": it + 1, "epochs": self.model_config.epochs}}
            )

            start = time.perf_counter()
            loss = self._train_epoch(it, self._training_dataloader)
            end = time.perf_counter()

            try:
                train_loss = float(loss)
            except (TypeError, ValueError):
                train_loss = None
            if train_loss is not None and np.isfinite(train_loss):
                self._epoch_train_history.append({"epoch": it + 1, "train_loss": train_loss})

            self.logger.debug(
                "Completed iteration",
                extra={"context": {"iteration": it + 1, "duration_sec": end - start}}
            )

            if not (it + 1) % self.model_config.meta.validation_rate and validate:
                self.logger.debug(f'Epoch {(it + 1)}/{self.model_config.epochs} loss {loss:.5f}')
                self._losses.append(loss)
                self.evaluate(dataset, it, evaluation_set)

        if not validate:
            # Retrained on the test fold (its validation folds train on part of it): the
            # model tested, whose weights are those to restore
            if self.model_config.meta.save_weights:
                self._save_weights()
            return {}

        best = self.get_best_arg()
        if best is None:
            # No validation ran during training (e.g. early stop before the first validation epoch)
            return self.evaluate(dataset, evaluation_set=evaluation_set)

        # Hand over the best validation epoch's weights, not the last ones
        if self._best_state is not None:
            self._restore_best_state()

        return self.get_report(self._val_results[best], evaluation_set, self._val_variant_results[best])

    def evaluate(self, dataset: DataSet, it=None, evaluation_set="test"):
        result_dict, variant_results = score_model(
            self.model, dataset, self.evaluator, self.output_config, evaluation_set, it
        )

        if it is not None:
            self._val_results.append(result_dict)
            self._val_variant_results.append(variant_results)

            epoch_number = it + 1

            val_metric = result_dict[self._val_k]["val_results"][self._val_metric]
            if self._minimize:
                val_loss = float(val_metric)
            else:
                val_loss = 1.0 - float(val_metric)

            point = {
                "epoch": epoch_number,
                "val_metric": float(val_metric),
                "val_loss": val_loss,
            }
            if variant_results:
                # The validation metric of every variant, for the trend of the epochs
                point["variant_metrics"] = {
                    label: float(results[self._val_k][self._val_metric])
                    for label, results in variant_results.items()
                }
            self._validation_history.append(point)

            if (len(self._val_results) - 1) == self.get_best_arg():
                self.model_config.best_iteration = it + 1
                self._best_metric_value = val_metric

                self.logger.info(
                    "Recorded best validation result",
                    extra={"context": {"metric": self._val_metric, "value": val_metric, "iteration": it + 1}}
                )

                # Keep the best weights in memory, restored once training ends; 
                # with a single epoch the last weights are the best ones
                if self.model_config.epochs > 1:
                    self._save_best_state()

                if self.model_config.meta.save_weights:
                    self._save_weights()

            return {}

        return self.get_report(result_dict, evaluation_set, variant_results)

    def _save_weights(self, prefix: str = "best-weights"):
        """Write the model's checkpoint (`AbstractRecommender.checkpoint`) to the weights folder."""
        self.writer.write_model(
            obj=self.model.checkpoint(),
            save_folder=self.output_config.weights,
            model_name=self.name,
            ext=self.model_config.meta.model_writer.ext,
            prefix=prefix
        )

    def _save_best_state(self):
        """Keep a copy of the current weights of the model, its `get_model_state()`."""
        # Models may update their arrays in place. Sparse matrices come as
        # sparse torch tensors, which deepcopy does not support
        self._best_state = {
            k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            for k, v in self.model.get_model_state().items()
        }

    def _restore_best_state(self):
        """Give the model back the weights kept by `_save_best_state`."""
        self.model.set_model_state(self._best_state)

    def get_loss(self):
        # Training loss of the best checkpoint (the minimum one when optimizing the internal loss)
        best = self.get_best_arg()
        return self._losses[best] if best is not None else None

    def get_params(self):
        return self.model_config.model_dump()

    def get_best_arg(self):
        # Nothing to rank when no training/validation happened
        if self.model_config.meta.optimize_internal_loss:
            return int(np.argmin(self._losses)) if self._losses else None
        if not self._val_results:
            return None
        values = [r[self._val_k]["val_results"][self._val_metric] for r in self._val_results]
        if self._minimize:
            return int(np.argmin(values))
        return int(np.argmax(values))

    def get_report(self, results, evaluation_set="test", variant_results=None):
        """The report of an evaluation, as the result handling expects it.

        Args:
            results (dict): The results of the evaluation, by cutoff.
            evaluation_set (str): "val" or "test".
            variant_results (dict, optional): The results of the variants of the model
                in the same evaluation (`Evaluator.score_variants`); reported, under
                `<evaluation_set>_variant_results`, only if any.

        Returns:
            dict: The report.
        """
        return evaluation_report(self.name, self.get_params(), results, evaluation_set, variant_results)

    def iterate(self):
        for iteration in range(self.model_config.epochs):
            stop, reasons = self._early_stopping.stop(self._losses[:], self._val_results)
            if stop:
                self.logger.info(f"Met Early Stopping conditions: {reasons}")
                break
            else:
                yield iteration

    @property
    def _steps(self):
        """The steps of a batch, in order: `(loss_fn, optimizer, repeats)`."""
        return [(self.model.train_step, None, 1)]

    @cached_property
    def _training_dataloader(self):
        """The training dataloader of the model, built once: every epoch of the
        training (pretraining included) draws its batches from it."""
        return self.model.get_training_dataloader(batch_size=self.model_config.batch_size)

    def _train_epoch(self, it, dataloader, steps=None, desc=None) -> float:
        """Train the model for an epoch: at every batch, each `(loss_fn, optimizer,
        repeats)` of `steps` (by default `self._steps`, declared by the trainer) runs
        `repeats` steps (`_step`), in order.

        Args:
            it (int): The epoch, from 0.
            dataloader: The training dataloader.
            steps (list, optional): The steps of a batch. Defaults to `self._steps`.
            desc (str, optional): The label of the progress bar. Defaults to the epoch.

        Returns:
            float: The mean loss of the batches, each the last one of its first steps.
        """
        steps = steps or self._steps

        # Dataloaders without a length (e.g. a generator yielding a single
        # full-epoch step) get no progress bar
        sized = isinstance(dataloader, Sized)
        progress_bar = logging.progress(
            total=len(dataloader) if sized else None,
            desc=desc or f"Epoch {it + 1}/{self.model_config.epochs}",
            disable=not sized
        )

        total_loss, batches = 0.0, 0
        with progress_bar as t:
            for batch in dataloader:
                losses = [
                    [self._step(loss_fn, optimizer, batch) for _ in range(repeats)]
                    for loss_fn, optimizer, repeats in steps
                ]
                batches += 1
                total_loss += next((group[-1] for group in losses if group), 0.0)
                t.set_postfix({'loss': f'{total_loss / batches:.5f}'})
                t.update()

        return (total_loss / batches) if batches else 0.0

    def _step(self, loss_fn: Callable, optimizer, batch) -> float:
        """A training step on a batch: the model updates itself computing the loss
        (`optimizer` is not used).

        Returns:
            float: The loss `loss_fn(batch)` returns.
        """
        return float(loss_fn(batch))


class TraditionalTrainer(Trainer):
    """Builds `ModelType.TRADITIONAL` models, in a single epoch: `initialize()`,
    once checked that the memory the model estimates (`estimate_bytes()`, if any)
    fits in the memory budget."""

    def __init__(self, model, *args, **kwargs):
        super().__init__(model, *args, **kwargs)
        self.model_config.epochs = 1

    def _train_epoch(self, *args, **kwargs):
        needed = self.model.estimate_bytes()
        if needed is not None:
            require_memory(needed, f"Building {self.model.name}")
        try:
            self.model.initialize()
        except MemoryError as error:
            raise MemoryError(f"Building {self.model.name}: {error}") from error
        return 0.0


class GradientTrainer(Trainer):
    """Trains `ModelType.GRADIENT` models (torch): at every batch, it optimizes
    `model.optimizer` on the loss `model.train_step` returns (which may come with the
    inputs to differentiate, as `(loss, inputs)`), unless the model sets
    `manual_optimization` and optimizes itself; it steps `model.scheduler`, if set,
    after every epoch."""

    def __init__(self, model, *args, **kwargs):
        super().__init__(model, *args, **kwargs)
        # A model optimizing itself has no optimizer to step
        self.optimizer = None if self.model.manual_optimization else self.model.optimizer
        torch.manual_seed(self.model.seed)

    @property
    def _steps(self):
        return [(self.model.train_step, self.optimizer, 1)]

    def _train_epoch(self, it, dataloader, steps=None, desc=None):
        self.model.train()
        loss = super()._train_epoch(it, dataloader, steps, desc)
        if self.model.scheduler is not None:
            self.model.scheduler.step()
        return loss

    def _step(self, loss_fn, optimizer, batch) -> float:
        """A step of `optimizer` on the loss `loss_fn(batch)` returns; without an
        optimizer, the model optimizes itself."""
        if optimizer is None:
            return super()._step(loss_fn, optimizer, batch)

        optimizer.zero_grad()
        res = loss_fn(batch)
        loss, inputs = res if isinstance(res, tuple) else (res, None)
        loss.backward(inputs=inputs)
        optimizer.step()
        return loss.detach().cpu().item()

    @torch.no_grad()
    def evaluate(self, dataset, it=None, evaluation_set="test"):
        self.model.eval()
        return super().evaluate(dataset, it, evaluation_set)

    def _save_best_state(self):
        self._best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _restore_best_state(self):
        self.model.load_state_dict(self._best_state)
        # Switching to train mode drops any embeddings cached from the last weights
        self.model.train()


class PhasedTrainer(GradientTrainer):
    """Base of the trainers of torch models pretrained before their training: first
    the phases of the pretraining (`_pretrain_phases`, declared by each subclass), in
    order and without validation, then `epochs` epochs on `_steps`, as
    `GradientTrainer`. Model selection and early stopping only consider the latter.

    The weights of the pretrained model are saved with `meta.save_pretrained`
    (`pretrained-weights-<name>` in the weights folder); `meta.load_pretrained`
    loads such weights in place of the pretraining, the optimizers' state included,
    so that the training starts as it would right after the pretraining.
    """

    pretrains = True

    @property
    def _pretrain_phases(self):
        """The phases of the pretraining, in order: `(label, epochs, steps)`."""
        raise NotImplementedError()

    def train(self, dataset, validate=True):
        # The loss of every pretraining epoch, for the trend
        self._pretrain_history = []
        meta = self.model_config.meta

        if meta.load_pretrained is not None:
            self.model.load_checkpoint(
                self.reader.read_model(path=meta.load_pretrained, ext=meta.model_reader.ext),
                source=meta.load_pretrained
            )
        else:
            self._pretrain()
            if meta.save_pretrained:
                self._save_weights(prefix="pretrained-weights")

        return super().train(dataset, validate)

    def _pretrain(self):
        """Run the epochs of every pretraining phase, in order."""
        for label, epochs, steps in self._pretrain_phases:
            for it in range(epochs):
                loss = self._train_epoch(
                    it, self._training_dataloader, steps, desc=f"{label} {it + 1}/{epochs}"
                )
                if np.isfinite(loss):
                    self._pretrain_history.append(
                        {"epoch": len(self._pretrain_history) + 1, "pretrain_loss": float(loss)}
                    )


class PretrainTrainer(PhasedTrainer):
    """Trains `ModelType.PRETRAIN` models, trained with a loss before another (e.g.
    BPR-MF before its adversarial training): first `model.pretrain_epochs` epochs on
    `model.pretrain_step`, then `epochs` epochs on `model.train_step`, both with
    `model.optimizer`."""

    @property
    def _pretrain_phases(self):
        return [
            ("Pretraining", self.model.pretrain_epochs, [(self.model.pretrain_step, self.optimizer, 1)])
        ]


class GANTrainer(PhasedTrainer):
    """Trains `ModelType.GAN` models, a discriminator and a generator in turn, each
    with its own optimizer (`model.optimizer = {"discriminator": ..., "generator":
    ...}`; `GANMixin` excludes `manual_optimization`) on the loss of its step:

    - pretraining, without validation: `model.d_pretrain_epochs` epochs of the
      discriminator, then `model.g_pretrain_epochs` epochs of the generator, on
      `discriminator_pretrain_step` / `generator_pretrain_step` (by default, in
      `GANMixin`, `discriminator_step` / `generator_step`);
    - training, at every batch: `model.d_steps` steps of `discriminator_step`, then
      `model.g_steps` steps of `generator_step`. The loss of the batch is the one of
      the last discriminator step.
    """

    @property
    def _steps(self):
        model = self.model
        return [
            (model.discriminator_step, self.optimizer["discriminator"], model.d_steps),
            (model.generator_step, self.optimizer["generator"], model.g_steps)
        ]

    @property
    def _pretrain_phases(self):
        model = self.model
        return [
            ("Pretraining discriminator", model.d_pretrain_epochs, [(
                model.discriminator_pretrain_step, self.optimizer["discriminator"], 1
            )]),
            ("Pretraining generator", model.g_pretrain_epochs, [(
                model.generator_pretrain_step, self.optimizer["generator"], 1
            )])
        ]
