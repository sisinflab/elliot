import copy
import random
import time

import torch
import numpy as np
from collections.abc import Sized
from functools import cached_property
from typing import Callable, TYPE_CHECKING
from tqdm import tqdm

from elliot.namespace import RecommenderConfig, ExperimentConfig, split_metric, MINIMIZED_METRICS
from elliot.dataset import DataSet
from elliot.evaluation.evaluator import Evaluator
from elliot.evaluation.protocol import collect
from elliot.hyperoptimization.early_stopping import EarlyStopping
from elliot.utils.read import Reader
from elliot.utils.write import Writer
from elliot.utils import logging, model_file_name, paused_gc, require_memory

if TYPE_CHECKING:
    from elliot.recommender import AbstractRecommender


class Trainer:
    """Trains the models of one type (`ModelType`, see `get_trainer`). Trainers belong
    to the framework: a model only provides the steps its type asks for.

    This one trains `ModelType.ITERATIVE` models (numpy), which update themselves in
    `train_step` at every batch; the trainers of the other types derive from it."""

    model_config: RecommenderConfig
    model: "AbstractRecommender"

    # Whether the procedure pretrains the model, before its training: only then
    # its weights can be saved once pretrained, or loaded in place of the pretraining
    pretrains = False

    def __init__(
        self,
        config: ExperimentConfig,
        model: "AbstractRecommender",
        *args,
        **kwargs
    ):
        """
        This class represents a recommender model. You can load a pretrained model
        by specifying its checkpoint path and use it for training/testing purposes.

        Args:
            data: data loader object
            params: dictionary with all parameters
        """
        self.config = config
        self.model_config = model.model_config
        self.model = model

        # Logger
        self.logger = logging.get_logger_model(self.model.name)
        self.model.logger = self.logger

        self.reader = Reader(self.logger)
        self.writer = Writer(self.logger)

        # Validation metric
        self._val_metric, self._val_k = split_metric(self.model_config.meta.validation_metric)

        if self.model_config.epochs < self.model_config.meta.validation_rate:
            raise ValueError(f"The first validation epoch ({self.model_config.meta.validation_rate}) "
                             f"is later than the overall number of epochs ({self.model_config.epochs}).")

        meta = self.model_config.meta
        if (meta.save_pretrained or meta.load_pretrained is not None) and not self.pretrains:
            raise ValueError(f"{self.model.name} has no pretraining: `save_pretrained` and "
                             f"`load_pretrained` only apply to models with one (e.g. AMF, IRGAN).")

        # Evaluation batch size, set here since it is part of the name
        if self.model_config.eval_batch_size is None:
            self.model_config.eval_batch_size = self.model_config.batch_size

        # Early stopping
        self._early_stopping = EarlyStopping(self.model_config.early_stopping)

        # Evaluator
        self.evaluator = Evaluator(self.config, self.model_config)

        # Set seed
        np.random.seed(self.config.random_seed)
        random.seed(self.config.random_seed)

    @property
    def name(self):
        return self.model.name + f"_{self.get_base_params_shortcut()}" + self.model.name_param

    def get_base_params_shortcut(self):
        return "_".join([
            str(k) + "=" + str(v).replace(".", "$") 
            for k, v in dict({
                "seed": self.config.random_seed,
                "epochs": self.model_config.epochs,
                "batch_size": self.model_config.batch_size,
                "eval_batch_size": self.model_config.eval_batch_size
            }).items()
        ])

    # def get_model_params_shortcut(self):
    #     return "_".join(
    #         [str(p[2])+"="+ str(p[5](getattr(self._model, p[0]))
    #                             if p[5] else getattr(self._model, p[0])).replace(".", "$")
    #          for p in self._model.params_list]
    #     )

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

        if self.model_config.meta.restore:
            return self.restore_weights(dataset, evaluation_set)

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
        dataloader = dataset.protocol.get_eval_dataloader(
            batch_size=self.model_config.eval_batch_size,
            session_strategy=self.model_config.meta.session_strategy
        )
        collected, result_dict = self._score(dataset, dataloader, evaluation_set)
        variant_results = self._evaluate_variants(dataset, dataloader, evaluation_set)

        if self.model_config.meta.save_recs:
            self.logger.info(f"Writing recommendations at: {self.config.path_output_rec_result}")
            self.writer.write_recommendations(
                recommendations=collected.recs,
                save_folder=self.config.path_output_rec_result,
                model_name=self.name,
                it=it,
                header=self.model_config.meta.rec_writer.header,
                columns=self.model_config.meta.rec_writer.columns,
                sep=self.model_config.meta.rec_writer.sep,
                ext=self.model_config.meta.rec_writer.ext
            )

        if it is not None:
            self._val_results.append(result_dict)
            self._val_variant_results.append(variant_results)

            epoch_number = it + 1

            val_metric = result_dict[self._val_k]["val_results"][self._val_metric]
            if self._val_metric.upper() in MINIMIZED_METRICS:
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
                    self.writer.write_model(
                        obj=self.model.get_model_state(),
                        save_folder=self.config.path_output_rec_weight,
                        model_name=self.name,
                        ext=self.model_config.meta.model_writer.ext
                    )

            return {}

        return self.get_report(result_dict, evaluation_set, variant_results)

    def _score(self, dataset: DataSet, dataloader, evaluation_set):
        """Score the model on the rows of an eval dataloader.

        Args:
            dataset (DataSet): The evaluated fold.
            dataloader: The eval dataloader of the fold.
            evaluation_set (str): "val" or "test".

        Returns:
            Tuple[CollectedRecs, dict]: The recommendations and their results, by cutoff.
        """
        # Recs, ground truth and metric inputs are millions of small objects: pause the
        # cyclic GC while building them, or its full collections dominate eval time
        with paused_gc():
            k = self.evaluator.get_needed_recommendations()
            collected = collect(self.model, dataloader, dataset.protocol, k)
            results = self.evaluator.eval(collected, dataset, evaluation_set)
            return collected, results

    def _evaluate_variants(self, dataset: DataSet, dataloader, evaluation_set):
        """Evaluate the variants of the model (`AbstractRecommender.eval_variants`) on
        the eval rows the model was just evaluated on.

        Args:
            dataset (DataSet): The evaluated fold.
            dataloader: The eval dataloader the model was evaluated on.
            evaluation_set (str): "val" or "test".

        Returns:
            dict: The results of every variant, by name and cutoff (`{label: {k:
                {metric: value}}}`); empty if the model has none.
        """
        results_key = f"{evaluation_set}_results"
        variant_results = {}
        for label in self.model.eval_variants():
            self.model.set_eval_variant(label)
            try:
                _, result_dict = self._score(dataset, dataloader, evaluation_set)
            finally:
                # The model scores as itself again, whatever happened
                self.model.set_eval_variant(None)
            variant_results[label] = {k: r[results_key] for k, r in result_dict.items()}
        return variant_results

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

    def restore_weights(self, dataset, evaluation_set):
        try:
            folder = self.config.path_output_rec_weight
            name = model_file_name(self.name)
            ext = self.model_config.meta.model_reader.ext
            path = self.reader.find_file(folder, name, ext=ext)
            if not path:
                raise FileNotFoundError(f"Model file '{name}' not found in folder '{folder}'")

            weights = self.reader.read_model(path=path, ext=ext)
            self.model.set_model_state(weights)
            return self.evaluate(dataset, evaluation_set=evaluation_set)
        except Exception as ex:
            raise Exception(f"Error in model restoring operation! {ex}")

    def get_loss(self):
        # Training loss of the best checkpoint (the minimum one when optimizing the internal loss)
        best = self.get_best_arg()
        return self._losses[best] if best is not None else None

    def get_params(self):
        return self.model_config.model_dump()

    def get_best_arg(self):
        # Nothing to rank when no training/validation happened (e.g. restored weights)
        if self.model_config.meta.optimize_internal_loss:
            return int(np.argmin(self._losses)) if self._losses else None
        if not self._val_results:
            return None
        values = [r[self._val_k]["val_results"][self._val_metric] for r in self._val_results]
        if self._val_metric.upper() in MINIMIZED_METRICS:
            return int(np.argmin(values))
        return int(np.argmax(values))

    def get_report(self, results, evaluation_set="test", variant_results=None):
        """The report of an evaluation, as the result handling expects it.

        Args:
            results (dict): The results of the evaluation, by cutoff.
            evaluation_set (str): "val" or "test".
            variant_results (dict, optional): The results of the variants of the model
                in the same evaluation (`_evaluate_variants`); reported, under
                `<evaluation_set>_variant_results`, only if any.

        Returns:
            dict: The report.
        """
        report = {
            "name": self.name,
            "params": self.get_params(),
            f"{evaluation_set}_results": {
                k: result_dict[f"{evaluation_set}_results"] for k, result_dict in results.items()
            },
            f"{evaluation_set}_statistical_results": {
                k: result_dict[f"{evaluation_set}_statistical_results"] for k, result_dict in results.items()
            }
        }
        if variant_results:
            report[f"{evaluation_set}_variant_results"] = variant_results
        return report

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
        progress_bar = tqdm(
            total=len(dataloader) if sized else None,
            desc=desc or f"Epoch {it + 1}/{self.model_config.epochs}",
            disable=not (sized and self.model_config.meta.verbose)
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

    def __init__(self, config, model, *args, **kwargs):
        super().__init__(config, model, *args, **kwargs)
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

    def __init__(self, config, model, *args, **kwargs):
        super().__init__(config, model, *args, **kwargs)
        # A model optimizing itself has no optimizer to step
        self.optimizer = None if self.model.manual_optimization else self.model.optimizer
        torch.manual_seed(self.config.random_seed)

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
    `GradientTrainer`. Model selection and early stopping only consider the latter;
    restored weights skip the pretraining.

    The weights of the pretrained model are saved with `meta.save_pretrained`
    (`pretrained-weights-<name>` in `path_output_rec_weight`); `meta.load_pretrained`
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
            self.model.set_model_state(
                self.reader.read_model(
                    path=meta.load_pretrained,
                    ext=meta.model_reader.ext
                )
            )
        elif not meta.restore:
            self._pretrain()
            if meta.save_pretrained:
                self.writer.write_model(
                    obj=self.model.get_model_state(),
                    save_folder=self.config.path_output_rec_weight,
                    model_name=self.name,
                    ext=meta.model_writer.ext,
                    prefix="pretrained-weights"
                )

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
