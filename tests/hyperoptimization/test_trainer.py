from types import SimpleNamespace
import pytest
import logging
import numpy as np
import psutil
import torch

from elliot.evaluation.protocol import CollectedRecs
from elliot.hyperoptimization import get_trainer
from elliot.hyperoptimization.early_stopping import EarlyStopping
from elliot.hyperoptimization.trainer import (
    Trainer, TraditionalTrainer, GradientTrainer, PhasedTrainer, PretrainTrainer, GANTrainer
)
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import GANMixin, PretrainMixin
from elliot.utils.enums import ModelType

from tests.hyperoptimization import params_trainer_fail as p

# A fold with a single training transaction, whose eval rows are never read
dataset = SimpleNamespace(
    train_set=SimpleNamespace(transactions=1),
    protocol=SimpleNamespace(get_eval_dataloader=lambda **kwargs: None)
)


class _FakeOptimizer:
    """Optimizer recording its steps in the calls of its model."""

    def __init__(self, name, calls):
        self._name, self._calls = name, calls

    def zero_grad(self):
        pass

    def step(self):
        self._calls.append(f"{self._name}.step")


class _FakeModel(torch.nn.Module):
    """Torch model recording the steps it runs, a batch for each of its `losses`. Its
    weight counts the training steps: with a batch per epoch, the last trained epoch.
    Its variant, if any, scores at half the model."""

    type = ModelType.GRADIENT
    manual_optimization = False
    scheduler = None
    name, name_param = "FakeModel", ""

    def __init__(self, losses=(1.0,), variants=()):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.losses = list(losses)
        self.variants = list(variants)
        self.scale = 1.0
        self.calls = []
        self.optimizer = _FakeOptimizer("optimizer", self.calls)

    def get_training_dataloader(self, batch_size):
        self.calls.append("dataloader")
        return list(range(len(self.losses)))

    def get_model_state(self):
        return {"weight": self.weight.detach()}

    def set_model_state(self, state):
        self.calls.append("set_model_state")
        with torch.no_grad():
            self.weight.copy_(state["weight"])

    def eval_variants(self):
        return self.variants

    def set_eval_variant(self, name):
        self.scale = 0.5 if name is not None else 1.0

    def _loss(self, name, value, trains=False):
        self.calls.append(name)
        if trains:
            with torch.no_grad():
                self.weight += 1
        return (self.weight * 0).sum() + value

    def train_step(self, batch, *args):
        return self._loss("train_step", self.losses[batch], trains=True)


class _FakeNumpyModel:
    """Numpy model whose array, updated in place, counts the epochs it was trained for."""

    name, name_param = "FakeNumpyModel", ""

    def __init__(self):
        self.weight = np.zeros(1)

    def get_training_dataloader(self, batch_size):
        return [0]

    def train_step(self, batch, *args):
        self.weight += 1
        return 1.0

    def get_model_state(self):
        # Sparse matrices come as sparse torch tensors (NumpyRecommender.get_model_state)
        return {"weight": self.weight, "support": torch.eye(2).to_sparse_csr()}

    def set_model_state(self, checkpoint):
        self.weight = checkpoint["weight"]

    def eval_variants(self):
        return []


class _FakePretrainModel(PretrainMixin, _FakeModel):
    pretrain_epochs = 2

    def pretrain_step(self, batch, *args):
        return self._loss("pretrain_step", 2.0)


class _FakeGANModel(GANMixin, _FakeModel):
    """GAN whose generator steps count the training steps."""

    d_steps, g_steps = 2, 1
    d_pretrain_epochs, g_pretrain_epochs = 1, 1

    def __init__(self):
        super().__init__()
        self.optimizer = {
            "discriminator": _FakeOptimizer("discriminator", self.calls),
            "generator": _FakeOptimizer("generator", self.calls)
        }

    def discriminator_step(self, batch, *args):
        return self._loss("discriminator_step", 3.0)

    def generator_pretrain_step(self, batch, *args):
        return self._loss("generator_pretrain_step", 4.0)

    def generator_step(self, batch, *args):
        return self._loss("generator_step", 5.0, trains=True)


class _FakeTraditionalModel:
    """Traditional model recording its build, with an optional memory estimate."""

    name = "Traditional"

    def __init__(self, needed=None, error=None):
        self.needed, self.error = needed, error
        self.built = False

    def estimate_bytes(self):
        return self.needed

    def initialize(self):
        if self.error is not None:
            raise self.error
        self.built = True


class _FakeEvaluator:
    """Evaluator scoring the model as `values` at the epoch its weight counts, halved for its variant."""

    def __init__(self, model, values, metric):
        self._model, self._values, self._metric = model, values, metric

    def get_needed_recommendations(self):
        return 10

    def eval(self, collected, dataset, evaluation_set):
        epoch = int(self._model.weight[0])
        score = self._values[epoch - 1] * getattr(self._model, "scale", 1.0)
        return {10: {
            f"{evaluation_set}_results": {self._metric: score},
            f"{evaluation_set}_statistical_results": {}
        }}


def build_trainer(trainer_class, model, values, monkeypatch, metric="nDCG", **meta):
    """A trainer of `model` for an epoch per value of its validation metric (`values`),
    without its heavy initialization and without collecting recommendations."""
    monkeypatch.setattr(
        "elliot.hyperoptimization.trainer.collect", lambda *args, **kwargs: CollectedRecs(recs={}, ground_truth={})
    )
    trainer = trainer_class.__new__(trainer_class)
    trainer.config = SimpleNamespace(random_seed=42, path_output_rec_weight="weights")
    trainer.model_config = RecommenderConfig(batch_size=1, epochs=len(values), meta=meta)
    trainer.logger = logging.getLogger("trainer")
    trainer.model = model
    trainer.optimizer = getattr(model, "optimizer", None)
    trainer.evaluator = _FakeEvaluator(model, values, metric)
    trainer._val_metric, trainer._val_k = metric, 10
    trainer._early_stopping = EarlyStopping(None)
    return trainer


class TestGetTrainer:

    @pytest.mark.parametrize("model_type,trainer", [
        (ModelType.ITERATIVE, Trainer),
        (ModelType.TRADITIONAL, TraditionalTrainer),
        (ModelType.GRADIENT, GradientTrainer),
        (ModelType.PRETRAIN, PretrainTrainer),
        (ModelType.GAN, GANTrainer)
    ])
    def test_trainer_of_type(self, model_type, trainer):
        model = type("Model", (), {"type": model_type})()

        assert get_trainer(model) is trainer


class TestTrainer:

    @pytest.mark.parametrize("trainer_class", [Trainer, GradientTrainer])
    def test_epoch_loss_is_mean(self, monkeypatch, trainer_class):
        model = _FakeModel(losses=[1.0, 2.0, 3.0])
        trainer = build_trainer(trainer_class, model, [0.1], monkeypatch)

        assert trainer._train_epoch(0, [0, 1, 2]) == pytest.approx(2.0)

    def test_epoch_loss_recorded(self, monkeypatch):
        trainer = build_trainer(Trainer, _FakeModel(losses=[2.0]), [0.1, 0.5], monkeypatch)
        trainer.train(dataset)

        # The loss of every validated epoch, and of every epoch for the trend
        assert trainer._losses == [2.0, 2.0]
        assert trainer._epoch_train_history == [
            {"epoch": 1, "train_loss": 2.0}, {"epoch": 2, "train_loss": 2.0}
        ]
        assert trainer.get_loss() == 2.0

    @pytest.mark.parametrize("model_class", [_FakeModel, _FakeNumpyModel])
    def test_best_epoch_weights_restored(self, monkeypatch, model_class):
        trainer = build_trainer(Trainer, model_class(), [0.1, 0.5, 0.2], monkeypatch)
        trainer.train(dataset)

        # Best validation result at the 2nd epoch: its weights, not the 3rd's, are kept,
        # although numpy models update their arrays in place
        assert float(trainer.model.weight[0]) == 2.0
        assert trainer.model_config.best_iteration == 2

    def test_minimized_metric_best_is_lowest(self, monkeypatch):
        trainer = build_trainer(Trainer, _FakeModel(), [0.9, 0.5, 0.7], monkeypatch, metric="RMSE")
        trainer.train(dataset)

        assert trainer.model.weight.item() == 2.0
        assert trainer.model_config.best_iteration == 2

    def test_variants_reported(self, monkeypatch):
        model = _FakeModel(variants=["Half"])
        trainer = build_trainer(Trainer, model, [0.2, 0.6, 0.4], monkeypatch)
        report = trainer.train(dataset)

        # The variant at the best epoch, the 2nd, which leaves the model unchanged
        assert report["val_variant_results"]["Half"][10]["nDCG"] == pytest.approx(0.3)
        assert model.scale == 1.0

        # The validation metric of the variant at every epoch, for the trend
        history = [point["variant_metrics"]["Half"] for point in trainer._validation_history]
        assert history == pytest.approx([0.1, 0.3, 0.2])

        # The test set, evaluated with the weights of the best epoch
        report = trainer.evaluate(dataset, evaluation_set="test")
        assert report["test_results"][10]["nDCG"] == pytest.approx(0.6)
        assert report["test_variant_results"]["Half"][10]["nDCG"] == pytest.approx(0.3)

    def test_no_variants_not_reported(self, monkeypatch):
        trainer = build_trainer(Trainer, _FakeModel(), [0.1, 0.5], monkeypatch)
        report = trainer.train(dataset)

        assert "val_variant_results" not in report
        assert all("variant_metrics" not in point for point in trainer._validation_history)


class TestTrainerFailures:

    @pytest.mark.parametrize("params", p["late_validation"] + p["pretrained_without_pretraining"])
    def test_invalid_params(self, params):
        model = _FakeModel()
        model.model_config = RecommenderConfig(**params)

        with pytest.raises(ValueError):
            Trainer(SimpleNamespace(random_seed=42), model)

    def test_variant_dropped_on_error(self, monkeypatch):
        model = _FakeModel(variants=["Half"])
        trainer = build_trainer(Trainer, model, [0.2], monkeypatch)
        trainer.evaluator.eval = lambda *args, **kwargs: 1 / 0

        with pytest.raises(ZeroDivisionError):
            trainer._evaluate_variants(dataset, None, "val")

        # The model scores as itself again
        assert model.scale == 1.0


class TestTraditionalTrainer:

    @pytest.mark.parametrize("needed", [None, 0, 1000])
    def test_builds_within_budget(self, monkeypatch, needed):
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2000))
        model = _FakeTraditionalModel(needed)
        trainer = build_trainer(TraditionalTrainer, model, [0.1], monkeypatch)

        assert trainer._train_epoch() == 0.0
        assert model.built


class TestTraditionalTrainerFailures:

    def test_over_budget_not_built(self, monkeypatch):
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2000))
        model = _FakeTraditionalModel(1001)
        trainer = build_trainer(TraditionalTrainer, model, [0.1], monkeypatch)

        with pytest.raises(MemoryError, match="^Building Traditional needs"):
            trainer._train_epoch()
        assert not model.built

    def test_out_of_memory_while_building(self, monkeypatch):
        model = _FakeTraditionalModel(error=MemoryError("Unable to allocate"))
        trainer = build_trainer(TraditionalTrainer, model, [0.1], monkeypatch)

        with pytest.raises(MemoryError, match="^Building Traditional: Unable to allocate"):
            trainer._train_epoch()


class TestGradientTrainer:

    def test_optimizer_steps_every_batch(self, monkeypatch):
        model = _FakeModel(losses=[1.0, 1.0])
        trainer = build_trainer(GradientTrainer, model, [0.1], monkeypatch)
        trainer._train_epoch(0, [0, 1])

        assert model.calls == ["train_step", "optimizer.step"] * 2

    def test_scheduler_steps_every_epoch(self, monkeypatch):
        model = _FakeModel()
        model.scheduler = SimpleNamespace(steps=0)
        model.scheduler.step = lambda: setattr(model.scheduler, "steps", model.scheduler.steps + 1)
        trainer = build_trainer(GradientTrainer, model, [0.1, 0.5], monkeypatch)
        trainer.train(dataset)

        assert model.calls == ["dataloader"] + ["train_step", "optimizer.step"] * 2
        assert model.scheduler.steps == 2

    def test_best_state(self, monkeypatch):
        model = _FakeModel()
        trainer = build_trainer(GradientTrainer, model, [0.1], monkeypatch)

        with torch.no_grad():
            model.weight.fill_(2)
            trainer._save_best_state()
            model.weight.fill_(3)
        model.eval()
        trainer._restore_best_state()

        # The weights of the state dict, in training mode
        assert model.weight.item() == 2 and model.training


class TestPretrainTrainer:

    def test_pretrain_then_train(self, monkeypatch):
        model = _FakePretrainModel()
        trainer = build_trainer(PretrainTrainer, model, [0.1, 0.5, 0.2], monkeypatch)
        report = trainer.train(dataset)

        # Every pretraining epoch first, then the training ones, all on the same dataloader
        assert model.calls == (
            ["dataloader"] + ["pretrain_step", "optimizer.step"] * 2 + ["train_step", "optimizer.step"] * 3
        )
        assert trainer._pretrain_history == [
            {"epoch": 1, "pretrain_loss": 2.0}, {"epoch": 2, "pretrain_loss": 2.0}
        ]

        # Only the training epochs are validated and selected
        assert [point["epoch"] for point in trainer._validation_history] == [1, 2, 3]
        assert [point["epoch"] for point in trainer._epoch_train_history] == [1, 2, 3]
        assert trainer.model_config.best_iteration == 2
        assert report["val_results"][10]["nDCG"] == 0.5

    def test_skipped_on_restore(self, monkeypatch):
        model = _FakePretrainModel()
        trainer = build_trainer(PretrainTrainer, model, [0.1], monkeypatch, restore=True)
        trainer.restore_weights = lambda dataset, evaluation_set: {}
        trainer.train(dataset)

        assert model.calls == [] and trainer._pretrain_history == []

    def test_saved(self, monkeypatch):
        model = _FakePretrainModel()
        trainer = build_trainer(PretrainTrainer, model, [0.1], monkeypatch, save_pretrained=True)
        written = {}

        def write_model(**kwargs):
            model.calls.append("write_model")
            written.update(kwargs)

        trainer.writer = SimpleNamespace(write_model=write_model)
        trainer.train(dataset)

        # The weights once pretrained, before the training
        assert model.calls == (
            ["dataloader"] + ["pretrain_step", "optimizer.step"] * 2
            + ["write_model"] + ["train_step", "optimizer.step"]
        )
        assert written["prefix"] == "pretrained-weights" and set(written["obj"]) == {"weight"}

    def test_loaded(self, monkeypatch):
        model = _FakePretrainModel()
        trainer = build_trainer(PretrainTrainer, model, [0.1], monkeypatch, load_pretrained="weights.pth")
        trainer.reader = SimpleNamespace(read_model=lambda path, ext: {"weight": torch.zeros(1)})
        trainer.train(dataset)

        # The weights loaded in place of the pretraining
        assert model.calls == ["set_model_state", "dataloader", "train_step", "optimizer.step"]
        assert trainer._pretrain_history == []


class TestPhasedTrainer:

    @pytest.mark.parametrize("trainer_class", [PretrainTrainer, GANTrainer])
    def test_subclasses(self, trainer_class):
        # Both procedures pretrain, so their weights can be saved once pretrained
        assert issubclass(trainer_class, PhasedTrainer) and trainer_class.pretrains


class TestPhasedTrainerFailures:

    def test_no_phases(self, monkeypatch):
        # The phases of the pretraining are declared by each procedure
        trainer = build_trainer(PhasedTrainer, _FakeModel(), [0.1], monkeypatch)

        with pytest.raises(NotImplementedError):
            trainer.train(dataset)


class TestGANTrainer:

    def test_pretrain_then_train(self, monkeypatch):
        model = _FakeGANModel()
        trainer = build_trainer(GANTrainer, model, [0.1], monkeypatch)
        trainer.train(dataset)

        assert model.calls == [
            "dataloader",
            # Pretraining: the discriminator on its step, the generator on its pretraining step
            "discriminator_step", "discriminator.step",
            "generator_pretrain_step", "generator.step",
            # Training: `d_steps` discriminator steps, then `g_steps` generator ones
            "discriminator_step", "discriminator.step",
            "discriminator_step", "discriminator.step",
            "generator_step", "generator.step"
        ]
        assert [point["pretrain_loss"] for point in trainer._pretrain_history] == [3.0, 4.0]
        # The loss of the epoch is the discriminator's
        assert trainer._epoch_train_history == [{"epoch": 1, "train_loss": 3.0}]


if __name__ == "__main__":
    pytest.main()
