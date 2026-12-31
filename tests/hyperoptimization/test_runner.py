import pytest
import torch

from elliot.dataset import DataSetLoader, Splitter
from elliot.evaluation import Evaluator
from elliot.evaluation.protocol import prepare_protocols
from elliot.hyperoptimization import ModelCoordinator, evaluate, train, tune, run_restore, run_fold
from elliot.namespace import build_namespace
from elliot.recommender import BPRMF, ItemKNN
from elliot.utils import wandb_logger
from elliot.utils import model_file_name
from elliot.utils.folder import path_joiner
from elliot.utils.read import Reader
from elliot.utils.write import Writer

from tests import build_folds
from tests.hyperoptimization import hyperopt_dataset_path

current_path = path_joiner(__file__)


def get_run_args(model_name, model_dict, **experiment):
    config_data = {
        "experiment": {
            "dataset": "hyperopt_pipeline",
            "random_seed": 42,
            "data_config": {
                "strategy": "dataset",
                "dataset_path": hyperopt_dataset_path(),
                "reader": {"header": True}
            },
            "splitting": {
                "test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2},
                "validation_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2}
            },
            "evaluation": {"cutoffs": [5], "metrics": ["nDCG"]},
            "models": {model_name: model_dict},
            **experiment
        }
    }
    config = build_namespace(config_path=current_path, config_data=config_data)
    val_data, main_data = build_folds(DataSetLoader.from_config(config), config)
    prepare_protocols(config, val_data, main_data)
    return {
        "val_data": val_data[0],
        "main_data": main_data[0],
        "config": config,
        "model_config": config.models[model_name],
        "model_name": model_name,
        "test_fold_index": 0,
        "evaluator": Evaluator(config.evaluation)
    }


def get_folds(validation=None):
    """The validation folds and the test fold of the test dataset, split as a library
    user does, without evaluation protocols."""
    path = hyperopt_dataset_path().format("hyperopt_pipeline")
    loader = DataSetLoader({"strategy": "dataset", "dataset_path": path, "reader": {"header": True}})
    splitting = {"test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2}}
    if validation is not None:
        splitting["validation_splitting"] = validation
    splitter = Splitter(loader.dataframe, splitting, seed=42, has_real_timestamps=loader.has_real_timestamps)
    val_data, main_data = loader.build(splitter.process_splitting())
    return val_data[0], main_data[0]


evaluator = Evaluator(metrics=["nDCG"], cutoffs=[5])
holdout = {"strategy": "temporal_holdout", "test_ratio": 0.2}


class TestRunner:

    def test_train(self):
        _, fold = get_folds()

        outcome = train(ItemKNN, {"neighborhood": 3}, fold, evaluator)

        # The fold gets the default protocol, the model is trained and validated on it
        assert fold.has_protocol
        assert outcome.model.neighborhood == 3
        assert outcome.trainer.evaluator is evaluator
        assert 0 <= outcome.results["val_results"][5]["nDCG"] <= 1

    def test_evaluate(self, tmp_path):
        _, fold = get_folds()
        outcome = train(ItemKNN, {"neighborhood": 3, "meta": {"save_recs": True}}, fold, evaluator,
                        output_config={"recs": str(tmp_path)}, validate=False)

        report = evaluate(outcome.model, fold, evaluator, output_config={"recs": str(tmp_path)})

        # The report of the test, named after the model, its recommendations written
        assert report["name"] == outcome.model.run_name
        assert report["params"]["neighborhood"] == 3
        assert 0 <= report["test_results"][5]["nDCG"] <= 1
        assert "test_variant_results" not in report
        assert len(list(tmp_path.glob(f"{report['name']}.tsv"))) == 1

    def test_tune_grid(self):
        val_folds, test_fold = get_folds(holdout)
        space = {"meta": {"hyper_opt_alg": "grid"}, "neighborhood": [3, 5], "similarity": ["cosine", "jaccard"]}

        outcome = tune(ItemKNN, space, val_folds, test_fold, evaluator)

        assert all(fold.has_protocol for fold in [*val_folds, test_fold])
        # The search space is left as it is
        assert space["neighborhood"] == [3, 5]
        assert len(outcome.all_trial_results) == 4
        assert all("trainer" not in result for result in outcome.all_trial_results)
        assert outcome.results["loss"] == min(outcome.trials.losses())
        assert outcome.results["params"]["neighborhood"] == outcome.best_params["neighborhood"]
        # Validation folds train on a subset of the test train: the best model is retrained
        assert outcome.model.neighborhood == outcome.best_params["neighborhood"]
        assert outcome.model.similarity == outcome.best_params["similarity"]
        assert outcome.model.transactions == test_fold.train_set.transactions

    def test_tune_search(self):
        val_folds, test_fold = get_folds(holdout)

        outcome = tune(BPRMF, {
            "meta": {"hyper_opt_alg": "tpe", "hyper_max_evals": 3},
            "factors": ["quniform", 4, 16, 4],
            "lr": ["loguniform", -6, -2]
        }, val_folds, test_fold, evaluator)

        assert len(outcome.all_trial_results) == 3
        assert outcome.results["loss"] == min(outcome.trials.losses())
        # Quantized samples reach the model with the type of the hyperparameter
        assert isinstance(outcome.model.factors, int)
        assert outcome.model.factors == outcome.best_params["factors"]

    def test_tune_fixed(self):
        val_folds, test_fold = get_folds(holdout)

        outcome = tune(ItemKNN, {"neighborhood": 3}, val_folds, test_fold, evaluator)

        assert outcome.trials is None
        assert outcome.all_trial_results == []
        assert outcome.best_params["neighborhood"] == 3
        assert outcome.model.neighborhood == 3

    def test_tune_without_test_fold(self):
        _, fold = get_folds()

        outcome = tune(ItemKNN, {"meta": {"hyper_opt_alg": "grid"}, "neighborhood": [3, 5]}, fold, evaluator=evaluator)

        # The model of the best trial, trained on the validation fold
        assert outcome.model.neighborhood == outcome.best_params["neighborhood"]
        assert outcome.model.transactions == fold.train_set.transactions

    def test_run_restore(self, tmp_path):
        model_dict = {"epochs": 1, "factors": 4}
        weights = str(tmp_path)
        trained = run_fold(**get_run_args(
            "BPRMF", {**model_dict, "meta": {"save_weights": True}}, output={"weights": weights}
        ))
        args = get_run_args("BPRMF", {**model_dict, "meta": {"restore": True}}, output={"weights": weights})

        outcome = run_restore(
            args["main_data"], args["config"], args["model_config"], args["model_name"], args["evaluator"]
        )

        assert outcome.trials is None
        assert outcome.results["loss"] is None
        assert outcome.results["name"] == trained.results["name"]
        restored, saved = outcome.model.get_model_state(), trained.model.get_model_state()
        assert restored.keys() == saved.keys()
        assert all(torch.equal(restored[key], saved[key]) for key in saved)

    @pytest.mark.parametrize("model_dict,expected", [
        # Fixed hyperparameters: a single run, as WarpRec's single-sample search
        ({"neighborhood": 3}, [None]),
        ({"meta": {"hyper_opt_alg": "grid"}, "neighborhood": [3, 5]}, [3, 5])
    ])
    def test_every_configuration_logged(self, model_dict, expected, monkeypatch):
        logged = []
        monkeypatch.setattr(wandb_logger, "log_trial", lambda **kwargs: logged.append(kwargs))
        args = get_run_args("ItemKNN", model_dict)

        run_fold(**args)

        neighborhoods = [run["hyperparams"] and run["hyperparams"]["neighborhood"] for run in logged]
        assert sorted(neighborhoods, key=str) == expected
        assert [run["trial_index"] for run in logged] == list(range(1, len(expected) + 1))
        # Every configuration with its trend, the fixed one included
        assert all(run["payload"]["trend"]["epochs"] == [1] for run in logged)

    @pytest.mark.parametrize("model_dict,searched", [
        ({"neighborhood": 3}, False),
        ({"meta": {"hyper_opt_alg": "grid"}, "neighborhood": [3, 5]}, True)
    ])
    def test_outcome_model_tested(self, model_dict, searched):
        args = get_run_args("ItemKNN", model_dict)
        outcome = run_fold(**args)

        report = evaluate(outcome.model, args["main_data"], args["evaluator"])

        # A search only for a search space
        assert (outcome.trials is not None) == searched
        # The model of the outcome, trained with the experiment's evaluator, is the one tested
        assert outcome.trainer.evaluator is args["evaluator"]
        assert report["name"] == outcome.results["name"]
        assert 0 <= report["test_results"][5]["nDCG"] <= 1


class TestRunnerFailures:

    def test_all_trials_failed(self, monkeypatch):
        def failing_objective(self, params):
            raise RuntimeError("Trial failed")

        monkeypatch.setattr(ModelCoordinator, "objective", failing_objective)
        val_folds, test_fold = get_folds(holdout)

        with pytest.raises(RuntimeError, match="Every hyperparameter trial"):
            tune(ItemKNN, {"meta": {"hyper_opt_alg": "grid"}, "neighborhood": [3, 5]}, val_folds, test_fold)

    def test_several_val_folds_without_test_fold(self):
        val_folds, _ = get_folds({"strategy": "random_cross_validation", "folds": 2})

        with pytest.raises(ValueError, match="test fold"):
            tune(ItemKNN, {"neighborhood": 3}, val_folds)

    def test_validation_metric_not_computed(self):
        _, fold = get_folds()

        # The evaluator computes nDCG@5 only
        with pytest.raises(ValueError, match="validation metric"):
            train(ItemKNN, {"neighborhood": 3, "meta": {"validation_metric": "Recall@5"}}, fold, evaluator)

    def test_evaluate_saving_without_output(self):
        _, fold = get_folds()
        model = train(ItemKNN, {"neighborhood": 3}, fold, validate=False).model
        model.model_config.meta.save_recs = True

        with pytest.raises(ValueError, match="output"):
            evaluate(model, fold, evaluator)

    def test_restore_without_weights(self, tmp_path):
        args = get_run_args("BPRMF", {"epochs": 1, "meta": {"restore": True}}, output={"weights": str(tmp_path)})

        with pytest.raises(FileNotFoundError, match="save_weights"):
            run_fold(**args)

    def test_restore_on_other_users(self, tmp_path):
        model_dict = {"epochs": 1, "factors": 4}
        weights = str(tmp_path)
        trained = run_fold(**get_run_args(
            "BPRMF", {**model_dict, "meta": {"save_weights": True}}, output={"weights": weights}
        ))
        name = model_file_name(trained.results["name"])
        path = Reader().find_file(weights, name, ext=".pth")
        checkpoint = Reader().read_model(path=path, ext=".pth")
        checkpoint["users"] = list(reversed(checkpoint["users"]))
        Writer().write_model(obj=checkpoint, save_folder=weights, model_name=trained.results["name"])
        args = get_run_args("BPRMF", {**model_dict, "meta": {"restore": True}}, output={"weights": weights})

        with pytest.raises(ValueError, match="users"):
            run_fold(**args)


if __name__ == "__main__":
    pytest.main()
