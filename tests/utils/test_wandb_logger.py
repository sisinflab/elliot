import os
import pytest
import wandb
from types import SimpleNamespace

from elliot.namespace import WandBConfig
from elliot.utils import wandb_logger
from elliot.utils.folder import path_joiner


class _FakeRun:

    def __init__(self, runs, **kwargs):
        self.kwargs = kwargs
        self.finished = False
        runs.append(self)

    def finish(self):
        self.finished = True


def get_config(monkeypatch, mode="offline"):
    """An experiment configuration tracked in `mode`, with W&B runs recorded instead of
    created: returns the configuration and the list of the runs initialized."""
    runs = []
    monkeypatch.setattr(wandb, "init", lambda **kwargs: _FakeRun(runs, **kwargs))
    monkeypatch.setattr(wandb, "log", lambda *args, **kwargs: None)
    config = SimpleNamespace(
        wandb=WandBConfig(mode=mode, project="elliot-tests") if mode != "disabled" else None,
        dataset="movielens",
        evaluation=SimpleNamespace(top_k=None, cutoffs=[10]),
        random_seed=42
    )
    return config, runs


class TestWandBLogger:

    def test_disabled(self, monkeypatch):
        config, runs = get_config(monkeypatch, mode="disabled")

        with wandb_logger.tracking(config):
            wandb_logger.log_trial(
                config=config, model_name="ItemKNN", test_fold_index=0, trial_index=1,
                hyperparams=None, objective={}, payload={}
            )
            wandb_logger.collect_best_model_result("ItemKNN", {"params": {}}, selected_test_fold=1)

        assert runs == []
        assert wandb_logger.STATE.mode is None

    def test_offline_runs(self, monkeypatch):
        config, runs = get_config(monkeypatch)
        trend = {"epochs": [1, 2], "train_loss": [0.5, 0.4]}

        with wandb_logger.tracking(config):
            # A configuration with fixed hyperparameters gets its run, as a trial
            wandb_logger.log_trial(
                config=config, model_name="BPRMF", test_fold_index=0, trial_index=1,
                hyperparams=None, objective={}, payload={"trend": trend}
            )
            wandb_logger.collect_best_model_result(
                "BPRMF", {"params": {}, "test_results": {10: {"nDCG": 0.3}}}, selected_test_fold=1
            )

        # The run of the configuration, then the summary, in the same group
        assert [run.kwargs["job_type"] for run in runs] == ["trial", "summary"]
        assert runs[0].kwargs["group"] == runs[1].kwargs["group"]
        assert all(run.finished for run in runs)
        assert wandb_logger.STATE.mode is None

    def test_load_dotenv(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ELLIOT_TEST_KEY", raising=False)
        monkeypatch.setenv("ELLIOT_TEST_SET", "kept")
        with open(path_joiner(tmp_path, ".env"), "w") as file:
            file.write("# comment\nELLIOT_TEST_KEY='secret'\nELLIOT_TEST_SET=replaced\n")

        wandb_logger._load_dotenv(tmp_path / ".env")

        assert os.environ["ELLIOT_TEST_KEY"] == "secret"
        assert os.environ["ELLIOT_TEST_SET"] == "kept"
        monkeypatch.delenv("ELLIOT_TEST_KEY")


class TestWandBLoggerFailures:

    def test_error_skips_summary(self, monkeypatch):
        config, runs = get_config(monkeypatch)

        with pytest.raises(RuntimeError):
            with wandb_logger.tracking(config):
                wandb_logger.collect_best_model_result("ItemKNN", {"params": {}}, selected_test_fold=1)
                raise RuntimeError("Model failed")

        assert runs == []
        assert wandb_logger.STATE.mode is None

    @pytest.mark.parametrize("connected", [True, False])
    def test_online_without_login(self, connected, tmp_path, monkeypatch):
        config, runs = get_config(monkeypatch, mode="online")
        monkeypatch.setattr(wandb_logger, "_has_online_connectivity", lambda: connected)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        with pytest.raises(RuntimeError):
            with wandb_logger.tracking(config, config_path=path_joiner(tmp_path, "config.yml")):
                pass

        assert wandb_logger.STATE.mode is None


if __name__ == '__main__':
    pytest.main()
