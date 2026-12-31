import pytest

from elliot.namespace import EarlyStoppingConfig
from elliot.hyperoptimization.early_stopping import EarlyStopping

from tests.hyperoptimization import params_early_stopping_fail as p

metric = "nDCG"
cutoff = 10


# Losses and validation results of four epochs
trends = {
    "no_improvement": ([0.05, 0.06, 0.07, 0.08], [0.08, 0.07, 0.06, 0.05]),
    "flat": ([0.05, 0.05, 0.05, 0.05], [0.03, 0.03, 0.03, 0.03]),
    "improving": ([0.09, 0.07, 0.05, 0.03], [0.05, 0.07, 0.09, 0.11])
}


def early_stop(config_dict, trend):
    losses, values = trends[trend]
    results = [{cutoff: {"val_results": {metric: value}}} for value in values]
    return EarlyStopping(EarlyStoppingConfig(**config_dict)).stop(losses, results)


class TestEarlyStopping:

    @pytest.mark.parametrize("monitor", ["loss", f"{metric}@{cutoff}"])
    def test_no_improvement(self, monitor):
        config = {
            "monitor": monitor,
            "patience": 3
        }

        stop, _ = early_stop(config, "no_improvement")
        assert stop

    @pytest.mark.parametrize("monitor", ["loss", f"{metric}@{cutoff}"])
    def test_min_delta(self, monitor):
        config = {
            "monitor": monitor,
            "patience": 3,
            "min_delta": 0.01,
        }

        stop, _ = early_stop(config, "flat")
        assert stop
        stop, _ = early_stop(config, "improving")
        assert not stop

    @pytest.mark.parametrize("monitor", ["loss", f"{metric}@{cutoff}"])
    def test_rel_delta(self, monitor):
        config = {
            "monitor": monitor,
            "patience": 3,
            "rel_delta": 0.05,
        }

        stop, _ = early_stop(config, "flat")
        assert stop
        stop, _ = early_stop(config, "improving")
        assert not stop

    @pytest.mark.parametrize("monitor", ["loss", f"{metric}@{cutoff}"])
    def test_baseline(self, monitor):
        config = {
            "monitor": monitor,
            "patience": 3,
            "baseline": 0.04,
        }

        stop, _ = early_stop(config, "flat")
        assert stop
        stop, _ = early_stop(config, "improving")
        assert not stop

    @pytest.mark.parametrize("params", [
        {"monitor": "loss", "baseline": 0.06},
        {"monitor": f"{metric}@{cutoff}", "baseline": 0.02}
    ])
    def test_stop_with_some_conditions_not_met(self, params):
        config = {
            "monitor": params["monitor"],
            "patience": 3,
            "min_delta": 0.01,
            "rel_delta": 0.05,
            "baseline": params["baseline"]
        }

        stop, reasons = early_stop(config, "flat")
        assert stop
        for r in reasons:
            assert "baseline" not in r

    @pytest.mark.parametrize("monitor", ["loss", f"{metric}@{cutoff}"])
    def test_stop_with_insufficient_observations(self, monitor):
        config = {
            "monitor": monitor,
            "patience": 5,
            "min_delta": 0.01
        }

        stop, _ = early_stop(config, "flat")
        assert not stop

    @pytest.mark.parametrize("monitor, mode", [
        ("loss", "min"), (f"{metric}@{cutoff}", "max"), ("RMSE@10", "min"), ("mae@10", "min")
    ])
    def test_auto_mode(self, monitor, mode):
        early_stopping = EarlyStopping(EarlyStoppingConfig(monitor=monitor, patience=3))

        assert early_stopping.mode == mode

    def test_initialization_with_none_config(self):
        early_stopping = EarlyStopping(None)

        assert not early_stopping.active


class TestEarlyStoppingFailures:

    @pytest.mark.parametrize("params", p["invalid"])
    def test_invalid_params(self, params):
        with pytest.raises(ValueError):
            EarlyStoppingConfig(**params)


if __name__ == "__main__":
    pytest.main()
