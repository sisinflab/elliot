import pytest

from elliot.dataset import DataSetLoader
from elliot.namespace import build_namespace
from elliot.utils.folder import path_joiner

from tests.data import params_pre_filtering_fail as p, dataset_path

current_path = path_joiner(__file__)


def load_data(config_dict):
    file_name = config_dict.get("strategy")
    config_data = {
        "experiment": {
            "dataset": "prefilter",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path(file_name),
                "reader": {"header": True}
            },
            "prefiltering": config_dict
        }
    }
    config = build_namespace(config_path=current_path, config_data=config_data)
    loader = DataSetLoader(config=config)
    return loader.dataframe


class TestPreFilter:

    def test_global_threshold(self):
        config = {
            "strategy": "global_threshold",
            "threshold": 3
        }

        filtered = load_data(config)

        assert not filtered.empty
        assert all(filtered["rating"] >= 3)

    def test_global_average(self):
        config = {
            "strategy": "global_threshold"
        }

        filtered = load_data(config)

        assert filtered["rating"].mean() >= 3

    def test_user_average(self):
        config = {
            "strategy": "user_average"
        }

        filtered = load_data(config)

        assert all(filtered["rating"] >= 3)

    def test_user_k_core(self):
        config = {
            "strategy": "user_k_core",
            "core": 2
        }

        filtered = load_data(config)

        assert not filtered.empty
        assert filtered['userId'].value_counts().min() >= 2

    def test_user_k_core_removing_most_interactions(self):
        config = {
            "strategy": "user_k_core",
            "core": 4
        }

        filtered = load_data(config)

        assert len(filtered) == 4
        assert set(filtered['userId']) == {"3"}

    def test_item_k_core(self):
        config = {
            "strategy": "item_k_core",
            "core": 3
        }

        filtered = load_data(config)

        assert not filtered.empty
        assert filtered['itemId'].value_counts().min() >= 3

    def test_iterative_k_core(self):
        config = {
            "strategy": "iterative_k_core",
            "core": 2
        }

        filtered = load_data(config)

        assert not filtered.empty
        assert filtered['userId'].value_counts().min() >= 2
        assert filtered['itemId'].value_counts().min() >= 2

    def test_n_rounds_k_core(self):
        config = {
            "strategy": "n_rounds_k_core",
            "core": 2,
            "rounds": 2
        }

        filtered = load_data(config)

        assert not filtered.empty
        assert filtered['userId'].value_counts().min() >= 2
        assert filtered['itemId'].value_counts().min() >= 2

    def test_retain_cold_users(self):
        config = {
            "strategy": "cold_users",
            "threshold": 2
        }

        filtered = load_data(config)

        assert not filtered.empty
        assert filtered['userId'].value_counts().min() <= 2


class TestPreFilterFailures:

    @pytest.mark.parametrize("params", p["invalid_global_threshold"])
    def test_invalid_or_missing_params_global_threshold(self, params):
        config = {
            "strategy": "global_threshold",
            "threshold": params["threshold"]
        }

        with pytest.raises(ValueError):
            load_data(config)

    def test_user_average_with_extra_param(self):
        config = {
            "strategy": "user_average",
            "threshold": None
        }

        load_data(config)

    @pytest.mark.parametrize("params", p["invalid_user_k_core"])
    def test_invalid_or_missing_params_user_k_core(self, params):
        config = {
            "strategy": "user_k_core",
            **({"core": params["core"]} if params["core"] is not None else {})
        }

        with pytest.raises(ValueError):
            load_data(config)

    def test_user_k_core_removing_every_interaction(self):
        config = {
            "strategy": "user_k_core",
            "core": 5
        }

        with pytest.raises(ValueError, match="removes every interaction"):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_item_k_core"])
    def test_invalid_or_missing_params_item_k_core(self, params):
        config = {
            "strategy": "item_k_core",
            **({"core": params["core"]} if params["core"] is not None else {})
        }

        with pytest.raises(ValueError):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_iterative_k_core"])
    def test_invalid_or_missing_params_iterative_k_core(self, params):
        config = {
            "strategy": "iterative_k_core",
            **({"core": params["core"]} if params["core"] is not None else {})
        }

        with pytest.raises(ValueError):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_n_rounds_combinations"])
    def test_invalid_or_missing_params_rounds_k_core(self, params):
        if params["core"] == 2 and params["rounds"] == 2:
            pytest.skip("Test requires at least one invalid parameter to be meaningful.")

        config = {
            "strategy": "n_rounds_k_core",
            "core": params["core"],
            "rounds": params["rounds"]
        }

        with pytest.raises(ValueError):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_cold_users"])
    def test_invalid_or_missing_params_cold_users_threshold(self, params):
        config = {
            "strategy": "cold_users",
            **({"threshold": params["threshold"]} if params["threshold"] is not None else {})
        }

        with pytest.raises((ValueError, AttributeError)):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_strategy"])
    def test_invalid_or_missing_strategy(self, params):
        config = {
            **({"strategy": params["strategy"]} if params["strategy"] is not None else {}),
            "threshold": 2
        }

        with pytest.raises(ValueError):
            load_data(config)


if __name__ == '__main__':
    pytest.main()
