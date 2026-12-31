import pytest

from elliot.namespace import (
    build_namespace, as_config, recommender_config_class, requires_hyperopt, EvaluationConfig
)
from elliot.recommender import BPRMF
from elliot.utils.enums import (
    SearchSpace, DataLoadingStrategy, SplittingStrategy, NegativeSamplingStrategy, EvalTarget
)
from elliot.utils.folder import path_joiner, path_absolute, parent_dir

from tests.namespace import params_namespace_fail as p, config_path


def _sample_config(config_dict={}, load_as_session_only=False):
    config = {
        "experiment": {
            "dataset": "demo",
            "data_config": {
                "strategy": "dataset",
                **({"session_strategy": "session_only"} if load_as_session_only else {}),
                "dataset_path": "../data/{0}/dataset.tsv",
                "side_information": {
                    "dataloader": "ItemAttributes",
                    "attribute_file": "../data/{0}/map"
                }
            },
            "splitting": {
                "test_splitting": {
                    "strategy": "temporal_holdout",
                    **({"test_ratio": 0.2} if not load_as_session_only else {"leave_n_out": 1})
                }
            },
            "evaluation": {
                "metrics": ["nDCG", "HR"],
                "protocol": {
                    "negative_sampling": {
                        "strategy": "random",
                        "num_negatives": 20
                    }
                }
            },
            "models": {
                "ItemKNN": {
                    "meta": {"validation_metric": "HR"},
                    "neighborhood": [50, 100],
                }
            },
            **config_dict
        }
    }
    return config

_flat_model = {"ItemKNN": {"meta": {"validation_metric": "HR"}, "neighborhood": 50}}
_session_model = {"SASRec": {"meta": {"session_strategy": "session_only"}}}


class TestNamespace:

    def _check_not_none(self, config, excluded=None):
        params = config.model_dump(exclude=excluded)
        for key, value in params.items():
            if config.model_fields[key].is_required():
                assert value is not None

    def test_resolve_paths_and_defaults(self):
        config_data = _sample_config({
            "models": {}
        })
        config = build_namespace(config_path=config_path, config_data=config_data)

        self._check_not_none(config)
        self._check_not_none(config.data_config)
        self._check_not_none(config.splitting)
        self._check_not_none(config.splitting.test_splitting)
        self._check_not_none(config.evaluation)
        self._check_not_none(config.evaluation.protocol.negative_sampling)

        expected_data_path = path_absolute(
            path_joiner(parent_dir(config_path), "..", "data", "demo")
        )

        side_info_config = config.data_config.side_information[0]

        assert side_info_config.attribute_file == path_joiner(expected_data_path, "map")
        assert config.data_config.dataset_path == path_joiner(expected_data_path, "dataset.tsv")
        assert config.data_config.sequential is False
        assert config.data_config.remove_duplicates is False
        assert config.splitting.save_folder == path_joiner(expected_data_path, "splitting")
        assert config.evaluation.protocol.negative_sampling.save_folder == expected_data_path
        assert config.output.recs.endswith(path_joiner("results", "demo", "recs"))
        assert config.output.weights.endswith(path_joiner("results", "demo", "weights"))
        assert config.output.performance.endswith(path_joiner("results", "demo", "performance"))

        assert config.data_config.strategy == DataLoadingStrategy.DATASET
        assert side_info_config.dataloader == "ItemAttributes"
        assert config.splitting.test_splitting.strategy == SplittingStrategy.TEMP_HOLDOUT
        assert config.splitting.test_splitting.test_ratio == 0.2
        assert config.evaluation.protocol.negative_sampling.strategy == NegativeSamplingStrategy.RANDOM
        assert config.evaluation.protocol.negative_sampling.num_negatives == 20
        # Lists as long as the largest cutoff
        assert config.evaluation.top_k is None
        assert config.evaluation.cutoffs == [10]
        assert [metric.metric for metric in config.evaluation.metrics] == ["nDCG", "HR"]

    def test_parse_models(self):
        config = build_namespace(config_path=config_path, config_data=_sample_config())

        assert len(config.models) == 1
        (model_name, model_config), = config.models.items()
        assert model_name == "ItemKNN"

        self._check_not_none(model_config)
        self._check_not_none(model_config.meta)

        assert model_config.neighborhood == [50, 100]

    def test_prepare_fields_for_search(self):
        config = build_namespace(config_path=config_path, config_data=_sample_config())
        (_, model_config), = config.models.items()

        model_config.prepare_fields_for_search()

        fields = model_config.model_dump(exclude={"name", "best_iteration", "meta"})
        for value in fields.values():
            assert isinstance(value, list)
            assert len(value) >= 2
            assert value[0] == SearchSpace.CHOICE.value

    def test_validation_metric(self):
        config = build_namespace(config_path=config_path, config_data=_sample_config())
        (_, model_config), = config.models.items()

        assert config.results.default_metric == "nDCG@10"
        assert model_config.meta.validation_metric == "HR@10"

    def test_early_stopping_monitor(self):
        config_data = _sample_config({
            "models": {
                "BPRMF": {
                    "early_stopping": {"patience": 3}
                }
            }
        })
        config = build_namespace(config_path=config_path, config_data=config_data)
        (_, model_config), = config.models.items()

        assert config.results.default_metric == "nDCG@10"
        assert model_config.meta.validation_metric == "nDCG@10"
        assert model_config.early_stopping.monitor == "nDCG@10"

    def test_evaluation_target(self):
        config_data = _sample_config({
            "splitting": {
                "test_splitting": {"strategy": "fixed_timestamp", "timestamp": 1000}
            },
            "evaluation": {
                "protocol": {"target": "successive"}
            },
            "models": _session_model
        }, load_as_session_only=True)

        config = build_namespace(config_path=config_path, config_data=config_data)

        assert config.evaluation.protocol.target == EvalTarget.SUCCESSIVE
        assert config.evaluation.protocol.mask_seen

    @pytest.mark.parametrize("models,expected", [
        (_flat_model, EvalTarget.ALL),
        (_session_model, EvalTarget.LAST),
        ({**_flat_model, **_session_model}, EvalTarget.LAST),
    ])
    def test_default_evaluation_target(self, models, expected):
        config_data = _sample_config({
            "models": models
        }, load_as_session_only=True)

        config = build_namespace(config_path=config_path, config_data=config_data)

        # A single target for the whole experiment, whatever each model's strategy
        assert config.evaluation.protocol.target == expected

    @pytest.mark.parametrize("target", [None, "last"])
    def test_mixed_session_strategies(self, target):
        config_data = _sample_config({
            "evaluation": {
                "metrics": ["nDCG", "HR"],
                "protocol": {"target": target}
            },
            "models": {**_flat_model, **_session_model}
        }, load_as_session_only=True)

        config = build_namespace(config_path=config_path, config_data=config_data)

        assert config.mixes_session_strategies
        assert config.session_only_models == ["SASRec"]
        assert config.evaluation.protocol.target == EvalTarget.LAST

    def test_user_filter(self):
        config = build_namespace(config_path=config_path, config_data=_sample_config())

        # No filter by default: every user is evaluated
        assert config.evaluation.protocol.user_filter.path is None

        config_data = _sample_config({
            "evaluation": {
                "metrics": ["nDCG", "HR"],
                "protocol": {
                    "user_filter": {"path": "users.tsv", "id_space": "private"}
                }
            }
        })
        config = build_namespace(config_path=config_path, config_data=config_data)

        # Resolved like every other path, relative to the config file
        expected_path = path_absolute(path_joiner(parent_dir(config_path), "users.tsv"))
        assert config.evaluation.protocol.user_filter.path == expected_path
        assert config.evaluation.protocol.user_filter.id_space == "private"

    @pytest.mark.parametrize("sequential, reader, expected", [
        (False, {}, {"userId": "string", "itemId": "string", "rating": "float", "timestamp": "float"}),
        (True, {}, {"userId": "string"}),
        (True, {"format": "inline"}, {"userId": "string", "sequence": "string", "timestamp": "float"}),
    ])
    def test_fixed_column_dtypes(self, sequential, reader, expected):
        config_data = _sample_config()
        data_config = config_data["experiment"]["data_config"]
        data_config["sequential"] = sequential
        data_config["reader"] = reader

        config = build_namespace(config_path=config_path, config_data=config_data)

        assert config.data_config.reader.column_dtypes() == expected

    def test_external_recs(self):
        config_data = _sample_config({
            "evaluation": {"metrics": ["nDCG", "HR"]},
            "external_recs": [
                {"path": "../results/{0}/recs/model.tsv", "name": "model"},
                {"folder": "../results/{0}/recs", "id_space": "private", "reader": {"sep": ","}}
            ]
        })

        config = build_namespace(config_path=config_path, config_data=config_data)

        file_entry, folder_entry = config.external_recs
        # Resolved like every other path, relative to the config file
        expected_folder = path_absolute(path_joiner(parent_dir(config_path), "..", "results", "demo", "recs"))
        assert file_entry.path == path_joiner(expected_folder, "model.tsv")
        assert file_entry.name == "model"
        assert file_entry.id_space == "public"
        assert folder_entry.folder == expected_folder
        assert folder_entry.id_space == "private"
        assert folder_entry.reader.sep == ","

    def test_as_config(self):
        config = EvaluationConfig(cutoffs=[5])

        # An instance as it is, a dict validated into one
        assert as_config(EvaluationConfig, config) is config
        assert as_config(EvaluationConfig, {"cutoffs": [5]}).cutoffs == [5]

    def test_recommender_config_class(self):
        config_class = recommender_config_class(BPRMF)

        # A class per model, its fields the hyperparameters with their defaults
        assert recommender_config_class(BPRMF) is config_class
        fixed = config_class(factors=8)
        assert fixed.factors == 8
        assert fixed.lr == BPRMF.lr

    @pytest.mark.parametrize("model,expected", [
        ({"neighborhood": [50, 100]}, True),
        ({"neighborhood": ["quniform", 50, 100, 10]}, True),
        ({"neighborhood": 50}, False),
        # Unknown fields are not hyperparameters of the model
        ({"neighborhood": 50, "neighbors": [50, 100]}, False)
    ])
    def test_requires_hyperopt(self, model, expected):
        config = build_namespace(config_path=config_path, config_data=_sample_config({"models": {"ItemKNN": model}}))

        # Lists and distributions are search spaces
        assert requires_hyperopt(config.models["ItemKNN"]) == expected

    @pytest.mark.parametrize("device,expected", [(None, None), ("CUDA:1", "cuda:1"), ("mps", "mps")])
    def test_device(self, device, expected):
        config = build_namespace(config_path=config_path, config_data=_sample_config({"device": device}))

        # Lowercase, and never resolved as a path
        assert config.device == expected

    def test_top_k(self):
        config_data = _sample_config({"evaluation": {"metrics": ["nDCG", "HR"], "cutoffs": [5], "top_k": 20}})

        config = build_namespace(config_path=config_path, config_data=config_data)

        # Longer lists than the cutoffs need (e.g. to write them)
        assert (config.evaluation.cutoffs, config.evaluation.top_k) == ([5], 20)

    def test_output(self):
        config_data = _sample_config({"output": {"weights": "../weights/{0}"}})

        config = build_namespace(config_path=config_path, config_data=config_data)

        # Resolved like every other path; the folders not given keep their defaults
        assert config.output.weights == path_absolute(path_joiner(parent_dir(config_path), "..", "weights", "demo"))
        assert config.output.recs.endswith(path_joiner("results", "demo", "recs"))

    def test_restore_with_fixed_hyperparameters(self):
        config_data = _sample_config({
            "models": {"ItemKNN": {"meta": {"restore": True}, "neighborhood": 50}}
        })

        config = build_namespace(config_path=config_path, config_data=config_data)

        assert config.models["ItemKNN"].meta.restore


class TestNamespaceFailures:

    @pytest.mark.parametrize("params", p["invalid_target_for_mixed_session_strategies"])
    def test_invalid_target_for_mixed_session_strategies(self, params):
        config_data = _sample_config({
            "evaluation": {
                "protocol": {"target": params["target"]}
            },
            "models": {**_flat_model, **_session_model}
        })

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_splitting_for_mixed_session_strategies"])
    def test_invalid_splitting_for_mixed_session_strategies(self, params):
        config_data = _sample_config({
            "splitting": {
                "test_splitting": params["test_splitting"]
            },
            "evaluation": {
                "protocol": {"target": "last"}
            },
            "models": {**_flat_model, **_session_model}
        })

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_splitting_for_evaluation_target"])
    def test_invalid_evaluation_target(self, params):
        config_data = _sample_config({
            "splitting": params["splitting"],
            "evaluation": {
                "protocol": {"target": "last"}
            }
        })

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_evaluation_target_for_session_models"])
    def test_invalid_evaluation_target_for_session_models(self, params):
        config_data = _sample_config({
            "evaluation": {
                "protocol": {"target": params["target"]}
            },
            "models": _session_model
        }, load_as_session_only=True)

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_pretrained_weights"])
    def test_invalid_pretrained_weights(self, params):
        config_data = _sample_config({
            "models": {"AMF": {"meta": {"load_pretrained": "weights.pth", **params["meta"]}}}
        })

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    def test_as_config_of_other_value(self):
        with pytest.raises(TypeError):
            as_config(EvaluationConfig, [5])

    def test_recommender_config_of_invalid_value(self):
        with pytest.raises(ValueError):
            recommender_config_class(BPRMF)(factors="many")

    @pytest.mark.parametrize("params", p["invalid_external_recs"])
    def test_invalid_external_recs(self, params):
        config_data = _sample_config({
            "external_recs": [params["external_recs"]]
        })

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_top_k"])
    def test_invalid_top_k(self, params):
        config_data = _sample_config({"evaluation": {"metrics": ["nDCG", "HR"], **params["evaluation"]}})

        with pytest.raises(ValueError, match="top_k"):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_device"])
    def test_invalid_device(self, params):
        config_data = _sample_config({"device": params["device"]})

        with pytest.raises(ValueError, match="device"):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["invalid_logging"])
    def test_invalid_logging(self, params):
        config_data = _sample_config({"logging": params["logging"]})

        with pytest.raises(ValueError):
            build_namespace(config_path=config_path, config_data=config_data)

    @pytest.mark.parametrize("params", p["restore_with_search_space"])
    def test_restore_with_search_space(self, params):
        config_data = _sample_config({
            "models": {"ItemKNN": {"meta": {"restore": True}, **params["model"]}}
        })

        with pytest.raises(ValueError, match="restore"):
            build_namespace(config_path=config_path, config_data=config_data)


if __name__ == '__main__':
    pytest.main()
