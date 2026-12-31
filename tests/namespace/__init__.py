from elliot.utils.folder import path_joiner
from tests import test_path, generate_param_combinations


config_path = path_joiner(test_path, "configs", "test.yml")


# Namespace

params_namespace_fail = {
    "invalid_target_for_mixed_session_strategies": generate_param_combinations(
        ["target"],
        {"target": ["all", "first", "random", "successive"]}
    ),
    "invalid_splitting_for_mixed_session_strategies": generate_param_combinations(
        ["test_splitting"],
        {
            "test_splitting": [
                {"strategy": "temporal_holdout", "leave_n_out": 2},
                {"strategy": "temporal_holdout", "test_ratio": 0.2},
                {"strategy": "fixed_timestamp", "timestamp": 1000}
            ]
        }
    ),
    # Prefix-based targets need a temporal splitting
    "invalid_splitting_for_evaluation_target": generate_param_combinations(
        ["splitting"],
        {
            "splitting": [
                {"test_splitting": {"strategy": "random_holdout", "test_ratio": 0.2}},
                {
                    "test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2},
                    "validation_splitting": {"strategy": "random_cross_validation", "folds": 2}
                }
            ]
        }
    ),
    "invalid_evaluation_target_for_session_models": generate_param_combinations(
        ["target"],
        {"target": ["all", "first"]}
    ),
    # Loaded pretrained weights start a training, and skip the pretraining
    "invalid_pretrained_weights": generate_param_combinations(
        ["meta"],
        {"meta": [{"restore": True}, {"save_pretrained": True}]}
    ),
    # Recommendations come from a file or from a folder, the name only of a file
    "invalid_external_recs": generate_param_combinations(
        ["external_recs"],
        {
            "external_recs": [
                {},
                {"path": "recs.tsv", "folder": "recs"},
                {"folder": "recs", "name": "recs"},
                {"path": "recs.tsv", "id_space": "internal"}
            ]
        }
    ),
    # The recommendation lists must reach every cutoff
    "invalid_top_k": generate_param_combinations(
        ["evaluation"],
        {"evaluation": [{"cutoffs": [10, 20], "top_k": 10}, {"cutoffs": [20], "top_k": 19}]}
    ),
    "invalid_device": generate_param_combinations(
        ["device"],
        {"device": ["tpu", "cuda:first", "1", "gpu"]}
    ),
    "invalid_logging": generate_param_combinations(
        ["logging"],
        {"logging": [{"console_level": "VERBOSE"}, {"file_level": 10}, {"max_bytes": -1}, {"backup_count": -1}]}
    ),
    # Restored weights are those of a single configuration
    "restore_with_search_space": generate_param_combinations(
        ["model"],
        {"model": [{"neighborhood": [50, 100]}, {"neighborhood": ["quniform", 50, 100, 10]}]}
    )
}
