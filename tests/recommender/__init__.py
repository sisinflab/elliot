from tests import generate_param_combinations


# Early stopping

params_early_stopping_fail = {
    "invalid": generate_param_combinations(
        [("monitor", "patience", "mode", "min_delta", "rel_delta", "baseline", "verbose")],
        {
            "monitor": ["loss", -3],
            "patience": [3, "invalid"],
            "mode": ["min", "invalid", [3]],
            "min_delta": [0.01, -3, "invalid"],
            "rel_delta": [0.05, -3, [3]],
            "baseline": [0.04, -3, "invalid"],
            "verbose": [True, "invalid"]
        }
    )
}


# Trainer

params_trainer_fail = {
    # The first validation epoch after the last epoch
    "late_validation": generate_param_combinations(
        [("epochs", "meta")],
        {
            "epochs": [1],
            "meta": [{"validation_rate": 2}]
        }
    ),
    # Pretrained weights of a model without pretraining
    "pretrained_without_pretraining": generate_param_combinations(
        ["meta"],
        {"meta": [{"save_pretrained": True}, {"load_pretrained": "weights.pth"}]}
    )
}


# Similarity

params_similarity_fail = {
    "invalid": generate_param_combinations(
        ["similarity"],
        {
            "similarity": ["invalid", "chi2", 3]
        }
    )
}


# BM25

params_bm25_fail = {
    "invalid": generate_param_combinations(
        ["k1", "b"],
        {
            "k1": [0, -1.2],
            "b": [-0.1, 1.5]
        }
    )
}


# Adversarial perturbation

params_perturbation_fail = {
    "invalid": generate_param_combinations(
        ["eps", "eps_iter", "nb_iter"],
        {
            "eps": [-0.1],
            "eps_iter": [0, -0.01],
            "nb_iter": [0, -2]
        },
        base={"eps": 0.1}
    )
}
