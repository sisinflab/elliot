from elliot.utils.folder import path_joiner
from tests import test_path, generate_param_combinations


external_dataset_path = path_joiner(test_path, "recommender", "external", "dataset.tsv")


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


# Losses

params_bpr_loss_fail = {
    "invalid": generate_param_combinations(
        ["reduction"],
        {"reduction": ["none", "invalid", 3]}
    )
}

params_gbce_loss_fail = {
    "invalid": generate_param_combinations(
        ["neg_samples", "t"],
        {
            "neg_samples": [0, -1],
            "t": [-0.1, 1.5]
        },
        base={"neg_samples": 4, "num_items": 10, "t": 0.5}
    )
}


# External recommendations

params_external_recs_fail = {
    # A file with no row, or without the user and item columns
    "invalid_file": generate_param_combinations(
        ["content"],
        {"content": ["", "u1\n"]}
    ),
    "invalid_id_space": generate_param_combinations(
        ["id_space"],
        {"id_space": ["internal", None]}
    )
}
