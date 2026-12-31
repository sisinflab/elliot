"""
Module description:

"""



import numpy as np
import torch
from sklearn.utils.extmath import safe_sparse_dot

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TraditionalRecommender
from elliot.utils.registry import model_registry
from elliot.utils import logging


@model_registry.register()
class EASER(TraditionalRecommender):
    # Model hyperparameters
    l_w: float = 1000

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

    def estimate_bytes(self):
        # Dense (items x items) float64 matrices: the Gram matrix, its inverse,
        # the copy LAPACK inverts and the weights
        return 4 * self._num_items ** 2 * 8

    def initialize(self):
        t = logging.progress()
        t.set_description("Setting up")

        S = safe_sparse_dot(self._train.T, self._train, dense_output=True)

        diagonal_indices = np.diag_indices(S.shape[0])
        S[diagonal_indices] += self.l_w

        t.set_description("Computing")

        P = np.linalg.inv(S)
        similarity_matrix = P / (-np.diag(P))

        t.set_description("Done")

        similarity_matrix[diagonal_indices] = 0.0

        self.similarity_matrix = similarity_matrix

    def predict(self, user_indices, item_indices=None, **kwargs):
        predictions = self._train[user_indices.numpy()] @ self.similarity_matrix

        predictions = torch.from_numpy(predictions)

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
