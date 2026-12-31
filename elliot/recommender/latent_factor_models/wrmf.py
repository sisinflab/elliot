"""
Module description:

"""


import numpy as np
import torch

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import NumpyRecommender
from elliot.recommender.init import normal_init
from elliot.utils.registry import model_registry
from elliot.utils import logging


@model_registry.register()
class WRMF(NumpyRecommender):
    """
    Weighted XXX Matrix Factorization

    For further details, please refer to the `paper <https://archive.siam.org/meetings/sdm06/proceedings/059zhangs2.pdf>`_

    Args:
        factors: Number of latent factors
        alpha: Confidence weight of the interactions
        l_w: Regularization coefficient

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        WRMF:
          meta:
            save_recs: True
          epochs: 10
          factors: 50
          alpha: 1
          l_w: 0.1
    """

    # Model hyperparameters
    factors: int = 10
    l_w: float = 0.1
    alpha: float = 1.0

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        # Use raw per-pair interaction counts as the confidence signal,
        # so a user repeating the same interaction contributes extra confidence
        self.C = self.alpha * self._interactions.sparse_counts

        # Embeddings
        self.X = np.empty((self._num_users, self.factors))
        self.Y = np.empty((self._num_items, self.factors))

        self.lambda_eye = self.l_w * np.eye(self.factors)

        # Init embedding weights
        self.modules = [self.X, self.Y]
        self.apply(normal_init)

        self.params_to_save = ['X', 'Y', 'C']

    def train_step(self, *args):
        C = self.C
        C_ = C.tocsc()
        YtY = self.Y.T @ self.Y

        # === USER UPDATES ===
        for u in logging.progress(range(self._num_users), desc="Updating users"):
            row_start, row_end = C.indptr[u], C.indptr[u + 1]
            item_idx = C.indices[row_start:row_end]
            Cu = C.data[row_start:row_end]

            if len(item_idx) == 0:
                continue

            Y_u = self.Y[item_idx]

            A = YtY + (Y_u.T * Cu) @ Y_u + self.lambda_eye
            b = (Y_u.T * (Cu + 1.0)) @ np.ones_like(Cu)
            self.X[u] = np.linalg.solve(A, b)

        # === ITEM UPDATES ===
        # Of the user factors just updated
        XtX = self.X.T @ self.X
        for i in logging.progress(range(self._num_items), desc="Updating items"):
            col_start, col_end = C_.indptr[i], C_.indptr[i + 1]
            user_idx = C_.indices[col_start:col_end]
            Ci = C_.data[col_start:col_end]

            if len(user_idx) == 0:
                continue

            X_i = self.X[user_idx]

            A = XtX + (X_i.T * Ci) @ X_i + self.lambda_eye
            b = (X_i.T * (Ci + 1.0)) @ np.ones_like(Ci)
            self.Y[i] = np.linalg.solve(A, b)

        return 0

    def predict(self, user_indices, item_indices=None, **kwargs):
        predictions = self.X[user_indices.numpy()] @ self.Y.T

        predictions = torch.from_numpy(predictions)

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
