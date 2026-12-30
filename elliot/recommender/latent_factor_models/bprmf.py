"""
Module description:

"""


import numpy as np
import torch
from scipy.special import expit

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import NumpyRecommender
from elliot.recommender.init import normal_init, xavier_uniform_init
from elliot.utils.registry import model_registry


@model_registry.register()
class BPRMF(NumpyRecommender):
    # Model hyperparameters
    factors: int = 10
    learning_rate: float = 0.05
    lambda_bias: float = 0.0
    lambda_user: float = 0.0025
    lambda_pos_i: float = 0.0025
    lambda_neg_i: float = 0.00025

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(params, seed, interactions, *args, **kwargs)

        # Embeddings
        self._user_factors = np.empty((self._num_users, self.factors), dtype=np.float32)
        self._item_factors = np.empty((self._num_items, self.factors), dtype=np.float32)
        self._user_bias = np.empty(self._num_users, dtype=np.float32)
        self._item_bias = np.empty(self._num_items, dtype=np.float32)

        # Global bias
        self._global_bias = 0

        # Sampler configuration
        self.sampler_config = {
            "name": "PairWiseSampler"
        }

        # Init embedding weights
        self.modules = [self._user_factors, self._item_factors, self._user_bias, self._item_bias]
        self.bias = [self._user_bias, self._item_bias]
        self.apply(xavier_uniform_init)

        self.params_to_save = ['_user_bias', '_item_bias', '_user_factors', '_item_factors']

    def train_step(self, batch, *args):
        users, pos_items, neg_items = [b.numpy() for b in batch]
        if not len(users):
            return 0.0

        batch_loss = 0.0

        for u, i, j in zip(users, pos_items, neg_items):
            # Extract embeddings
            u_factors = self._user_factors[u]
            i_factors = self._item_factors[i]
            j_factors = self._item_factors[j]
            b_i = self._item_bias[i]
            b_j = self._item_bias[j]

            # Compute scores difference (avoid inf - inf)
            x_uij = u_factors @ (i_factors - j_factors) + (b_i - b_j)

            # BPR loss
            z = expit(-x_uij)

            lr = self.learning_rate

            # Accumulate loss (logistic) + regularization
            batch_loss += np.logaddexp(0, -x_uij)
            batch_loss += 0.5 * (
                self.lambda_user * np.sum(u_factors ** 2) +
                self.lambda_pos_i * np.sum(i_factors ** 2) +
                self.lambda_neg_i * np.sum(j_factors ** 2) +
                self.lambda_bias * (b_i ** 2 + b_j ** 2)
            )

            # Bias updates
            self._item_bias[i] += lr * (z - self.lambda_bias * b_i)
            self._item_bias[j] += lr * (-z - self.lambda_bias * b_j)

            # User factors update
            delta_u = (i_factors - j_factors) * z - self.lambda_user * u_factors
            self._user_factors[u] += lr * delta_u

            # Positive item update
            delta_i = u_factors * z - self.lambda_pos_i * i_factors
            self._item_factors[i] += lr * delta_i

            # Negative item update
            delta_j = -u_factors * z - self.lambda_neg_i * j_factors
            self._item_factors[j] += lr * delta_j

        return batch_loss / float(len(users))

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_indices = user_indices.numpy()

        user_embeddings = self._user_factors[user_indices]
        user_bias = self._user_bias[user_indices]

        if item_indices is None:
            item_embeddings = self._item_factors
            item_bias = self._item_bias[None, :]
            einsum_string = "be,ie->bi"
        else:
            item_indices = item_indices.clamp(min=0).numpy()
            item_embeddings = self._item_factors[item_indices]
            item_bias = self._item_bias[item_indices]
            einsum_string = "be,bse->bs"

        predictions = (
            np.einsum(
                einsum_string, user_embeddings, item_embeddings
            )
            + user_bias[:, None]
            + item_bias
            + self._global_bias
        )

        predictions = torch.from_numpy(predictions)
        return predictions
