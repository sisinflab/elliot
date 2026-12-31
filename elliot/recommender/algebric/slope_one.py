"""
Module description:
Lemire, Daniel, and Anna Maclachlan. "Slope one predictors for online rating-based collaborative filtering."
Proceedings of the 2005 SIAM International Conference on Data Mining. Society for Industrial and Applied Mathematics
"""


import numpy as np
import torch

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TraditionalRecommender
from elliot.utils.registry import model_registry


@model_registry.register()
class SlopeOne(TraditionalRecommender):
    """
    Slope One Predictors for Online Rating-Based Collaborative Filtering

    For further details, please refer to the `paper <https://arxiv.org/abs/cs/0702144>`_

    The score of an item is the mean rating of the user, plus the mean deviation
    of the item's ratings from those of the items the user rated, over the items
    rated together with it.

    The paper predicts ratings: ranking the whole catalogue, the deviations of items
    rated by a handful of users are noise that pushes those items to the top. With
    ``shrinkage`` λ > 0, each deviation over c co-raters is scaled by c / (c + λ)
    (not in the paper), which makes the model usable for top-N recommendation.

    Args:
        shrinkage: Shrinkage λ of the deviations towards 0 (0, the default, is the paper's scheme)

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        SlopeOne:
          meta:
            save_recs: True
          shrinkage: 100
    """

    # Model hyperparameters
    shrinkage: float = 0.0

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        self._dev = None
        self._co_rated = None
        self._user_mean = None

        self.params_to_save = ['_dev', '_co_rated', '_user_mean']

    def estimate_bytes(self):
        # Two dense (items x items) float32 matrices, plus as many temporaries
        return 4 * self._num_items ** 2 * 4

    def initialize(self):
        ratings = self._train.astype(np.float32)
        rated = self._implicit_train

        # Users who rated both i and j, and the sum of their rating differences r_ui - r_uj
        freq = (rated.T @ rated).toarray()
        diff = (ratings.T @ rated - rated.T @ ratings).toarray()

        # Mean deviation diff / c, shrunk by c / (c + shrinkage)
        self._co_rated = (freq > 0).astype(np.float32)
        self._dev = np.divide(diff, freq + self.shrinkage, out=np.zeros_like(diff), where=freq > 0)
        self._user_mean = (
            np.ravel(ratings.sum(axis=1)) / np.maximum(np.ravel(rated.sum(axis=1)), 1)
        ).astype(np.float32)

    def predict(self, user_indices, item_indices=None, **kwargs):
        users = user_indices.numpy()
        rated = self._implicit_train[users]

        # Mean deviation of each item from the user's items rated together with it
        deviations = rated @ self._dev.T
        counts = rated @ self._co_rated.T
        mean_deviation = np.divide(deviations, counts, out=np.zeros_like(deviations), where=counts > 0)

        predictions = torch.from_numpy(self._user_mean[users, None] + mean_deviation)

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
