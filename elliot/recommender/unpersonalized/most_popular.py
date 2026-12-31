"""
Module description:

"""


import numpy as np
import torch

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TraditionalRecommender
from elliot.utils.registry import model_registry


@model_registry.register()
class MostPop(TraditionalRecommender):
    """
    Most Popular: recommends to every user the items with the most interactions.

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        MostPop:
          meta:
            save_recs: True
    """

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        self._popularity = None

        self.params_to_save = ['_popularity']

    def initialize(self):
        # Number of users who interacted with each item
        self._popularity = torch.from_numpy(np.ravel(self._implicit_train.sum(axis=0)))

    def predict(self, user_indices, item_indices=None, **kwargs):
        predictions = self._popularity.repeat(len(user_indices), 1)

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
