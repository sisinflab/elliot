"""
Module description:

"""

import torch
from torch import nn

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TorchRecommender
from elliot.recommender.init import xavier_uniform_init
from elliot.utils.registry import model_registry


@model_registry.register()
class GeneralizedMF(TorchRecommender):
    r"""
    Generalized Matrix Factorization (GMF).

    For further details, please refer to the
    `paper <https://arxiv.org/abs/1708.05031>`_.

    Args:
        mf_factors: Number of latent factors
        lr: Learning rate
        is_edge_weight_train: Whether to train the edge-weight vector and use sigmoid + BCE

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        GeneralizedMF:
          meta:
            save_recs: True
          epochs: 10
          batch_size: 512
          mf_factors: 10
          lr: 0.001
          is_edge_weight_train: True
    """

    # Model hyperparameters
    mf_factors: int = 10
    lr: float = 0.001
    is_edge_weight_train: bool = True

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(params, seed, interactions, *args, **kwargs)

        self.user_mf_embedding = nn.Embedding(self._num_users, self.mf_factors, dtype=torch.float32)
        self.item_mf_embedding = nn.Embedding(self._num_items, self.mf_factors, dtype=torch.float32)

        if self.is_edge_weight_train:
            self.edge_weight = nn.Parameter(torch.empty(self.mf_factors, 1, dtype=torch.float32))
            self.loss = nn.BCELoss()
        else:
            self.register_buffer("edge_weight", torch.ones(self.mf_factors, 1, dtype=torch.float32))
            self.loss = nn.MSELoss()

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        # Sampler configuration
        self.sampler_config = {
            "name": "PointWisePosNegSampler"
        }

        self.apply(xavier_uniform_init)

        if self.is_edge_weight_train:
            nn.init.xavier_uniform_(self.edge_weight)

        self.to(self._device)

    def forward(self, user, item):
        user_mf_e = self.user_mf_embedding(user)
        item_mf_e = self.item_mf_embedding(item)
        mf_output = user_mf_e * item_mf_e
        output = torch.matmul(mf_output, self.edge_weight).squeeze(-1)

        if self.is_edge_weight_train:
            output = torch.sigmoid(output)

        return output

    def train_step(self, batch, *args):
        user, item, label = [x.to(self._device) for x in batch]
        output = self.forward(user, item)
        return self.loss(output, label.float())

    def predict(self, user_indices, item_indices=None, **kwargs):
        # (p_u * q_i) @ h = (p_u * h) @ q_i: every pair at once, as a matrix product
        users = self.user_mf_embedding(user_indices.to(self._device)) * self.edge_weight.squeeze(-1)

        if item_indices is None:
            output = users @ self.item_mf_embedding.weight.T
        else:
            items = self.item_mf_embedding(item_indices.to(self._device).clamp(min=0))
            output = torch.einsum("bd,bnd->bn", users, items)

        if self.is_edge_weight_train:
            output = torch.sigmoid(output)

        return output
