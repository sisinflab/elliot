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
class MF(TorchRecommender):
    """
    Matrix Factorization

    For further details, please refer to the `paper <https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf>`_

    Args:
        factors: Number of latent factors
        lr: Learning rate
        reg: Regularization coefficient

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        MF:
          meta:
            save_recs: True
          epochs: 10
          batch_size: 512
          factors: 10
          learning_rate: 0.001
          lambda_weights: 0.1
    """

    # Model hyperparameters
    factors: int = 10
    learning_rate: float = 0.001
    lambda_weights: float = 0.1

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super(MF, self).__init__(params, seed, interactions, *args, **kwargs)

        # Embeddings
        self.user_mf_embedding = nn.Embedding(self._num_users, self.factors, dtype=torch.float32)
        self.item_mf_embedding = nn.Embedding(self._num_items, self.factors, dtype=torch.float32)

        # Loss and optimizer
        self.loss = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        # Sampler configuration
        self.sampler_config = {
            "name": "PointWisePosNegSampler"
        }

        # Init embedding weights
        self.apply(xavier_uniform_init)

        # Move to device
        self.to(self._device)

    def forward(self, user, item):
        u = self.user_mf_embedding(user)
        i = self.item_mf_embedding(item)

        return torch.mul(u, i).sum(dim=1)

    def train_step(self, batch, *args):
        user, pos, label = [x.to(self._device) for x in batch]

        output = self.forward(user, pos)

        # L2 of the batch's embeddings, averaged over the batch like the loss
        reg = (
            self.user_mf_embedding.weight[user].pow(2).sum() +
            self.item_mf_embedding.weight[pos].pow(2).sum()
        ) / len(user)
        loss = self.loss(label.float(), output) + self.lambda_weights * reg

        return loss

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_e_all = self.user_mf_embedding.weight
        item_e_all = self.item_mf_embedding.weight

        # Select only the embeddings in the current batch
        user_embeddings = user_e_all[user_indices]

        # Compute predictions
        if item_indices is None:
            item_embeddings = item_e_all
            einsum_string = "be,ie->bi"
        else:
            item_embeddings = item_e_all[item_indices.clamp(min=0)]
            einsum_string = "be,bse->bs"

        predictions = torch.einsum(
            einsum_string, user_embeddings, item_embeddings
        )

        return predictions
