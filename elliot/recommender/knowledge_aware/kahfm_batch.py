"""
Module description:

"""


import torch
from torch import nn
from sklearn.preprocessing import normalize

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import KnowledgeAwareMixin, TorchRecommender
from elliot.recommender.init import zeros_init
from elliot.recommender.losses import BPRLoss, EmbLoss
from elliot.recommender.modules import TFIDF
from elliot.utils.registry import model_registry


@model_registry.register()
class KaHFMBatch(KnowledgeAwareMixin, TorchRecommender):
    """
    Knowledge-aware Hybrid Factorization Machines (Batch Variant)

    Vito Walter Anelli and Tommaso Di Noia and Eugenio Di Sciascio and Azzurra Ragone and Joseph Trotta
    "How to Make Latent Factors Interpretable by Feeding Factorization Machines with Knowledge Graphs", ISWC 2019 Best student Research Paper
    For further details, please refer to the `paper <https://doi.org/10.1007/978-3-030-30793-6_3>`_

    Vito Walter Anelli and Tommaso Di Noia and Eugenio Di Sciascio and Azzurra Ragone and Joseph Trotta
    "Semantic Interpretation of Top-N Recommendations", IEEE TKDE 2020
    For further details, please refer to the `paper <https://doi.org/10.1109/TKDE.2020.3010215>`_

    One latent factor per KG feature: the factors of an item start from the TF-IDF
    of its features, those of a user from the mean of the factors of its items.

    Args:
        lr: Learning rate
        l_w: Weight regularization
        l_b: Bias regularization

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        KaHFMBatch:
          meta:
            hyper_max_evals: 20
            hyper_opt_alg: tpe
            validation_rate: 1
            verbose: True
            save_weights: True
            save_recs: True
            validation_metric: nDCG@10
          epochs: 100
          batch_size: 512
          lr: 0.0001
          l_w: 0.005
          l_b: 0
    """

    loaders = ["ChainedKG"]

    # Model hyperparameters
    lr: float = 0.0001
    l_w: float = 0.005
    l_b: float = 0.0

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(params, seed, interactions, *args, **kwargs)

        # TF-IDF of the item features, and mean of them over the items of each user
        item_factors = TFIDF(l2_norm=True).transform(self.get_item_kg_features())
        user_factors = normalize(self._interactions.sparse, norm="l1", axis=1) @ item_factors

        # Embeddings
        self.Gu = nn.Embedding(self._num_users, item_factors.shape[1])
        self.Gi = nn.Embedding(self._num_items, item_factors.shape[1])
        self.Bi = nn.Embedding(self._num_items, 1)

        # Loss and optimizer
        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()
        # One factor per feature makes the embeddings wide: the fused update halves the time of a step
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, fused=True)

        # Sampler configuration
        self.sampler_config = {
            "name": "PairWiseSampler"
        }

        # Init embedding weights
        with torch.no_grad():
            self.Gu.weight.copy_(torch.as_tensor(user_factors.toarray()))
            self.Gi.weight.copy_(torch.as_tensor(item_factors.toarray()))
        zeros_init(self.Bi)

        # Move to device
        self.to(self._device)

    def forward(self, user, item):
        xui = (self.Gu(user) * self.Gi(item)).sum(dim=1) + self.Bi(item).squeeze(-1)
        return xui

    def train_step(self, batch, *args):
        user, pos, neg = [x.to(self._device) for x in batch]

        xu_pos = self.forward(user, pos)
        xu_neg = self.forward(user, neg)

        reg = (
            self.l_w * self.reg_loss(self.Gu(user), self.Gi(pos), self.Gi(neg)) +
            self.l_b * self.reg_loss(self.Bi(pos)) +
            self.l_b * self.reg_loss(self.Bi(neg)) / 10
        )
        loss = self.bpr_loss(xu_pos, xu_neg) + reg

        return loss

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_e = self.Gu(user_indices.to(self._device))

        # Compute predictions
        if item_indices is None:
            return user_e @ self.Gi.weight.T + self.Bi.weight.T

        item_indices = item_indices.to(self._device).clamp(min=0)
        predictions = (
            torch.einsum("be,bse->bs", user_e, self.Gi(item_indices)) +
            self.Bi(item_indices).squeeze(-1)
        )
        return predictions
