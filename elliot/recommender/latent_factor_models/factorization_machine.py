"""
Module description:

"""


import torch
from torch import nn

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import ContextRecommender
from elliot.recommender.init import xavier_uniform_init
from elliot.recommender.losses import EmbLoss
from elliot.utils.registry import model_registry


@model_registry.register()
class FM(ContextRecommender):
    """
    Factorization Machines

    For further details, please refer to the `paper <https://ieeexplore.ieee.org/document/5694074>`_

    The features of a (user, item) pair are the user, the item and the item's attributes.

    Args:
        factors: Number of factors of feature embeddings
        lr: Learning rate
        l_w: Regularization coefficient

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        FM:
          meta:
            save_recs: True
          epochs: 10
          batch_size: 512
          factors: 10
          lr: 0.001
          l_w: 0.1
    """

    loaders = ["ItemAttributes"]

    # Model hyperparameters
    factors: int = 10
    lr: float = 0.001
    l_w: float = 0.1

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        # Loss and optimizer
        self.loss = nn.MSELoss()
        self.reg_loss = EmbLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        # Sampler configuration
        self.sampler_config = {
            "name": "PointWisePosNegRatingsSampler"
        }

        # Init embedding weights
        self.apply(xavier_uniform_init)

        # Move to device
        self.to(self._device)

    def forward(self, users, items):
        """The score of each pair, and the weighted embeddings of its features.

        The features of the pairs are gathered once, for both the first- and the
        second-order terms, and their embeddings are returned for the regularization.

        Args:
            users (Tensor): User indices, shape `(batch,)`.
            items (Tensor): Item indices, shape `(batch,)`.

        Returns:
            Tuple[Tensor, Tensor]: The scores, shape `(batch,)`, and the embeddings,
                shape `(batch, n_slots, factors)`.
        """
        features, values, _ = self._pair_features(users, items)
        embeddings = self.feature_embedding(features) * values.unsqueeze(-1)
        linear = (self.first_order(features).squeeze(-1) * values).sum(dim=1) + self.global_bias

        # Second-order interactions of every pair of features: ((sum v)^2 - sum v^2) / 2
        interactions = 0.5 * (embeddings.sum(dim=1).pow(2) - embeddings.pow(2).sum(dim=1)).sum(dim=-1)
        return linear + interactions, embeddings

    def train_step(self, batch, *args):
        user, item, label = [x.to(self._device) for x in batch]

        output, embeddings = self.forward(user, item)

        reg = self.l_w * self.reg_loss(embeddings)
        loss = self.loss(output, label.float()) + reg

        return loss

    def _own_terms(self, features, indices):
        """The sum of the weighted feature embeddings of each user (or item), and the
        terms of its score involving only its own features.

        The features of a pair are those of its user and of its item, so with U and I
        the sums of their weighted embeddings the score splits exactly into
        own(user) + own(item) + U·I + global bias, where own() is the first-order term
        plus the second-order interactions among the entity's own features.

        Args:
            features (Tuple[Tensor, Tensor, Tensor]): The indices, values and fields
                of the features of every user (or item).
            indices (Tensor): The users (or items).

        Returns:
            Tuple[Tensor, Tensor]: The sums, shape `(n, factors)`, and the own terms,
                shape `(n,)`.
        """
        feature_ids, values = features[0][indices], features[1][indices]
        embeddings = self.feature_embedding(feature_ids) * values.unsqueeze(-1)
        total = embeddings.sum(dim=1)

        linear = (self.first_order(feature_ids).squeeze(-1) * values).sum(dim=1)
        interactions = 0.5 * (total.pow(2).sum(dim=-1) - embeddings.pow(2).sum(dim=(1, 2)))
        return total, linear + interactions

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_sums, user_terms = self._own_terms(self._user_features, user_indices.to(self._device))

        # Item terms are the same for every user: computed once per evaluation
        item_sums, item_terms = self._cached(
            "item_terms",
            lambda: self._own_terms(self._item_features, torch.arange(self._num_items, device=self._device))
        )

        if item_indices is None:
            pairs = user_sums @ item_sums.T + item_terms.unsqueeze(0)
        else:
            items = item_indices.to(self._device).clamp(min=0)
            pairs = torch.einsum("bd,bnd->bn", user_sums, item_sums[items]) + item_terms[items]

        return pairs + user_terms.unsqueeze(1) + self.global_bias
