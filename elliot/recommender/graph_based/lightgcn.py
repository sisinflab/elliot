import torch
from torch import nn

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import GraphBasedMixin, TorchRecommender
from elliot.recommender.init import xavier_normal_init
from elliot.recommender.losses import BPRLoss, EmbLoss
from elliot.utils.registry import model_registry


@model_registry.register()
class LightGCN(GraphBasedMixin, TorchRecommender):
    """
    LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation

    For further details, please refer to the `paper <https://dl.acm.org/doi/10.1145/3397271.3401063>`_

    Args:
        lr: Learning rate
        epochs: Number of epochs
        factors: Number of latent factors
        batch_size: Batch size
        l_w: Regularization coefficient
        n_layers: Number of stacked propagation layers

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        LightGCN:
          meta:
            save_recs: True
          learning_rate: 0.0005
          epochs: 50
          batch_size: 512
          factors: 64
          lambda_weights: 0.1
          n_layers: 2
    """

    # Model hyperparameters
    factors: int = 10
    n_layers: int = 1
    learning_rate: float = 0.0005
    lambda_weights: float = 0.01

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super(LightGCN, self).__init__(params, seed, interactions, *args, **kwargs)

        # Embeddings
        self.Gu = nn.Embedding(self._num_users, self.factors, dtype=torch.float32)
        self.Gi = nn.Embedding(self._num_items, self.factors, dtype=torch.float32)

        # Adjacency matrix, pre-normalized since propagation is a plain matmul
        self.adj = self.get_adj_mat(normalize=True)

        # Vectorized normalization for embedding
        self.alpha = torch.tensor([1 / (k + 1) for k in range(self.n_layers + 1)], device=self._device)

        # Loss and optimizer
        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        # Sampler configuration
        self.sampler_config = {
            "name": "PairWiseSampler"
        }

        # Init embedding weights
        self.apply(xavier_normal_init)

        # Move to device
        self.to(self._device)

    def forward(self):
        ego_embeddings = self.get_ego_embeddings(self.Gu, self.Gi)
        embeddings_list = [ego_embeddings]

        # This will handle the propagation layer by layer.
        # This is used later to correctly multiply each layer by
        # the corresponding value of alpha
        current_embeddings = ego_embeddings
        for _ in range(self.n_layers):
            current_embeddings = self.adj.matmul(current_embeddings)
            embeddings_list.append(current_embeddings)

        # Aggregate embeddings using the alpha value
        lightgcn_all_embeddings = torch.zeros_like(ego_embeddings, device=self._device)
        for k in range(len(embeddings_list)):
            lightgcn_all_embeddings += embeddings_list[k] * self.alpha[k]

        # Split into user and item embeddings
        user_all_embeddings, item_all_embeddings = torch.split(
            lightgcn_all_embeddings, [self._num_users, self._num_items]
        )
        return user_all_embeddings, item_all_embeddings

    def train_step(self, batch, *args):
        user, pos, neg = [x.to(self._device) for x in batch]

        # Get propagated embeddings
        user_e_all, item_e_all = self.forward()

        # Get embeddings for current batch users and items
        u_embeddings = user_e_all[user]
        pos_embeddings = item_e_all[pos]
        neg_embeddings = item_e_all[neg]

        # Calculate BPR Loss
        xu_pos = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
        xu_neg = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)

        main_loss = self.bpr_loss(xu_pos, xu_neg)
        reg_loss = self.lambda_weights * self.reg_loss(
            self.Gu.weight[user], self.Gi.weight[pos], self.Gi.weight[neg]
        )

        return main_loss + reg_loss

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_e_all, item_e_all = self.propagate_embeddings()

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
