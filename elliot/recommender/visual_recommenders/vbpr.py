"""
Module description:

"""


from typing import Tuple
import torch
from torch import nn, Tensor

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TorchRecommender
from elliot.recommender.init import xavier_uniform_init
from elliot.recommender.losses import BPRLoss, EmbLoss, L2Loss
from elliot.recommender.modules import ItemFeatures
from elliot.utils.registry import model_registry


@model_registry.register()
class VBPR(TorchRecommender):
    """
    VBPR: Visual Bayesian Personalized Ranking from Implicit Feedback

    For further details, please refer to the `paper <http://www.aaai.org/ocs/index.php/AAAI/AAAI16/paper/view/11914>`_

    BPR-MF with item biases, plus the preference of each user for the projection
    of the items' visual features (`visual_features`), and a visual bias.

    Args:
        lr: Learning rate
        epochs: Number of epochs
        factors: Number of latent factors
        factors_d: Dimension of visual factors
        batch_size: Batch size
        l_w: Regularization coefficient
        l_b: Regularization coefficient of bias
        l_e: Regularization coefficient of projection matrix

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        VBPR:
          meta:
            save_recs: True
          lr: 0.0005
          epochs: 50
          factors: 100
          factors_d: 20
          batch_size: 128
          l_w: 0.000025
          l_b: 0
          l_e: 0.002
    """

    loaders = ["VisualAttributes"]

    # Model hyperparameters
    factors: int = 100
    factors_d: int = 20
    lr: float = 0.0005
    l_w: float = 0.000025
    l_b: float = 0.0
    l_e: float = 0.002

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        # Visual features of the items
        self._features = ItemFeatures(self._side_info.get(self.loaders[0])["visual_features"], self._device)
        num_features = self._features.row_shape[0]

        # Embeddings, visual projection and visual bias
        self.Gu = nn.Embedding(self._num_users, self.factors)
        self.Gi = nn.Embedding(self._num_items, self.factors)
        self.Bi = nn.Embedding(self._num_items, 1)
        self.Tu = nn.Embedding(self._num_users, self.factors_d)
        self.E = nn.Linear(num_features, self.factors_d, bias=False)
        self.Bp = nn.Linear(num_features, 1, bias=False)

        # Loss and optimizer
        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()
        self.l2_loss = L2Loss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        # Sampler configuration
        self.sampler_config = {
            "name": "PairWiseSampler"
        }

        # Init embedding weights
        self.bias = [self.Bi]
        self.apply(xavier_uniform_init)

        # Move to device
        self.to(self._device)

    def forward(self, user, item):
        features = self._features[item]
        latent = (self.Gu(user) * self.Gi(item)).sum(dim=-1) + self.Bi(item).squeeze(-1)
        visual = (self.Tu(user) * self.E(features)).sum(dim=-1) + self.Bp(features).squeeze(-1)
        return latent + visual

    def train_step(self, batch, *args):
        user, pos, neg = [x.to(self._device) for x in batch]

        xu_pos = self.forward(user, pos)
        xu_neg = self.forward(user, neg)

        reg = (
            self.l_w * self.reg_loss(self.Gu(user), self.Gi(pos), self.Gi(neg), self.Tu(user)) +
            self.l_b * self.reg_loss(self.Bi(pos)) +
            self.l_b * self.reg_loss(self.Bi(neg)) / 10 +
            self.l_e * 0.5 * self.l2_loss(self.E.weight, self.Bp.weight)
        )
        loss = self.bpr_loss(xu_pos, xu_neg) + reg

        return loss

    def _project_items(self) -> Tuple[Tensor, Tensor]:
        """The visual projection and bias of every item, a block of items at a time."""
        projections, biases = [], []
        for items in torch.arange(self._num_items, device=self._device).split(self.model_config.eval_batch_size):
            features = self._features[items]
            projections.append(self.E(features))
            biases.append(self.Bp(features).squeeze(-1))
        return torch.cat(projections), torch.cat(biases)

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_indices = user_indices.to(self._device)
        projections, biases = self._cached("item_projections", self._project_items)

        gamma_u, theta_u = self.Gu(user_indices), self.Tu(user_indices)
        if item_indices is None:
            latent = gamma_u @ self.Gi.weight.T + self.Bi.weight.T
            visual = theta_u @ projections.T + biases
        else:
            item_indices = item_indices.to(self._device).clamp(min=0)
            latent = torch.einsum("be,bse->bs", gamma_u, self.Gi(item_indices)) + self.Bi(item_indices).squeeze(-1)
            visual = torch.einsum("be,bse->bs", theta_u, projections[item_indices]) + biases[item_indices]

        return latent + visual
