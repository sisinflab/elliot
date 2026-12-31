"""
Module description:

"""


from typing import List, Optional
import torch
from torch import nn, Tensor

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import PretrainMixin, TorchRecommender
from elliot.recommender.init import xavier_uniform_init
from elliot.recommender.losses import BPRLoss, EmbLoss
from elliot.recommender.modules import AdversarialPerturbation
from elliot.utils.registry import model_registry


@model_registry.register()
class AMF(PretrainMixin, TorchRecommender):
    """
    Adversarial Matrix Factorization

    For model details, please refer to the `paper <https://arxiv.org/abs/1808.03908>`_

    BPR-MF trained also against the FGSM perturbation of its embeddings (APR), presented
    by X. He et al.: pretrained as BPR-MF for `pretrain_epochs` epochs, then trained
    with APR for `epochs` epochs, among which the best one is selected.

    With `eval_perturbations` (in `meta`), every evaluation also scores the model under
    two perturbations of its embeddings against the BPR loss of the whole training set
    (its evaluation variants): the FGSM one (SSAP) and the MSAP one, presented by Anelli et al.
    in `paper <https://journals.flvc.org/FLAIRS/article/view/128443>`_.

    Args:
        meta:
            eval_perturbations: If True, every evaluation also scores the model under
                the SSAP and MSAP perturbations
        factors: Number of latent factor
        lr: Learning rate
        l_w: Regularization coefficient
        l_b: Regularization coefficient of bias
        eps: Perturbation Budget
        l_adv: Adversarial regularization coefficient
        pretrain_epochs: Number of BPR-MF epochs before the adversarial ones
        eps_iter: Size of every MSAP step (default: 2.5 * eps / nb_iter)
        nb_iter: Number of MSAP steps

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        AMF:
          meta:
            save_recs: True
            eval_perturbations: True
          pretrain_epochs: 5
          epochs: 5
          batch_size: 512
          factors: 200
          lr: 0.001
          l_w: 0.1
          l_b: 0.001
          eps: 0.1
          l_adv: 0.001
          nb_iter: 20
          eps_iter: 0.00001
    """

    # Model hyperparameters
    factors: int = 200
    lr: float = 0.001
    l_w: float = 0.1
    l_b: float = 0.001
    eps: float = 0.1
    l_adv: float = 0.001
    eps_iter: Optional[float] = None
    nb_iter: int = 1

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        # Perturbations of the embeddings, in training and while evaluating
        self._perturbation = AdversarialPerturbation(self.eps, self.eps_iter, self.nb_iter)
        self._eval_deltas: Optional[List[Tensor]] = None
        self._attack_generator = torch.Generator().manual_seed(seed)

        # Embeddings
        self.Gu = nn.Embedding(self._num_users, self.factors)
        self.Gi = nn.Embedding(self._num_items, self.factors)
        self.Bi = nn.Embedding(self._num_items, 1)

        # Loss and optimizer
        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()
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

    def forward(self, user, item, deltas: Optional[List[Tensor]] = None):
        gamma_u = self.Gu(user)
        gamma_i = self.Gi(item)
        if deltas is not None:
            # Perturbations of the whole user and item embedding tables
            gamma_u = gamma_u + deltas[0][user]
            gamma_i = gamma_i + deltas[1][item]

        xui = (gamma_u * gamma_i).sum(dim=1) + self.Bi(item).squeeze(-1)
        return xui

    def pretrain_step(self, batch, *args):
        """The regularized BPR loss of the batch (BPR-MF)."""
        batch = tuple(x.to(self._device) for x in batch)
        user, pos, neg = batch

        reg = (
            self.l_w * self.reg_loss(self.Gu(user), self.Gi(pos), self.Gi(neg)) +
            self.l_b * self.reg_loss(self.Bi(pos)) +
            self.l_b * self.reg_loss(self.Bi(neg)) / 10
        )
        return self._bpr(None, batch) + reg

    def train_step(self, batch, *args):
        """The BPR-MF loss plus the BPR loss under the FGSM perturbation of the
        embeddings against the batch (APR)."""
        batch = tuple(x.to(self._device) for x in batch)
        deltas = self._perturbation.fgsm(
            tensors=[self.Gu.weight, self.Gi.weight], loss_fn=self._bpr, batches=[batch]
        )
        return self.pretrain_step(batch) + self.l_adv * self._bpr(deltas, batch)

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_indices = user_indices.to(self._device)
        user_e = self.Gu(user_indices)
        item_table = self.Gi.weight
        if self._eval_deltas is not None:
            # Scored under the perturbation of an evaluation variant
            user_e = user_e + self._eval_deltas[0][user_indices]
            item_table = item_table + self._eval_deltas[1]

        # Compute predictions
        if item_indices is None:
            return user_e @ item_table.T + self.Bi.weight.T

        item_indices = item_indices.to(self._device).clamp(min=0)
        predictions = torch.einsum(
            "be,bse->bs", user_e, item_table[item_indices]
        ) + self.Bi(item_indices).squeeze(-1)
        return predictions

    def eval_variants(self) -> List[str]:
        """SSAP (FGSM) and MSAP, if `eval_perturbations` is set in `meta`."""
        if not getattr(self.model_config.meta, "eval_perturbations", False):
            return []
        return ["SSAP", "MSAP"]

    def set_eval_variant(self, name: Optional[str]):
        """Perturb the embeddings against the BPR loss of the whole training set, a
        fresh unrated item drawn for every pair, by the attack of the variant `name`;
        drop the perturbation with None."""
        super().set_eval_variant(name)
        self._eval_deltas = None
        if name is None:
            return

        attack = {"SSAP": self._perturbation.fgsm, "MSAP": self._perturbation.msap}[name]
        batches = AdversarialPerturbation.pairwise_batches(
            train=self._interactions.sparse,
            batch_size=self.model_config.batch_size,
            generator=self._attack_generator,
            device=self._device
        )
        # Summed (not averaged) over every block, so that the blocks 
        # add up to the loss of the training set
        self._eval_deltas = attack(
            tensors=[self.Gu.weight, self.Gi.weight],
            loss_fn=lambda deltas, batch: self._bpr(deltas, batch) * len(batch[0]),
            batches=batches
        )

    def _bpr(self, deltas: Optional[List[Tensor]], batch) -> Tensor:
        """The BPR loss of a batch of triples, with the embeddings 
        perturbed by `deltas`, if given."""
        user, pos, neg = batch
        return self.bpr_loss(
            self.forward(user, pos, deltas), self.forward(user, neg, deltas)
        )
