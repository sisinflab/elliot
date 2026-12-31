"""
Module description:

"""


import torch
from torch import nn

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TorchRecommender
from elliot.recommender.init import normal_init
from elliot.recommender.losses import EmbLoss
from elliot.utils.registry import model_registry


@model_registry.register()
class NAIS(TorchRecommender):
    """
    NAIS: Neural Attentive Item Similarity Model for Recommendation

    For further details, please refer to the `paper <https://arxiv.org/abs/1809.07053>`_

    The score of an item is the similarity of its embedding with those of the
    items of the user (the item itself excluded), weighted by an attention network.

    Args:
        factors: Number of latent factors
        algorithm: Input of the attention network, from the history and the target item embeddings ('concat', 'product')
        weight_size: Number of units of the attention network
        lr: Learning rate
        l_w: Regularization coefficient
        l_b: Bias regularization coefficient
        alpha: Exponent of the normalization by the number of items of the user, in [0, 1]
        beta: Smoothing exponent of the attention softmax
        neg_samples: Number of negative items sampled per positive one
        batch_eval_items: Number of items scored at a time, per user, in evaluation

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        NAIS:
          meta:
            save_recs: True
          factors: 100
          batch_size: 512
          algorithm: concat
          weight_size: 32
          lr: 0.001
          l_w: 0.001
          l_b: 0.001
          alpha: 0.5
          beta: 0.5
          neg_samples: 1
    """

    # Model hyperparameters
    factors: int = 64
    algorithm: str = "concat"
    weight_size: int = 32
    lr: float = 0.001
    l_w: float = 0.001
    l_b: float = 0.001
    alpha: float = 0.5
    beta: float = 0.5
    neg_samples: int = 1
    batch_eval_items: int = 16

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        if self.algorithm not in ("concat", "product"):
            raise ValueError(f"NAIS algorithm must be 'concat' or 'product', got '{self.algorithm}'.")
        if not 0 <= self.alpha <= 1:
            raise ValueError(f"NAIS alpha must be in [0, 1], got {self.alpha}.")

        # Items of each user, as the rows of a CSR matrix
        matrix = self._interactions.sparse.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        self._indptr = torch.as_tensor(matrix.indptr, dtype=torch.long, device=self._device)
        self._indices = torch.as_tensor(matrix.indices, dtype=torch.long, device=self._device)

        # Embeddings of the history and target items, and biases
        self.Gi = nn.Embedding(self._num_items, self.factors)
        self.Gj = nn.Embedding(self._num_items, self.factors)
        self.Bu = nn.Embedding(self._num_users, 1)
        self.Bi = nn.Embedding(self._num_items, 1)

        # Attention network (a single hidden layer)
        attention_size = 2 * self.factors if self.algorithm == "concat" else self.factors
        self.attention = nn.Linear(attention_size, self.weight_size)
        self.attention_output = nn.Linear(self.weight_size, 1, bias=False)

        # Loss and optimizer
        self.loss = nn.BCEWithLogitsLoss()
        self.reg_loss = EmbLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        # Sampler configuration
        self.sampler_config = {
            "name": "PointWisePosNegRatioRatingsSampler",
            "neg_ratio": self.neg_samples,
            "implicit": True
        }

        # Init embedding weights
        self.bias = [self.Bu, self.Bi]
        self.apply(normal_init, mean=0.0, std=0.01)

        # Move to device
        self.to(self._device)

    def _history(self, user):
        """The items of the given users, concatenated without padding.

        Returns:
            The number of users, the owner (position in `user`) of every history entry, its item, its
            embedding and, with 'concat', the history part of the first attention layer.
        """
        lengths = self._indptr[user + 1] - self._indptr[user]
        owner = torch.repeat_interleave(torch.arange(len(user), device=self._device), lengths)
        offsets = torch.arange(len(owner), device=self._device) - (torch.cumsum(lengths, 0) - lengths)[owner]
        items = self._indices[self._indptr[user][owner] + offsets]
        source = self.Gi(items)
        source_attention = None
        if self.algorithm == "concat":
            # The first layer on [source; target] is W_s source + W_t target + b
            source_attention = source @ self.attention.weight[:, :self.factors].T
        return len(user), owner, items, source, source_attention

    def _similarity(self, history, items, shared):
        """Attention-weighted similarity of the target items with the history of each user.

        Args:
            history: The output of `_history` for `n` users.
            items: `(c,)` items scored for every user (`shared`), or `(n, c)` items per user.
            shared: Whether every user scores the same items.

        Returns:
            The `(n, c)` similarities, normalized by the number of history items.
        """
        n, owner, history_items, source, source_attention = history
        target = self.Gj(items)  # (c, f) or (n, c, f)
        target_attention = None
        if self.algorithm == "concat":
            target_attention = target @ self.attention.weight[:, self.factors:].T + self.attention.bias

        # Every history entry against the targets of its user: (P, c), the target excluded
        if shared:
            keep = history_items.unsqueeze(1) != items.unsqueeze(0)
            dot = source @ target.T
        else:
            keep = history_items.unsqueeze(1) != items[owner]
            target = target[owner]  # (P, c, f)
            dot = (source.unsqueeze(1) * target).sum(dim=-1)
            if target_attention is not None:
                target_attention = target_attention[owner]

        if self.algorithm == "concat":
            hidden = source_attention.unsqueeze(1) + target_attention
        else:
            hidden = self.attention(source.unsqueeze(1) * target)
        logits = self.attention_output(torch.relu(hidden)).squeeze(-1).masked_fill(~keep, -torch.inf)

        # Softmax per (user, target), its denominator smoothed by beta:
        # sum(e^l * dot) / sum(e^l)^beta = num / den * (e^m * den)^(1 - beta), with l - m <= 0
        c = logits.size(1)
        index = owner.unsqueeze(1).expand_as(logits)
        maximum = torch.full((n, c), -torch.inf, device=self._device)
        maximum = maximum.scatter_reduce(0, index, logits.detach(), "amax").nan_to_num(neginf=0.0)
        exp_logits = torch.exp(logits - maximum[owner])
        zeros = torch.zeros((n, c), device=self._device)
        den = zeros.index_add(0, owner, exp_logits).clamp(min=1e-12)
        num = zeros.index_add(0, owner, exp_logits * dot)
        similarity = num / den * torch.exp((1 - self.beta) * (maximum + den.log()))

        count = zeros.index_add(0, owner, keep.float())
        return similarity * count.clamp(min=1).pow(-self.alpha)

    def forward(self, user, item):
        history = self._history(user)
        similarity = self._similarity(history, item.unsqueeze(1), shared=False).squeeze(1)
        xui = similarity + self.Bu(user).squeeze(-1) + self.Bi(item).squeeze(-1)
        return xui, history[3]

    def train_step(self, batch, *args):
        user, item, label = [x.to(self._device) for x in batch]

        output, source = self.forward(user, item)

        # Embeddings first, so that the regularization is averaged over the batch
        reg = (
            self.l_w * self.reg_loss(self.Gj(item), source) +
            self.l_b * self.reg_loss(self.Bu(user), self.Bi(item))
        )
        loss = self.loss(output, label.float()) + reg

        return loss

    def predict(self, user_indices, item_indices=None, **kwargs):
        users = user_indices.to(self._device)
        history = self._history(users)

        # Score the items `batch_eval_items` at a time, all users together
        if item_indices is None:
            items = torch.arange(self._num_items, device=self._device)
            predictions = [
                self._similarity(history, items[s:s + self.batch_eval_items], shared=True)
                for s in range(0, self._num_items, self.batch_eval_items)
            ]
        else:
            items = item_indices.to(self._device).clamp(min=0)
            predictions = [
                self._similarity(history, items[:, s:s + self.batch_eval_items], shared=False)
                for s in range(0, items.size(1), self.batch_eval_items)
            ]
        items = items.unsqueeze(0) if item_indices is None else items
        return torch.cat(predictions, dim=1) + self.Bu(users) + self.Bi(items).squeeze(-1)
