"""
Module description:

"""


import itertools
from typing import Optional, Tuple
import torch
from torch import nn, Tensor

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import GANMixin, TorchRecommender
from elliot.recommender.init import xavier_uniform_init
from elliot.recommender.losses import BPRLoss, EmbLoss
from elliot.utils.registry import model_registry


@model_registry.register()
class IRGAN(GANMixin, TorchRecommender):
    """
    IRGAN: A Minimax Game for Unifying Generative and Discriminative Information Retrieval Models

    For further details, please refer to the `paper <https://dl.acm.org/doi/10.1145/3077136.3080786>`_

    A generator and a discriminator, both matrix factorizations with item biases
    (pointwise IRGAN, Sec. 3.2), both optimized by SGD, as in the authors' code. Every
    batch holds, for each of its (user, item) training pairs, `dns_k` unrated items
    drawn at random.

    The generator is pretrained as in the authors' code (`cf_dns.py`), by BPR with
    dynamic negative sampling: each pair against the highest-scored of its `dns_k`
    unrated items, at learning rate `pretrain_lr`. The discriminator, if pretrained,
    as a pointwise model, each pair against its first unrated item. Then, in every
    epoch, as in Algorithm 1 and the authors' code:

    - at its start, the generator samples the discriminator's negatives, as many per
      user as the user's items, from its distribution at temperature `temperature`
      (Eq. 10);
    - at every batch, the discriminator is trained `d_steps` times, pointwise, on the
      batch's pairs, each against one of the user's generated negatives;
    - the generator updates every user `g_steps` times, by policy gradient (Eq. 5),
      without regularization, the updates spread over the epoch's batches (a few
      users at a time, none in some steps if there are more steps than updates):
      each user samples twice as many items as its own, by importance sampling
      towards them (weight `sample_lambda`), rewarded by the discriminator (`2 *
      (sigmoid(f) - 0.5)`). Its loss is the mean over its samples, and the users'
      losses are summed, so that `g_lr` is the learning rate of every user's update,
      whatever the users of a step.

    Args:
        factors: Number of latent factor
        d_lr: Learning rate of the discriminator
        g_lr: Learning rate of the generator in the adversarial training
        pretrain_lr: Learning rate of the generator in its pretraining
        l_w: Regularization coefficient
        l_b: Regularization coefficient of bias
        predict_model: Specification of the model to generate the recommendation (generator/discriminator)
        g_steps: Number of updates of every user by the generator in every epoch
        d_steps: Number of discriminator steps at every batch
        g_pretrain_epochs: Number of epochs to pre-train the generator
        d_pretrain_epochs: Number of epochs to pre-train the discriminator
        sample_lambda: Weight of the user's items in the generator's sampling distribution
        temperature: Temperature of the generator's distribution when it samples the
            discriminator's negatives
        dns_k: Unrated items drawn for each training pair, among which the generator's
            pretraining picks its negative

    The learning rates of the discriminator and of the pretraining apply to losses
    averaged over the batch, so they depend on `batch_size`: the defaults suit 64.

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        IRGAN:
          meta:
            save_recs: True
          epochs: 60
          batch_size: 64
          factors: 10
          d_lr: 0.004
          g_lr: 0.01
          pretrain_lr: 2.0
          l_w: 0.1
          l_b: 0.1
          predict_model: generator
          g_steps: 1
          d_steps: 2
          g_pretrain_epochs: 80
          d_pretrain_epochs: 0
          sample_lambda: 0.2
          temperature: 0.2
          dns_k: 5
    """

    # Model hyperparameters
    factors: int = 10
    d_lr: float = 0.004
    g_lr: float = 0.01
    pretrain_lr: float = 2.0
    l_w: float = 0.1
    l_b: float = 0.1
    predict_model: str = "generator"
    g_steps: int = 1
    d_steps: int = 2
    g_pretrain_epochs: int = 80
    d_pretrain_epochs: int = 0
    sample_lambda: float = 0.2
    temperature: float = 0.2
    dns_k: int = 5

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        if self.predict_model not in ("generator", "discriminator"):
            raise ValueError(
                f"IRGAN predict_model must be 'generator' or 'discriminator', got '{self.predict_model}'."
            )

        # Generator and discriminator: embeddings and item biases
        self.generator = nn.ModuleDict({
            "Gu": nn.Embedding(self._num_users, self.factors),
            "Gi": nn.Embedding(self._num_items, self.factors),
            "Bi": nn.Embedding(self._num_items, 1)
        })
        self.discriminator = nn.ModuleDict({
            "Gu": nn.Embedding(self._num_users, self.factors),
            "Gi": nn.Embedding(self._num_items, self.factors),
            "Bi": nn.Embedding(self._num_items, 1)
        })

        # Loss and optimizers: plain SGD, as the authors' code (the generator's
        # learning rate is set by each of its steps, pretraining or adversarial)
        self.loss = nn.BCEWithLogitsLoss()
        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()
        self.optimizer = {
            "generator": torch.optim.SGD(self.generator.parameters(), lr=self.g_lr),
            "discriminator": torch.optim.SGD(self.discriminator.parameters(), lr=self.d_lr)
        }

        # Sampler configuration: every training pair, followed by `dns_k` unrated items
        self.sampler_config = {
            "name": "MFPointWisePosNegSampler",
            "m": self.dns_k
        }

        # The users' items, as a CSR on the device, and the users having any
        positives = self._interactions.sparse
        self._pos_indptr = torch.as_tensor(positives.indptr, dtype=torch.int64, device=self._device)
        self._pos_indices = torch.as_tensor(positives.indices, dtype=torch.int64, device=self._device)
        self._active_users = torch.nonzero(self._pos_indptr.diff() > 0).squeeze(1)
        self._batches_per_epoch = 1

        # Init embedding weights
        self.bias = [self.generator["Bi"], self.discriminator["Bi"]]
        self.apply(xavier_uniform_init)

        # Move to device
        self.to(self._device)

    def forward(self, component: nn.ModuleDict, user: Tensor, item: Optional[Tensor] = None) -> Tensor:
        """Score each user against its items, or against every item.

        Args:
            component (nn.ModuleDict): The generator or the discriminator.
            user (Tensor): User indices, shape `(batch,)`.
            item (Optional[Tensor]): Item indices, shape `(batch,)` or `(batch, n_items)`.
                Defaults to None, every item.

        Returns:
            Tensor: The scores, with the shape of `item`, or `(batch, num_items)`.
        """
        gamma_u = component["Gu"](user)
        if item is None:
            return gamma_u @ component["Gi"].weight.T + component["Bi"].weight.T

        if item.dim() > user.dim():
            gamma_u = gamma_u.unsqueeze(1)
        return (gamma_u * component["Gi"](item)).sum(dim=-1) + component["Bi"](item).squeeze(-1)

    def discriminator_pretrain_step(self, batch, *args) -> Tensor:
        """The pointwise loss of the discriminator on the batch's pairs, each against
        its first unrated item."""
        user, item, unrated = self._pairs(batch)
        return self._pointwise_loss(self.discriminator, user, item, unrated[:, 0])

    def generator_pretrain_step(self, batch, *args) -> Tensor:
        """The BPR loss of the generator on the batch's pairs, each against the
        highest-scored of its unrated items (dynamic negative sampling, as the
        authors' `cf_dns.py`), at learning rate `pretrain_lr`."""
        self._set_lr(self.optimizer["generator"], self.pretrain_lr)
        user, item, unrated = self._pairs(batch)

        with torch.no_grad():
            scores = self.forward(self.generator, user, unrated)
            negative = unrated.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)

        pos_score = self.forward(self.generator, user, item)
        neg_score = self.forward(self.generator, user, negative)
        reg = (
            self.l_w * self.reg_loss(self.generator["Gu"](user), self.generator["Gi"](item),
                                     self.generator["Gi"](negative)) +
            self.l_b * self.reg_loss(self.generator["Bi"](item), self.generator["Bi"](negative))
        )
        return self.bpr_loss(pos_score, neg_score) + reg

    def discriminator_step(self, batch, *args) -> Tensor:
        """The pointwise loss of the discriminator on the batch's pairs, each against
        one of the negatives the generator sampled for its user at the start of the
        epoch."""
        user, item, _ = self._pairs(batch)

        # One of the user's generated negatives, at random (every user of a pair has
        # some, as many as its items)
        negatives = self._per_epoch("negatives", self._generate_negatives)
        start = self._pos_indptr[user]
        n_negatives = self._pos_indptr[user + 1] - start
        pick = start + (torch.rand(len(user), device=self._device) * n_negatives).long()

        return self._pointwise_loss(self.discriminator, user, item, negatives[pick])

    def generator_step(self, batch, *args) -> Tensor:
        """The policy gradient loss of the generator, summed over its next users
        (`_generator_users`; the batch is not used), at learning rate `g_lr`: each
        samples twice as many items as its own, with importance sampling towards
        them, rewarded by the discriminator; its loss is the mean over its samples.
        No regularization, as in the authors' code."""
        self._set_lr(self.optimizer["generator"], self.g_lr)
        users = self._generator_users()
        logits = self.forward(self.generator, users)
        if not len(users):
            # A step without updates: a zero loss, zero gradients
            return logits.sum()

        with torch.no_grad():
            rows, positives, n_positives = self._positives(users)

            # Generator distribution, mixed with the users' items (importance sampling)
            prob = torch.softmax(logits, dim=1)
            sampling = (1 - self.sample_lambda) * prob
            sampling.index_put_(
                (rows, positives), self.sample_lambda / n_positives[rows].to(prob.dtype), accumulate=True
            )

            # Twice as many items as each user's
            n_samples = 2 * n_positives
            rows, items = self._sample_rows(sampling, n_samples)

            # Discriminator reward, corrected by importance sampling, averaged per user
            reward = 2 * (torch.sigmoid(self.forward(self.discriminator, users[rows], items)) - 0.5)
            reward = reward * prob[rows, items] / sampling[rows, items] / n_samples[rows]

        log_prob = torch.log_softmax(logits, dim=1)[rows, items]
        return -(log_prob * reward).sum()

    def get_training_dataloader(self, batch_size):
        dataloader = super().get_training_dataloader(batch_size)
        self._batches_per_epoch = len(dataloader)
        return dataloader

    def _generator_users(self) -> Tensor:
        """The users of the next generator step: in every epoch, `g_steps` random
        permutations of the users having items, split evenly among the epoch's steps
        (`g_steps` per batch), so that every user is updated `g_steps` times (with
        fewer updates than steps, some steps get no user).

        Returns:
            Tensor: User indices, possibly none.
        """
        order = self._per_epoch("generator_users", lambda: torch.cat([
            self._active_users[torch.randperm(len(self._active_users), device=self._device)]
            for _ in range(self.g_steps)
        ]))
        n_steps = self._batches_per_epoch * self.g_steps
        step = next(self._per_epoch("generator_steps", itertools.count)) % n_steps
        return order[step * len(order) // n_steps:(step + 1) * len(order) // n_steps]

    @torch.no_grad()
    def _generate_negatives(self) -> Tensor:
        """The discriminator's negatives: for every user, as many items as its own,
        sampled from the generator at temperature `temperature`.

        Returns:
            Tensor: The negatives, laid out as the users' items (`_pos_indptr`).
        """
        negatives = torch.empty_like(self._pos_indices)
        chunk = max(1, 2 ** 24 // self._num_items)
        for begin in range(0, self._num_users, chunk):
            users = torch.arange(begin, min(begin + chunk, self._num_users), device=self._device)
            prob = torch.softmax(self.forward(self.generator, users) / self.temperature, dim=1)
            n_negatives = self._pos_indptr[users + 1] - self._pos_indptr[users]
            # Draws come grouped by user, in the users' order, as the CSR
            _, items = self._sample_rows(prob, n_negatives)
            negatives[self._pos_indptr[begin]:self._pos_indptr[users[-1] + 1]] = items
        return negatives

    def _positives(self, users: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """The items of some users.

        Args:
            users (Tensor): User indices, shape `(batch,)`.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: For every item of every user, the user's
                position in `users` and the item; and each user's number of items,
                shape `(batch,)`.
        """
        start = self._pos_indptr[users]
        n_positives = self._pos_indptr[users + 1] - start
        rows = torch.repeat_interleave(torch.arange(len(users), device=self._device), n_positives)
        offset = torch.arange(len(rows), device=self._device) - (torch.cumsum(n_positives, 0) - n_positives)[rows]
        return rows, self._pos_indices[start[rows] + offset], n_positives

    @staticmethod
    def _sample_rows(prob: Tensor, n_samples: Tensor) -> Tuple[Tensor, Tensor]:
        """Draw, with replacement, `n_samples[r]` columns from each row `r` of `prob`,
        all at once: each row's cumulative distribution is shifted by its index, so
        that a single search over them all finds every draw.

        Args:
            prob (Tensor): Unnormalized probabilities, shape `(rows, cols)`.
            n_samples (Tensor): Draws per row, int64, shape `(rows,)`.

        Returns:
            Tuple[Tensor, Tensor]: The row and the column of every draw, int64.
        """
        n_rows, n_cols = prob.shape
        cdf = prob.double().cumsum(dim=1)
        cdf = cdf / cdf[:, -1:] + torch.arange(n_rows, device=prob.device, dtype=torch.float64)[:, None]

        rows = torch.repeat_interleave(torch.arange(n_rows, device=prob.device), n_samples)
        draws = rows + torch.rand(len(rows), device=prob.device, dtype=torch.float64)
        flat = torch.searchsorted(cdf.flatten(), draws, right=True)
        return rows, (flat - rows * n_cols).clamp_(0, n_cols - 1)

    def _pairs(self, batch) -> Tuple[Tensor, Tensor, Tensor]:
        """The training pairs of a batch and their unrated items.

        Args:
            batch: Users, items and labels, each pair (label 1) followed by its
                `dns_k` unrated items (label 0).

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Users and items, shape `(pairs,)`, and the
                unrated items, shape `(pairs, dns_k)`.
        """
        user, item, _ = [x.to(self._device) for x in batch]
        user, item = user.view(-1, self.dns_k + 1), item.view(-1, self.dns_k + 1)
        return user[:, 0], item[:, 0], item[:, 1:]

    def _pointwise_loss(self, component: nn.ModuleDict, user: Tensor, item: Tensor, negative: Tensor) -> Tensor:
        """The regularized pointwise loss of the generator or the discriminator on
        (user, item) pairs, labeled 1, and (user, negative) pairs, labeled 0."""
        user = torch.cat((user, user))
        item = torch.cat((item, negative))
        label = torch.cat((torch.ones_like(negative), torch.zeros_like(negative))).float()
        reg = (
            self.l_w * self.reg_loss(component["Gu"](user), component["Gi"](item)) +
            self.l_b * self.reg_loss(component["Bi"](item))
        )
        return self.loss(self.forward(component, user, item), label) + reg

    @staticmethod
    def _set_lr(optimizer: torch.optim.Optimizer, lr: float):
        """Set the learning rate of every parameter group of an optimizer."""
        for group in optimizer.param_groups:
            group["lr"] = lr

    def predict(self, user_indices, item_indices=None, **kwargs):
        user_indices = user_indices.to(self._device)

        if item_indices is not None:
            item_indices = item_indices.to(self._device).clamp(min=0)

        predictions = self.forward(
            getattr(self, self.predict_model), user_indices, item_indices
        )
        return predictions
