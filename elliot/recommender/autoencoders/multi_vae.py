"""
Variational AutoEncoder for Collaborative Filtering (PyTorch, TorchRecommender).

"""


import torch
from torch import nn
import torch.nn.functional as F

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TorchRecommender
from elliot.recommender.init import xavier_normal_init
from elliot.utils.registry import model_registry


class VAEEncoder(nn.Module):
    def __init__(self, input_dim, intermediate_dim=600, latent_dim=200, dropout_rate=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.dense_proj = nn.Linear(input_dim, intermediate_dim)
        self.dense_mean = nn.Linear(intermediate_dim, latent_dim)
        self.dense_log_var = nn.Linear(intermediate_dim, latent_dim)

    def forward(self, inputs):
        x = F.normalize(inputs, p=2, dim=1)
        x = self.dropout(x)
        x = torch.tanh(self.dense_proj(x))
        z_mean = self.dense_mean(x)
        z_log_var = self.dense_log_var(x)
        return z_mean, z_log_var


class VAEDecoder(nn.Module):
    def __init__(self, output_dim, intermediate_dim=600, latent_dim=200):
        super().__init__()
        self.dense_proj = nn.Linear(latent_dim, intermediate_dim)
        self.dense_output = nn.Linear(intermediate_dim, output_dim)

    def forward(self, inputs):
        x = torch.tanh(self.dense_proj(inputs))
        return self.dense_output(x)


class VariationalAutoEncoder(nn.Module):
    def __init__(self, original_dim, intermediate_dim=600, latent_dim=200, dropout_rate=0.0):
        super().__init__()
        self.encoder = VAEEncoder(
            input_dim=original_dim,
            intermediate_dim=intermediate_dim,
            latent_dim=latent_dim,
            dropout_rate=dropout_rate,
        )
        self.decoder = VAEDecoder(
            output_dim=original_dim,
            intermediate_dim=intermediate_dim,
            latent_dim=latent_dim,
        )

    @staticmethod
    def reparameterize(mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, inputs):
        mu, log_var = self.encoder(inputs)
        z = self.reparameterize(mu, log_var)
        logits = self.decoder(z)
        return logits, mu, log_var


@model_registry.register()
class MultiVAE(TorchRecommender):
    r"""
    Variational Autoencoders for Collaborative Filtering

    For further details, please refer to the `paper <https://dl.acm.org/doi/10.1145/3178876.3186150>`_

    Args:
        intermediate_dim: Number of intermediate dimension
        latent_dim: Number of latent factors
        reg_lambda: Regularization coefficient
        lr: Learning rate
        dropout_pkeep: Dropout probability to keep (1 means no dropout)

    To include the recommendation model, add it to the config file adopting the following pattern:

    .. code:: yaml

      models:
        MultiVAE:
          meta:
            save_recs: True
          epochs: 10
          batch_size: 512
          intermediate_dim: 600
          latent_dim: 200
          reg_lambda: 0.01
          lr: 0.001
          dropout_pkeep: 1
    """

    # Model hyperparameters
    intermediate_dim: int = 600
    latent_dim: int = 200
    reg_lambda: float = 0.01
    lr: float = 0.001
    dropout_pkeep: float = 1.0

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(params, seed, interactions, *args, **kwargs)

        dropout_rate = max(0.0, 1.0 - self.dropout_pkeep)

        self._train_matrix = self._interactions.sparse
        self._autoencoder = VariationalAutoEncoder(
            original_dim=self._num_items,
            intermediate_dim=self.intermediate_dim,
            latent_dim=self.latent_dim,
            dropout_rate=dropout_rate,
        )

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        self._update_count = 0
        self._total_anneal_steps = 200000
        self._anneal_cap = 0.2

        self.sampler_config = {
            "name": "SparseSampler",
            "sparse": self._train_matrix
        }

        self.apply(xavier_normal_init)
        self.to(self._device)

    def train_step(self, batch, *args):
        batch = batch.to(self._device)
        logits, mu, log_var = self._autoencoder(batch)
        log_softmax_var = F.log_softmax(logits, dim=1)

        neg_ll = -torch.mean(torch.sum(log_softmax_var * batch, dim=1))
        kl = -0.5 * torch.mean(torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1))

        if self._total_anneal_steps > 0:
            anneal = min(self._anneal_cap, 1.0 * self._update_count / self._total_anneal_steps)
        else:
            anneal = self._anneal_cap

        self._update_count += 1

        loss = neg_ll + anneal * kl + self.reg_lambda * self._l2_penalty()
        return loss

    def predict(self, user_indices, item_indices=None, **kwargs):
        inputs = self._dense_rows(self._train_matrix, user_indices)
        mu, _ = self._autoencoder.encoder(inputs)
        logits = self._autoencoder.decoder(mu)
        predictions = F.log_softmax(logits, dim=1)

        if item_indices is None:
            return predictions

        predictions =  predictions.gather(1, item_indices.clamp(min=0))
        return predictions

    def _l2_penalty(self):
        reg = torch.tensor(0.0, device=self._device)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                reg = reg + module.weight.pow(2).sum()
        return reg
