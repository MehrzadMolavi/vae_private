"""Encoder modules for molecular autoencoders."""

from __future__ import annotations

import torch
from torch import nn

from autoencoder.base import BaseEncoder, EncoderOutput


__all__ = [
    "ACTIVATIONS",
    "GaussianMLPEncoder",
]


# Activation functions the encoder can use, by the name given in YAML configs.
ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class GaussianMLPEncoder(BaseEncoder):
    """Feed-forward encoder that predicts a Gaussian latent distribution.

    The output ``batch_z`` is a reparameterized sample, while ``embedding`` is
    the Gaussian mean ``mu`` used as the stable downstream embedding.

    Notes
    -----
    See the constructor and methods for initialization and operation contracts.
    """

    encoder_name = "gaussian_mlp_encoder"

    def __init__(
        self,
        size_x: int,
        layers: list[int],
        size_z: int,
        activation: str = "relu",
        bias: bool = True,
    ) -> None:
        """Build a feed-forward Gaussian encoder.

        Parameters
        ----------
        size_x : int
            Size of the input features.
        layers : list[int]
            Number of neurons in each hidden layer, in order.
        size_z : int
            Size of the latent space.
        activation : str, optional
            Activation function name. Must be a key of ``ACTIVATIONS``.
            Default: ``'relu'``.
        bias : bool, optional
            Whether hidden Linear layers use bias terms.
            Default: ``True``.

        Raises
        ------
        ValueError
            If ``activation`` is not a supported activation name.
        """
        super().__init__()
        # check activation is valid
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}. Choose one of: {', '.join(ACTIVATIONS)}."
            )

        # store parameters as attributes
        # TODO: check documentation for size_x
        self.size_x = size_x
        self.layers = list(layers)
        self.size_z = size_z
        self.activation = activation

        # build the multi-layer perceptron for encoding
        modules = []
        prev = size_x
        for width in layers:
            modules.append(nn.Linear(prev, width, bias=bias))
            modules.append(ACTIVATIONS[activation]())
            prev = width
        self.encode_nn = nn.Sequential(*modules)

        # build the final layers that predict the Gaussian mean and log-variance
        self.encode_mu = nn.Linear(prev, size_z)
        self.encode_log_var = nn.Linear(prev, size_z)

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Draw a latent sample with the reparameterization trick.

        Parameters
        ----------
        mu : torch.Tensor
            Mean of the approximate posterior with shape ``(size_b, size_z)``.
        log_var : torch.Tensor
            Log variance of the approximate posterior with shape ``(size_b, size_z)``.

        Returns
        -------
        torch.Tensor
            Reparameterized latent sample with shape ``(size_b, size_z)``.
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

    def forward(self, batch_x: torch.Tensor) -> EncoderOutput:
        """Encode a batch of inputs into a Gaussian latent distribution.

        Parameters
        ----------
        batch_x : torch.Tensor
            Batch of input features with shape ``(size_b, size_x)``.

        Returns
        -------
        EncoderOutput
            Encoder output containing the reparameterized sample in ``batch_z``, the Gaussian
            mean in ``embedding``, and ``mu`` and ``log_var`` in ``aux``.
        """
        # compute hidden vector by passing input trough the MLP
        h = self.encode_nn(batch_x)
        # compute the Gaussian parameters and reparameterize to get a latent sample.
        mu, log_var = self.encode_mu(h), self.encode_log_var(h)
        # TODO: consider optionally returning deterministic mu instead of sampled z.
        z = self.reparameterize(mu, log_var)
        return EncoderOutput(
            batch_z=z,
            embedding=mu,
            aux={"mu": mu, "log_var": log_var},
        )
