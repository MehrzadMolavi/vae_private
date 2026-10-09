"""Composed autoencoder models.

This module contains full autoencoder architectures built from reusable encoders and decoders.
"""

from __future__ import annotations

import torch

from autoencoder.base import BaseAutoencoder, BaseDecoder, BaseEncoder, EncoderOutput
from autoencoder.decoders import GRUDecoder
from autoencoder.encoders import GaussianMLPEncoder


__all__ = [
    "MLPEncoderGRUDecoderVAE",
]


class MLPEncoderGRUDecoderVAE(BaseAutoencoder):
    """MLP encoder + GRU decoder variational autoencoder."""

    architecture_name = "mlp_encoder_gru_decoder_vae"

    def __init__(
        self,
        size_x: int,
        layers: list[int],
        size_z: int,
        num_layers: int,
        hidden_size: int,
        size_output: int,
        size_s: int | None = None,
        activation: str = "relu",
        bias: bool = True,
    ) -> None:
        """Build a VAE from a Gaussian MLP encoder and latent GRU decoder.

        Args:
            size_x: Size of the input features.
            layers: Number of neurons in each hidden layer, in order.
            size_z: Size of the latent vector.
            num_layers: Number of stacked GRU decoder layers.
            hidden_size: Hidden size of each decoder GRU layer.
            size_output: Size of the GRU output logits, usually the vocabulary size ``size_v``.
            size_s: Maximum sequence length for decoding by GRU.
            activation: Encoder activation name.
            bias: Whether the encoder hidden Linear layers use bias terms.
        """
        super().__init__()
        self.size_x = size_x
        self.layers = list(layers)
        self.size_z = size_z
        self.size_output = size_output
        self.activation = activation

        self.encoder: BaseEncoder = GaussianMLPEncoder(
            size_x=size_x,
            layers=layers,
            size_z=size_z,
            activation=activation,
            bias=bias,
        )
        self.decoder: BaseDecoder = GRUDecoder(
            size_z=size_z,
            hidden_size=hidden_size,
            num_layers=num_layers,
            size_output=size_output,
            size_s=size_s,
        )

    def encode(self, batch_x: torch.Tensor) -> EncoderOutput:
        """Encode a batch and expose ``mu`` as the stable embedding.

        Args:
            batch_x: Batch of input features with shape ``(size_b, size_x)``.

        Returns:
            Encoder output with a sampled latent vector and ``mu`` as ``embedding``.
        """
        return self.encoder(batch_x)

    def decode(
        self,
        batch_z: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode latent vectors into token logits.

        Args:
            batch_z: Batch of latent vectors with shape ``(size_b, size_z)``.
            target_tokens: Optional token indices with shape ``(size_b, size_s)``
            used to infer the output length.

        Returns:
            Token logits with shape ``(size_b, size_s, size_v)``.
        """
        return self.decoder(batch_z, target_tokens=target_tokens)
