"""Composed autoencoder models.

This module contains full autoencoder architectures built from reusable encoders and decoders.
"""

from __future__ import annotations

from typing import Any

import torch

from autoencoder.base import BaseAutoencoder, BaseDecoder, BaseEncoder, EncoderOutput
from autoencoder.decoders import GRUDecoder
from autoencoder.encoders import GaussianMLPEncoder


__all__ = [
    "MLPEncoderGRUDecoderVAE",
    "AUTOENCODER_MODEL_REGISTRY",
    "build_autoencoder_model",
    "available_autoencoder_models",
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
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.size_s = size_s
        self.bias = bias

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

    def checkpoint_config(self) -> dict[str, Any]:
        """Return constructor metadata needed to rebuild this architecture.

        Learned model parameters are saved separately through ``state_dict()``.
        """
        return {
            "size_x": self.size_x,
            "layers": list(self.layers),
            "size_z": self.size_z,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "size_output": self.size_output,
            "size_s": self.decoder.size_s,
            "activation": self.activation,
            "bias": self.bias,
        }

    def optimizer_parameter_groups(
        self,
        *,
        lr_enc: float,
        lr_dec: float,
    ) -> list[dict[str, Any]]:
        """Return separate optimizer groups for encoder and decoder modules."""
        return [
            {"params": self.encoder.parameters(), "lr": lr_enc},
            {"params": self.decoder.parameters(), "lr": lr_dec},
        ]


AUTOENCODER_MODEL_REGISTRY: dict[str, type[BaseAutoencoder]] = {
    MLPEncoderGRUDecoderVAE.architecture_name: MLPEncoderGRUDecoderVAE,
}


def available_autoencoder_models() -> tuple[str, ...]:
    """Return the available autoencoder architecture names."""
    return tuple(sorted(AUTOENCODER_MODEL_REGISTRY))


def build_autoencoder_model(model_name: str, **kwargs) -> BaseAutoencoder:
    """Instantiate a registered autoencoder model.

    Args:
        model_name: Registered architecture name from a YAML config file.
        **kwargs: Keyword arguments passed to the selected model class.

    Returns:
        Instantiated autoencoder model.
    """
    # get the model class from the registry
    try:
        model_class = AUTOENCODER_MODEL_REGISTRY[model_name]
    except KeyError as exc:
        supported = ", ".join(available_autoencoder_models())
        raise ValueError(
            f"Unknown autoencoder model {model_name!r}. "
            f"Supported models: {supported}"
        ) from exc
    # initialize the model class with the provided keyword arguments
    return model_class(**kwargs)
