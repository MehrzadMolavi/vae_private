"""Base classes for autoencoder architectures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


__all__ = [
    "EncoderOutput",
    "AutoencoderOutput",
    "BaseEncoder",
    "BaseDecoder",
    "BaseAutoencoder",
]


@dataclass
class EncoderOutput:
    """Latent-space output produced by an encoder.

    Parameters
    ----------
    batch_z : torch.Tensor
        Latent vector with shape ``(size_b, size_z)``.
    embedding : torch.Tensor | None, optional
        Stable vector used for downstream tasks such as Bayesian optimization, with shape
        ``(size_b, size_z)``. For a VAE this is usually ``mu``; for a deterministic
        autoencoder this can be the same tensor as ``batch_z``.
        Default: ``None``.
    aux : dict[str, torch.Tensor], optional
        Architecture-specific tensors, such as ``mu`` and ``log_var`` for a VAE.
    """

    batch_z: torch.Tensor
    embedding: torch.Tensor | None = None
    aux: dict[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self):
        # If the embedding is not provided, default to using batch_z as the embedding.
        """Use the sampled latent vector when no stable embedding was supplied.

        Returns
        -------
        None
            Sets embedding to batch_z when no explicit embedding was supplied.
        """
        if self.embedding is None:
            self.embedding = self.batch_z


@dataclass
class AutoencoderOutput:
    """Standard output returned by an autoencoder forward pass.

    Parameters
    ----------
    logits : torch.Tensor
        Raw decoder scores for each output token position, usually with shape ``(size_b,
        size_s, size_v)``.
    z : torch.Tensor
        Latent sample or deterministic latent vector used by the decoder, with shape
        ``(size_b, size_z)``.
    embedding : torch.Tensor
        Stable vector for downstream tasks such as Bayesian optimization, with shape
        ``(size_b, size_z)``. For a VAE this is usually ``mu``; for a deterministic
        autoencoder this can be the same tensor as ``z``.
    aux : dict[str, torch.Tensor], optional
        Architecture-specific tensors needed by losses or diagnostics, such as ``mu`` and
        ``log_var`` for a VAE.
    """

    logits: torch.Tensor
    z: torch.Tensor
    embedding: torch.Tensor
    aux: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def reconstruction_logits(self) -> torch.Tensor:
        """Return logits using an explicit reconstruction-oriented name.

        Returns
        -------
        torch.Tensor
            Decoder scores with shape (batch, sequence, vocabulary).
        """
        return self.logits

    @property
    def representation(self) -> torch.Tensor:
        """Return the stable downstream embedding.

        Returns
        -------
        torch.Tensor
            Stable downstream representation, usually the posterior mean.
        """
        return self.embedding


class BaseEncoder(nn.Module, ABC):
    """Base class for encoders that produce latent embeddings.

    Notes
    -----
    Subclass implementations provide the concrete tensor transformations. See the
    method docstrings for input/output contracts.
    """

    encoder_name = "base_encoder"

    @abstractmethod
    def forward(self, batch_x: torch.Tensor) -> EncoderOutput:
        """Encode an input batch into latent-space tensors.

        Parameters
        ----------
        batch_x : torch.Tensor
            Batch of input features in the format expected by the concrete encoder. For the
            current MLP encoder this is flattened to shape ``(size_b, size_x)``.

        Returns
        -------
        EncoderOutput
            Latent sample, embedding, and optional architecture-specific tensors.
        """
        # TODO: discuss the shape of batch_x

    def get_embedding(self, batch_x: torch.Tensor) -> torch.Tensor:
        """Return the stable latent embedding for downstream models.

        Parameters
        ----------
        batch_x : torch.Tensor
            Batch of input features in the format expected by the concrete encoder.

        Returns
        -------
        torch.Tensor
            Stable latent embedding with shape ``(size_b, size_z)``.
        """
        return self.forward(batch_x).embedding


class BaseDecoder(nn.Module, ABC):
    """Base class for decoders that reconstruct token logits from latents.

    Notes
    -----
    Subclass implementations provide the concrete tensor transformations. See the
    method docstrings for input/output contracts.
    """

    decoder_name = "base_decoder"

    def __init__(self, size_s: int | None = None):
        """Initialize BaseDecoder.

        Parameters
        ----------
        size_s : int | None, optional
            Number of sequence positions decoded per sample.
            Default: ``None``.
        """
        super().__init__()
        self.size_s = size_s

    def resolve_max_seq_len(
        self,
        target_tokens: torch.Tensor | None = None,
    ) -> int:
        """Return the configured sequence length or infer it from targets.

        Parameters
        ----------
        target_tokens : torch.Tensor | None, optional
            Optional token indices with shape ``(size_b, size_s)``.
            Default: ``None``.

        Returns
        -------
        int
            The sequence length ``size_s`` used by the decoder.

        Raises
        ------
        ValueError
            If no default sequence length is configured and ``target_tokens`` is not provided.
        """
        if target_tokens is not None:
            return target_tokens.size(1)
        if self.size_s is None:
            raise ValueError(
                "size_s must be provided when constructing the decoder, "
                "or target_tokens must be passed to forward."
            )
        return self.size_s

    @abstractmethod
    def forward(
        self,
        batch_z: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode latent vectors into per-token logits.

        Parameters
        ----------
        batch_z : torch.Tensor
            Batch of latent vectors with shape ``(size_b, size_z)``.
        target_tokens : torch.Tensor | None, optional
            Optional token indices with shape ``(size_b, size_s)``. Decoders can use this to
            infer output sequence length or for teacher forcing.
            Default: ``None``.

        Returns
        -------
        torch.Tensor
            Raw reconstruction logits with shape ``(size_b, size_s, size_v)``.
        """
        # TODO: Check the shape of returned output


class BaseAutoencoder(nn.Module, ABC):
    """Base class for autoencoders.

    Subclasses define how inputs are encoded and how latent vectors are
    decoded. The default ``forward`` method wires those two steps together and
    returns an ``AutoencoderOutput`` with a stable downstream embedding.

    Notes
    -----
    Subclass implementations provide the concrete tensor transformations. See the
    method docstrings for input/output contracts.
    """

    architecture_name = "base_autoencoder"

    def optimizer_parameter_groups(
        self,
        *,
        lr_enc: float,
        lr_dec: float,
    ) -> list[dict[str, Any]]:
        """Return optimizer parameter groups for training.

        Parameters
        ----------
        lr_enc : float
            Learning rate intended for encoder-like parameters.
        lr_dec : float
            Learning rate intended for decoder-like parameters.

        Returns
        -------
        list[dict[str, Any]]
            Parameter groups accepted by PyTorch optimizers. The default trains all model
            parameters with ``lr_enc``.
        """
        return [{"params": self.parameters(), "lr": lr_enc}]

    @abstractmethod
    def encode(self, x: torch.Tensor) -> EncoderOutput:
        """Encode an input batch into latent-space tensors.

        Parameters
        ----------
        x : torch.Tensor
            Input batch in the format expected by the concrete autoencoder.

        Returns
        -------
        EncoderOutput
            Latent sample, stable downstream embedding, and optional architecture-specific
            tensors.
        """

    @abstractmethod
    def decode(
        self,
        z: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode latent vectors into per-token logits.

        Parameters
        ----------
        z : torch.Tensor
            Batch of latent vectors with shape ``(size_b, size_z)``.
        target_tokens : torch.Tensor | None, optional
            Optional token indices with shape ``(size_b, size_s)``. Used by decoders that infer
            output length or apply teacher forcing.
            Default: ``None``.

        Returns
        -------
        torch.Tensor
            Raw reconstruction logits with shape ``(size_b, size_s, size_v)``.
        """

    @abstractmethod
    def checkpoint_config(self) -> dict[str, Any]:
        """Return architecture metadata saved alongside trained parameters.

        Returns
        -------
        dict[str, Any]
            A serializable dictionary with the constructor arguments or architecture metadata
            needed to rebuild the concrete autoencoder. Learned parameters are saved separately
            through ``state_dict()``.
        """

    def forward(
        self,
        x: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> AutoencoderOutput:
        """Encode and decode a batch using the standard architecture contract.

        Parameters
        ----------
        x : torch.Tensor
            Input batch in the format expected by the concrete autoencoder.
        target_tokens : torch.Tensor | None, optional
            Optional token indices with shape ``(size_b, size_s)``.
            Default: ``None``.

        Returns
        -------
        AutoencoderOutput
            Reconstruction logits, latent sample, stable embedding, and optional architecture-
            specific tensors.
        """
        # TODO: Discuss whether target_tokens should be kept.
        encoded = self.encode(x)
        logits = self.decode(
            encoded.batch_z,
            target_tokens=target_tokens,
        )
        return AutoencoderOutput(
            logits=logits,
            z=encoded.batch_z,
            embedding=encoded.embedding,
            aux=encoded.aux,
        )

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return the stable latent embedding used by downstream models.

        Parameters
        ----------
        x : torch.Tensor
            Input batch in the format expected by the concrete autoencoder.

        Returns
        -------
        torch.Tensor
            Stable latent embedding with shape ``(size_b, size_z)``.
        """
        return self.encode(x).embedding
