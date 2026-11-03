"""Decoder modules for molecular autoencoders."""

from __future__ import annotations

import torch
from torch import nn

from autoencoder.base import BaseDecoder


__all__ = [
    "GRUDecoder",
]


class GRUDecoder(BaseDecoder):
    """GRU decoder that maps latent points to per-token logits.

    Notes
    -----
    See the constructor and methods for initialization and operation contracts.
    """

    decoder_name = "latent_gru_decoder"

    def __init__(
        self,
        size_z: int,
        hidden_size: int,
        num_layers: int,
        size_output: int,
        size_s: int | None = None,
    ):
        """Build a GRU latent decoder.

        The internal GRU uses ``batch_first=False``, so the GRU input shape is
        ``(size_s, size_b, size_z)`` and the GRU output shape is
        ``(size_s, size_b, hidden_size)``.

        Parameters
        ----------
        size_z : int
            Size of the latent space, used as the GRU ``input_size``.
        hidden_size : int
            Hidden size of each GRU layer.
        num_layers : int
            Number of GRU recurrent layers.
        size_output : int
            Number of logits per time step, usually the vocabulary size ``size_v``.
        size_s : int | None, optional
            Optional default number of sequence positions to decode.
            Default: ``None``.
        """
        super().__init__(size_s=size_s)
        self.latent_dimension = size_z
        self.num_layers = num_layers
        self.hidden_size = hidden_size

        # build the GRU stack and a linear layer to project to output logits
        # TODO: Is it common to have a linear layer after the GRU?
        # TODO: Can this be written as a Sequential model instead of two separate modules?
        self.decode = nn.GRU(
            input_size=size_z,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )
        self.decode_FC = nn.Linear(hidden_size, size_output)

    def init_hidden(self, batch_size: int = 1) -> torch.Tensor:
        """Create an all-zero starting hidden state for the GRU.

        Parameters
        ----------
        batch_size : int, optional
            Number of samples in the batch.
            Default: ``1``.

        Returns
        -------
        torch.Tensor
            Initial hidden state with shape ``(num_layers, batch_size, hidden_size)``.
        """
        w = next(self.parameters())
        return w.new_zeros(self.num_layers, batch_size, self.hidden_size)

    def forward(
        self,
        batch_z: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode latent vectors into per-position token logits.

        Each latent vector is repeated across the resolved sequence length and
        passed through the GRU. ``target_tokens`` is used only to determine that
        length; its token values do not condition the decoding.

        Parameters
        ----------
        batch_z : torch.Tensor
            Batch of latent vectors with shape ``(size_b, size_z)``.
        target_tokens : torch.Tensor | None, optional
            Optional target sequence with shape ``(size_b, size_s)`` used to infer the output
            length. When omitted, the decoder's configured default sequence length is used.
            Default: ``None``.

        Returns
        -------
        torch.Tensor
            Logits with shape ``(size_b, size_s, size_output)``.
        """
        # TODO: Consider removing target_tokens from the forward method
        max_seq_len = self.resolve_max_seq_len(target_tokens)
        hidden = self.init_hidden(batch_z.size(0))
        # add dimension of 1 at 0th position to make the shape (1, size_b, size_z)
        # and then expand to (size_s, size_b, size_z). This means that for each
        # sample, the GRU sees the same latent vector at every time step.
        # repeat the same latent vector at every sequence position
        z_seq = batch_z.unsqueeze(0).expand(max_seq_len, -1, -1)
        # The _ is the hidden state of the last time step for each layer,
        # shape (num_layers, size_b, hidden_size)
        # The sequence_output is the hidden state at every time step. It is simply saying,
        # What does the GRU remember after seeing each token?
        sequence_output, _ = self.decode(z_seq, hidden)
        # Convert GRU hidden states into scores for each possible token.
        # the final shape is (max_seq_len, batch_size, vocabulary_size).
        # Transpose to (batch_size, max_seq_len, vocabulary_size).
        logits = self.decode_FC(sequence_output)
        return logits.transpose(0, 1)
