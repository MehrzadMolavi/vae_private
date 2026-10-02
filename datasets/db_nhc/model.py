"""Encoder and decoder networks for a sequence-based molecular Variational Autoencoder (VAE).

This module defines the two halves of the VAE: an encoder that turns a
one-hot encoded molecule string (e.g. SMILES or SELFIES) into a point in
latent space, and a decoder that turns a point in latent space back into
token logits.

Routine Listings
----------------
VAEEncoder
    Feed-forward encoder that maps a one-hot molecule to a latent point.
VAEDecoder
    GRU decoder that maps a latent point to per-token logits.

Notes
-----
See ``README.md`` at the repo root for which files use these classes.

Shape symbols used in the docstrings:

* batch_size : batch size.
* max_seq_len : the padded sequence length in tokens.
* vocabulary_size : vocabulary size (number of distinct tokens).
* L : latent dimension.
"""

import torch
from torch import nn


# Activation functions the encoder can use, by the name given in config.py.
ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class VAEEncoder(nn.Module):
    """Feed-forward encoder that maps a one-hot molecule to a latent point.

    The encoder does not return one fixed point. It predicts a Gaussian
    distribution in latent space (a mean and a log-variance for each latent
    dimension) and then draws a sample from it. Each hidden layer is a Linear
    layer followed by the activation function named by ``activation``."""

    def __init__(
        self,
        in_dimension: int,
        hidden_dims: list[int],
        latent_dimension: int,
        activation: str = "relu",
        bias: bool = True,
    ):
        """Parameters
        ----------
        in_dimension : int
            Size of the flattened one-hot input, max_seq_len * vocabulary_size.
        hidden_dims : list of int
            Width of each hidden layer, in order. One Linear + activation
            layer is built per entry, e.g. ``[256, 128, 64]`` gives three
            layers.
        latent_dimension : int
            Size of the latent space, L.
        activation : str, optional
            Name of the activation function used after each hidden Linear
            layer. One of ``"relu"``, ``"leaky_relu"``, ``"elu"``,
            ``"gelu"``, ``"silu"``, ``"tanh"`` (the keys of ``ACTIVATIONS``).
            Default is ``"relu"``.
        bias : bool, optional
            Whether the hidden Linear layers use a bias term. Default is True.

        Raises
        ------
        ValueError
            If ``activation`` is not a key of ``ACTIVATIONS``."""
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}. "
                f"Choose one of: {', '.join(ACTIVATIONS)}."
            )
        self.latent_dimension = latent_dimension
        # Kept so save_checkpoint can store it; it is not in the state_dict.
        self.activation = activation
        layers = []
        prev = in_dimension
        for width in hidden_dims:
            layers.append(nn.Linear(prev, width, bias=bias))
            layers.append(ACTIVATIONS[activation]())
            prev = width
        self.encode_nn = nn.Sequential(*layers)

        self.encode_mu = nn.Linear(prev, latent_dimension)
        # Predict log-variance, not variance: any real number is a valid
        # log-variance, so the layer needs no positivity constraint.
        self.encode_log_var = nn.Linear(prev, latent_dimension)

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor):
        """Draw a latent sample with the reparameterisation trick.

        Parameters
        ----------
        mu : torch.Tensor shape (Batch_Size, Latent_Dimension)
            Latent means.
        log_var : torch.Tensor shape (Batch_Size, Latent_Dimension)
            Latent log-variances.

        Returns
        -------
        torch.Tensor
            Sample ``z = mu + eps * std``, shape (Batch_Size, Latent_Dimension), where ``eps`` is
            standard normal noise.

        Notes
        -----
        Sampling directly from N(mu, std) would block gradients. Here the
        randomness sits only in ``eps``, so gradients can flow back through
        ``mu`` and ``std`` into the encoder.
        """
        # exp(0.5 * log_var) = sqrt(var) = standard deviation.
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

    def forward(self, x: torch.Tensor):
        """Encode a batch of molecules and sample latent points.

        Parameters
        ----------
        x : torch.Tensor
            Flattened one-hot molecules, float, shape (Batch_Size, max_seq_len * vocab_size).

        Returns
        -------
        z : torch.Tensor
            Random sample from the latent Gaussian, shape (Batch_Size, Latent_Dimension). The decoder
            uses it during training.
        mu : torch.Tensor
            Mean of the latent Gaussian, shape (Batch_Size, Latent_Dimension). Used as the fixed
            embedding in ``bo.py``, ``evaluate.py`` and the latent plots.
        log_var : torch.Tensor
            Log-variance of the latent Gaussian, shape (Batch_Size, Latent_Dimension).

        Notes
        -----
        The output ``z`` is random, even in ``eval()`` mode, because of the
        noise in ``reparameterize``. Use ``mu`` when you need a fixed
        embedding.
        """
        h = self.encode_nn(x)
        mu, log_var = self.encode_mu(h), self.encode_log_var(h)
        return self.reparameterize(mu, log_var), mu, log_var


class VAEDecoder(nn.Module):
    """GRU decoder that maps a latent point to per-token logits.

    The same latent vector ``z`` is the GRU input at every time step. The
    decoder does not feed its own predicted tokens back in."""

    def __init__(
        self,
        latent_dimension: int,
        num_layers: int,
        hidden_size: int,
        out_dimension: int,
    ):
        """
        Parameters
        ----------
        latent_dimension : int
            Size of the latent space, L. This is also the GRU input size.
        num_layers : int
            Number of stacked GRU layers.
        hidden_size : int
            Hidden size of each GRU layer.
        out_dimension : int
            Number of logits per time step. Set it to ``vocabulary_size``.
        """
        super().__init__()
        self.latent_dimension = latent_dimension
        self.gru_stack_size = num_layers
        self.gru_neurons_num = hidden_size
        # batch_first=False means the GRU reads input as (T, B, L).
        self.decode_RNN = nn.GRU(
            input_size=latent_dimension,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )
        self.decode_FC = nn.Linear(hidden_size, out_dimension)

    def init_hidden(self, batch_size: int = 1):
        """Create an all-zero starting hidden state for the GRU.

        Parameters
        ----------
        batch_size : int, optional
            Number of sequences in the batch. Default is 1.

        Returns
        -------
        torch.Tensor
            Zeros of shape (gru_stack_size, batch_size, gru_neurons_num), with
            the same dtype and device as the model parameters.
        """
        # Borrow a parameter tensor so the zeros get the model's dtype and device.
        w = next(self.parameters())
        return w.new_zeros(self.gru_stack_size, batch_size, self.gru_neurons_num)

    def forward(self, z: torch.Tensor, max_seq_len: int):
        """Decode a batch of latent points into token scores.

        Parameters
        ----------
        z : torch.Tensor
            Latent points, shape (Batch_Size, Latent_Dimension).
        max_seq_len : int
            Number of time steps to unroll the GRU. The output has this
            many tokens per sequence.

        Returns
        -------
        torch.Tensor
            Logits for each token in the sequence, shape (batch_size, max_seq_len, vocabulary_size).
        """
        hidden = self.init_hidden(z.size(0))
        z_seq = z.unsqueeze(0).expand(max_seq_len, -1, -1)
        # now z_seq shape is (T, B, L), as required by the GRU.
        l1, hidden = self.decode_RNN(z_seq, hidden)
        out = self.decode_FC(l1)
        # the final shape is (max_seq_len, batch_size, vocabulary_size). Transpose to (batch_size, max_seq_len, vocabulary_size) for consistency with the encoder output.
        return out.transpose(0, 1)

    # TODO: Look up at the hidden to see why it has been used
