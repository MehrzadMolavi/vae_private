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

* B : batch size.
* T : ``max_seq_len``, the padded sequence length in tokens.
* V : vocabulary size (number of distinct tokens).
* L : latent dimension.
"""

# TODO: Change the wording in a way that every representation can be
#  applied to.

import torch
from torch import nn


class VAEEncoder(nn.Module):
    """Feed-forward encoder that maps a one-hot molecule to a latent point.

    The encoder does not return one fixed point. It predicts a Gaussian
    distribution in latent space (a mean and a log-variance for each latent
    dimension) and then draws a sample from it.

    Parameters
    ----------
    in_dimension : int
        Size of the flattened one-hot input, T * V.
    layer_1d : int
        Width of the first hidden layer.
    layer_2d : int
        Width of the second hidden layer.
    layer_3d : int
        Width of the third hidden layer.
    latent_dimension : int
        Size of the latent space, L.
    bias : bool, optional
        Whether the hidden Linear layers use a bias term. Default is True.

    Attributes
    ----------
    latent_dimension : int
        Size of the latent space, L.
    encode_nn : nn.Sequential
        Three Linear + ReLU layers that build the hidden features.
    encode_mu : nn.Linear
        Predicts the mean of the latent Gaussian.
    encode_log_var : nn.Linear
        Predicts the log-variance of the latent Gaussian.
    """

    def __init__(
        # TODO:any number of layers should be supported
        self,
        in_dimension: int,
        layer_1d: int,
        layer_2d: int,
        layer_3d: int,
        latent_dimension: int,
        bias: bool = True,
    ):
        super().__init__()
        # TODO: any activation function should be supported
        self.latent_dimension = latent_dimension
        self.encode_nn = nn.Sequential(
            nn.Linear(in_dimension, layer_1d, bias=bias),
            nn.ReLU(),
            nn.Linear(layer_1d, layer_2d, bias=bias),
            nn.ReLU(),
            nn.Linear(layer_2d, layer_3d, bias=bias),
            nn.ReLU(),
        )
        self.encode_mu = nn.Linear(layer_3d, latent_dimension)
        # Predict log-variance, not variance: any real number is a valid
        # log-variance, so the layer needs no positivity constraint.
        self.encode_log_var = nn.Linear(layer_3d, latent_dimension)

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor):
        """Draw a latent sample with the reparameterisation trick.

        Parameters
        ----------
        mu : torch.Tensor
            Latent means, shape (B, L).
        log_var : torch.Tensor
            Latent log-variances, shape (B, L).

        Returns
        -------
        torch.Tensor
            Sample ``z = mu + eps * std``, shape (B, L), where ``eps`` is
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
            Flattened one-hot molecules, float, shape (B, T * V).

        Returns
        -------
        z : torch.Tensor
            Random sample from the latent Gaussian, shape (B, L). The decoder
            uses it during training.
        mu : torch.Tensor
            Mean of the latent Gaussian, shape (B, L). Used as the fixed
            embedding in ``bo.py``, ``evaluate.py`` and the latent plots.
        log_var : torch.Tensor
            Log-variance of the latent Gaussian, shape (B, L). The KL term of
            the loss needs it.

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
    decoder does not feed its own predicted tokens back in.

    Parameters
    ----------
    latent_dimension : int
        Size of the latent space, L. This is also the GRU input size.
    gru_stack_size : int
        Number of stacked GRU layers.
    gru_neurons_num : int
        Hidden size of each GRU layer.
    out_dimension : int
        Number of logits per time step. Set it to the vocabulary size, V.

    Attributes
    ----------
    latent_dimension : int
        Size of the latent space, L.
    gru_stack_size : int
        Number of stacked GRU layers.
    gru_neurons_num : int
        Hidden size of each GRU layer.
    decode_RNN : nn.GRU
        The recurrent network.
    decode_FC : nn.Linear
        Maps each GRU output to V vocabulary logits.
    """

    def __init__(
        self, latent_dimension: int, gru_stack_size: int, gru_neurons_num: int, out_dimension: int
    ):
        super().__init__()
        self.latent_dimension = latent_dimension
        self.gru_stack_size = gru_stack_size
        self.gru_neurons_num = gru_neurons_num
        # batch_first=False means the GRU reads input as (T, B, L).
        self.decode_RNN = nn.GRU(
            input_size=latent_dimension,
            hidden_size=gru_neurons_num,
            num_layers=gru_stack_size,
            batch_first=False,
        )
        self.decode_FC = nn.Linear(gru_neurons_num, out_dimension)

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
        """Decode a batch of latent points into per-token logits.

        Parameters
        ----------
        z : torch.Tensor
            Latent points, shape (B, L).
        max_seq_len : int
            Number of time steps to unroll the GRU, T. The output has this
            many tokens per sequence.

        Returns
        -------
        torch.Tensor
            Logits for each token in the sequence, shape (B, T, V).
        """
        hidden = self.init_hidden(z.size(0))
        z_seq = z.unsqueeze(0).expand(max_seq_len, -1, -1)
        # now z_seq shape is (T, B, L), as required by the GRU.
        l1, hidden = self.decode_RNN(z_seq, hidden)
        out = self.decode_FC(l1)
        # the final shape is (T, B, V). Transpose to (B, T, V) for consistency with the encoder output.
        return out.transpose(0, 1)

    # TODO: Look up at the hidden to see why it has been used
