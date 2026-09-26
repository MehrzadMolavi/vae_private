"""Encoder and decoder networks for the SELFIES Variational Autoencoder (VAE).

This file defines the two halves of the VAE:

* ``VAEEncoder`` turns a one-hot SELFIES molecule into a point in latent space.
* ``VAEDecoder`` turns a point in latent space back into token logits.

This file only defines the networks. The loss (ELBO), the training loop and
checkpoint saving live in other files.

Used by:
    * ``train.py``: imports both classes. ``build_vae`` creates them with sizes
      from ``config.py``, and ``train`` trains them.
    * ``vae.py``: the main pipeline. It builds the models through
      ``train.build_vae``.
    * ``bo.py`` and ``evaluate.py``: call trained encoder and decoder objects
      to embed molecules and decode latent points.

Shape symbols used in the docstrings:
    B: batch size.
    T: ``max_seq_len``, the padded SELFIES length in tokens.
    V: vocabulary size (number of SELFIES symbols).
    L: latent dimension.
"""

import torch
from torch import nn


class VAEEncoder(nn.Module):
    """Feed-forward encoder that maps a one-hot molecule to a latent point.

    The encoder does not return one fixed point. It predicts a Gaussian
    distribution in latent space (a mean and a log-variance for each latent
    dimension) and then draws a sample from it.

    Attributes:
        latent_dimension (int): Size of the latent space, L.
        encode_nn (nn.Sequential): Three Linear + ReLU layers that build the
            hidden features.
        encode_mu (nn.Linear): Predicts the mean of the latent Gaussian.
        encode_log_var (nn.Linear): Predicts the log-variance of the latent
            Gaussian.
    """

    def __init__(self, in_dimension, layer_1d, layer_2d, layer_3d, latent_dimension):
        """Creates the encoder layers.

        Args:
            in_dimension (int): Size of the flattened one-hot input, T * V.
            layer_1d (int): Width of the first hidden layer.
            layer_2d (int): Width of the second hidden layer.
            layer_3d (int): Width of the third hidden layer.
            latent_dimension (int): Size of the latent space, L.
        """
        super().__init__()
        self.latent_dimension = latent_dimension
        self.encode_nn = nn.Sequential(
            nn.Linear(in_dimension, layer_1d),
            nn.ReLU(),
            nn.Linear(layer_1d, layer_2d),
            nn.ReLU(),
            nn.Linear(layer_2d, layer_3d),
            nn.ReLU(),
        )
        self.encode_mu = nn.Linear(layer_3d, latent_dimension)
        # Predict log-variance, not variance: any real number is a valid
        # log-variance, so the layer needs no positivity constraint.
        self.encode_log_var = nn.Linear(layer_3d, latent_dimension)

    @staticmethod
    def reparameterize(mu, log_var):
        """Draws a latent sample with the reparameterisation trick.

        Args:
            mu (torch.Tensor): Latent means, shape (B, L).
            log_var (torch.Tensor): Latent log-variances, shape (B, L).

        Returns:
            torch.Tensor: Sample ``z = mu + eps * std``, shape (B, L), where
            ``eps`` is standard normal noise.

        Why:
            Sampling directly from N(mu, std) would block gradients. Here the
            randomness sits only in ``eps``, so gradients can flow back
            through ``mu`` and ``std`` into the encoder.
        """
        # exp(0.5 * log_var) = sqrt(var) = standard deviation.
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

    def forward(self, x):
        """Encodes a batch of molecules and samples latent points.

        The output is random, even in ``eval()`` mode, because of the noise in
        ``reparameterize``. Use ``mu`` when you need a fixed embedding.

        Args:
            x (torch.Tensor): Flattened one-hot molecules, float, shape
                (B, T * V).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple
            ``(z, mu, log_var)``, each of shape (B, L):
                * z: Random sample from the latent Gaussian. The decoder uses
                  it during training.
                * mu: Mean of the latent Gaussian. Used as the fixed embedding
                  in ``bo.py``, ``evaluate.py`` and the latent plots.
                * log_var: Log-variance of the latent Gaussian. The KL term of
                  the loss needs it.
        """
        h = self.encode_nn(x)
        mu, log_var = self.encode_mu(h), self.encode_log_var(h)
        return self.reparameterize(mu, log_var), mu, log_var


class VAEDecoder(nn.Module):
    """GRU decoder that maps a latent point to per-token logits.

    The same latent vector ``z`` is the GRU input at every time step. The
    decoder does not feed its own predicted tokens back in.

    Attributes:
        latent_dimension (int): Size of the latent space, L.
        gru_stack_size (int): Number of stacked GRU layers.
        gru_neurons_num (int): Hidden size of each GRU layer.
        decode_RNN (nn.GRU): The recurrent network.
        decode_FC (nn.Linear): Maps each GRU output to V vocabulary logits.
    """

    def __init__(self, latent_dimension, gru_stack_size, gru_neurons_num, out_dimension):
        """Creates the decoder layers.

        Args:
            latent_dimension (int): Size of the latent space, L. This is also
                the GRU input size.
            gru_stack_size (int): Number of stacked GRU layers.
            gru_neurons_num (int): Hidden size of each GRU layer.
            out_dimension (int): Number of logits per time step. Set it to the
                vocabulary size, V.
        """
        super().__init__()
        self.latent_dimension = latent_dimension
        self.gru_stack_size = gru_stack_size
        self.gru_neurons_num = gru_neurons_num
        # batch_first=False means the GRU reads input as (time, batch, features).
        # This matches the older step-by-step callers (bo.py, train._run_decoder),
        # which pass one step shaped (1, B, L).
        # NOTE: forward() below builds input shaped (B, T, L), so the GRU reads
        # B as time and T as batch. Every output position is then the same, and
        # each molecule's output depends on the molecules before it in the batch.
        self.decode_RNN = nn.GRU(
            input_size=latent_dimension,
            hidden_size=gru_neurons_num,
            num_layers=gru_stack_size,
            batch_first=False,
        )
        self.decode_FC = nn.Linear(gru_neurons_num, out_dimension)

    def init_hidden(self, batch_size=1):
        """Creates an all-zero starting hidden state for the GRU.

        Args:
            batch_size (int): Number of sequences in the batch. Defaults to 1.

        Returns:
            torch.Tensor: Zeros of shape
            (gru_stack_size, batch_size, gru_neurons_num).
        """
        # Borrow a parameter tensor so the zeros get the model's dtype and device.
        w = next(self.parameters())
        return w.new_zeros(self.gru_stack_size, batch_size, self.gru_neurons_num)

    def forward(self, z, max_seq_len):
        hidden = self.init_hidden(z.size(0))
        z_seq = z.unsqueeze(0).expand(max_seq_len, -1, -1)
        l1, hidden = self.decode_RNN(z_seq, hidden)
        out = self.decode_FC(l1)
        return out.transpose(0, 1)
