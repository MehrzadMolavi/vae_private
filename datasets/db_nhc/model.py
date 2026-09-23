import torch
from torch import nn


class VAEEncoder(nn.Module):
    """Fully-connected encoder: flattened one-hot -> (z, mu, log_var)."""

    def __init__(self, in_dimension, layer_1d, layer_2d, layer_3d, latent_dimension):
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
        self.encode_log_var = nn.Linear(layer_3d, latent_dimension)

    @staticmethod
    def reparameterize(mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

    def forward(self, x):
        h = self.encode_nn(x)
        mu, log_var = self.encode_mu(h), self.encode_log_var(h)
        return self.reparameterize(mu, log_var), mu, log_var


class VAEDecoder(nn.Module):
    """GRU-based decoder: latent point -> sequence of token logits."""

    def __init__(self, latent_dimension, gru_stack_size, gru_neurons_num, out_dimension):
        super().__init__()
        self.latent_dimension = latent_dimension
        self.gru_stack_size = gru_stack_size
        self.gru_neurons_num = gru_neurons_num
        self.decode_RNN = nn.GRU(
            input_size=latent_dimension,
            hidden_size=gru_neurons_num,
            num_layers=gru_stack_size,
            batch_first=False,
        )
        self.decode_FC = nn.Linear(gru_neurons_num, out_dimension)

    def init_hidden(self, batch_size=1):
        w = next(self.parameters())
        return w.new_zeros(self.gru_stack_size, batch_size, self.gru_neurons_num)

    def forward(self, z, max_seq_len):
        hidden = self.init_hidden(z.size(0))
        z_seq = z.unsqueeze(0).expand(max_seq_len, -1, -1)
        l1, hidden = self.decode_RNN(z_seq, hidden)
        out = self.decode_FC(l1)
        return out.transpose(0, 1)
