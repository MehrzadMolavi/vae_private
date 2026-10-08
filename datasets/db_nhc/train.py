import random
from torch.utils.data import DataLoader
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from autoencoder.decoders import GRUDecoder
from autoencoder.encoders import GaussianMLPEncoder
from autoencoder.models import MLPEncoderGRUDecoderVAE
from config import (
    LATENT_DIM, HIDDEN_DIMS, ACTIVATION,
    GRU_STACK, GRU_NEURONS,
    BATCH_SIZE, NUM_EPOCHS, LR_ENC, LR_DEC, KLD_ALPHA,
    MODEL_SAVE_PATH, DEVICE, TENSORBOARD_LOG_DIR,
)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch RNGs so a full run is reproducible.

    Covers weight initialisation, the latent-space sampling in the VAE, and
    DataLoader shuffling. Call once before building/training the model.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_one_hot(batch, vocab_size, device):
    """Turn a batch of token indices into the one-hot tensor the model expects.

    The dataset is stored as small integer indices (B, T) to save memory.
    Only the current batch is expanded, on the GPU.

    batch : (B, T) integer tensor; the value ``vocab_size`` marks padding
    returns: (B, T, vocab_size) float32 tensor, padding rows all-zero
    """
    one_hot = F.one_hot(batch.to(device).long(), vocab_size + 1)
    return one_hot[..., :vocab_size].float()


def cross_entropy(logits, target):
    """Manual cross-entropy, numerically stable — same result as nn.CrossEntropyLoss."""
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -log_probs[torch.arange(len(target)), target].mean()

def compute_elbo(x, x_hat, mus, log_vars, kld_alpha=KLD_ALPHA):
    """ELBO = cross-entropy reconstruction loss + KL divergence."""
    inp = x_hat.reshape(-1, x_hat.shape[2])
    target = x.reshape(-1, x.shape[2]).argmax(1)
    recon_loss = cross_entropy(inp, target)
    kld = -0.5 * torch.mean(1.0 + log_vars - mus.pow(2) - log_vars.exp())
    return recon_loss + kld_alpha * kld


def compute_recon_quality(x, x_hat):
    """Percentage of token positions correctly reconstructed."""
    _, x_hat_idx = x_hat.reshape(-1, x_hat.shape[2]).max(1)
    _, x_idx     = x.reshape(-1, x.shape[2]).max(1)

    differences = 1. - torch.abs(x_hat_idx - x_idx)
    differences = torch.clamp(differences, min=0., max=1.).float()   # was .double()
    quality     = 100. * torch.mean(differences)
    return quality.item()


def build_autoencoder(
    in_dim,
    vocab_size,
    max_seq_len=None,
    device=DEVICE,
    latent_dim=LATENT_DIM,
):
    """Instantiate the current VAE through the shared autoencoder interface."""
    return MLPEncoderGRUDecoderVAE(
        size_x=in_dim,
        layers=HIDDEN_DIMS,
        size_z=latent_dim,
        num_layers=GRU_STACK,
        hidden_size=GRU_NEURONS,
        size_output=vocab_size,
        size_s=max_seq_len,
        activation=ACTIVATION,
    ).to(device)


def build_vae(
    in_dim,
    vocab_size,
    device=DEVICE,
    latent_dim=LATENT_DIM,
    max_seq_len=None,
):
    """Instantiate the encoder and decoder used by the separate training loop.

    ``latent_dim`` defaults to ``config.LATENT_DIM`` (unchanged single-run
    behaviour); the latent-dimension sweep passes a different value per model.
    """
    encoder = GaussianMLPEncoder(
        size_x=in_dim,
        layers=HIDDEN_DIMS,
        size_z=latent_dim,
        activation=ACTIVATION,
    ).to(device)

    decoder = GRUDecoder(
        size_z=latent_dim,
        num_layers=GRU_STACK,
        hidden_size=GRU_NEURONS,
        size_output=vocab_size,
        size_s=max_seq_len,
    ).to(device)

    return encoder, decoder


def _run_decoder(decoder, z, max_seq_len, batch_size, device):
    """Run the GRU decoder for all timesteps and return the output tensor."""
    if hasattr(decoder, "size_s"):
        decoder.size_s = max_seq_len
    return decoder(z)


def train(
    encoder,
    decoder,
    train_loader,
    val_loader,
    max_seq_len,
    vocab_size,
    device=DEVICE,
    log_dir=TENSORBOARD_LOG_DIR
):

    if hasattr(decoder, "size_s"):
        decoder.size_s = max_seq_len

    opt_enc = torch.optim.Adam(encoder.parameters(), lr=LR_ENC)
    opt_dec = torch.optim.Adam(decoder.parameters(), lr=LR_DEC)

    writer = SummaryWriter(log_dir=log_dir)

    history = {
        "epoch": [],
        "loss": [],
        "report_epoch": [],
        "train_quality": [],
        "valid_quality": [],
    }

    best_valid_quality = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, NUM_EPOCHS + 1):

        # -------------------------
        # TRAIN
        # -------------------------
        encoder.train()
        decoder.train()

        epoch_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            # (B, T) indices -> (B, T, V) one-hot, on device
            batch = to_one_hot(batch, vocab_size, device)

            # (B, T, V) -> (B, T*V)
            inp_flat = batch.flatten(start_dim=1)

            encoded = encoder(inp_flat)
            z = encoded.batch_z
            mus = encoded.embedding
            log_vars = encoded.aux["log_var"]

            out_one_hot = decoder(z)
            # z_seq = z.unsqueeze(0).expand(max_seq_len, -1, -1)
            # hidden = decoder.init_hidden(batch.size(0))

            # out_seq, hidden = decoder(z_seq, hidden)

            # out_one_hot = out_seq.permute(1, 0, 2)

            loss = compute_elbo(batch, out_one_hot, mus, log_vars)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) at epoch {epoch}, batch {num_batches}")

            opt_enc.zero_grad()
            opt_dec.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(decoder.parameters()), 0.5
            )

            opt_enc.step()
            opt_dec.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)

        history["epoch"].append(epoch)
        history["loss"].append(avg_loss)
        writer.add_scalar("Loss/train", avg_loss, epoch)

        # -------------------------
        # VALIDATION
        # -------------------------
        if epoch % 10 == 0:

            encoder.eval()
            decoder.eval()

            with torch.no_grad():

                # ---- validation quality ----
                valid_quality = 0.0
                val_batches = 0

                for batch in val_loader:
                    batch = to_one_hot(batch, vocab_size, device)
                    inp_flat = batch.flatten(start_dim=1)

                    encoded = encoder(inp_flat)
                    z = encoded.batch_z
                    mus = encoded.embedding
                    log_vars = encoded.aux["log_var"]

                    out_valid = decoder(z)
                    # z_in = z.unsqueeze(0)
                    # hidden = decoder.init_hidden(batch_size=batch.size(0))

                    # out_valid = torch.zeros_like(batch, device=device)

                    # for t in range(max_seq_len):
                    #     out_t, hidden = decoder(z_in, hidden)
                    #     out_valid[:, t, :] = out_t[0]

                    valid_quality += compute_recon_quality(batch, out_valid)
                    val_batches += 1

                valid_quality /= max(1, val_batches)

                # ---- training quality (sample subset) ----
                train_quality = 0.0
                train_batches = 0

                for batch in train_loader:
                    batch = to_one_hot(batch, vocab_size, device)
                    inp_flat = batch.flatten(start_dim=1)

                    encoded = encoder(inp_flat)
                    z = encoded.batch_z
                    mus = encoded.embedding
                    log_vars = encoded.aux["log_var"]

                    out_train = decoder(z)
                    # z_in = z.unsqueeze(0)
                    # hidden = decoder.init_hidden(batch_size=batch.size(0))

                    # out_train = torch.zeros_like(batch, device=device)

                    # for t in range(max_seq_len):
                    #     out_t, hidden = decoder(z_in, hidden)
                    #     out_train[:, t, :] = out_t[0]

                    train_quality += compute_recon_quality(batch, out_train)
                    train_batches += 1

                    if train_batches >= 5:  # speed shortcut
                        break

                train_quality /= max(1, train_batches)

            history["report_epoch"].append(epoch)
            history["train_quality"].append(train_quality)
            history["valid_quality"].append(valid_quality)

            writer.add_scalar("Recon/train", train_quality, epoch)
            writer.add_scalar("Recon/valid", valid_quality, epoch)

            print(
                f"Epoch {epoch:4d} | "
                f"loss {avg_loss:.4f} | "
                f"train {train_quality:.1f}% | "
                f"val {valid_quality:.1f}%"
            )

            # -------------------------
            # EARLY STOPPING
            # -------------------------
            if valid_quality > best_valid_quality:
                best_valid_quality = valid_quality
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= 20 and best_valid_quality > 60.0:
                print("Early stopping triggered")
                break

    writer.close()

    print("Training complete.")
    return encoder, decoder, history


def evaluate_test_quality(encoder, decoder, test_loader, max_seq_len, vocab_size, device=DEVICE):
    """One-off reconstruction-quality check on a held-out test set.

    Mirrors the validation pass inside train(), but is meant to run once after
    training (and early stopping) is finished, on data the model never saw.
    """
    encoder.eval()
    decoder.eval()
    if hasattr(decoder, "size_s"):
        decoder.size_s = max_seq_len

    test_quality = 0.0
    test_batches = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = to_one_hot(batch, vocab_size, device)

            inp_flat = batch.flatten(start_dim=1)

            encoded = encoder(inp_flat)
            z = encoded.batch_z

            out_test = decoder(z)

            test_quality += compute_recon_quality(batch, out_test)
            test_batches += 1

    return test_quality / max(1, test_batches)


def save_checkpoint(encoder, decoder, unique_symbols, symbol_to_index, max_seq_len, path=MODEL_SAVE_PATH):
    """Save model weights and tokenizer metadata to a .pt file."""
    state = {
        "encoder_state_dict": encoder.state_dict(),
        "decoder_state_dict": decoder.state_dict(),
        "alphabet": unique_symbols,
        "symbol_to_index": symbol_to_index,
        "max_len": max_seq_len,
        "latent_dim": LATENT_DIM,
        "activation": encoder.activation,
    }
    torch.save(state, path)
    print(f"Model saved to {path}")
