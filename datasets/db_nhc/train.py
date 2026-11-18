"""Training pipeline for the NHC molecular VAE.

Builds the ``VAEEncoder``/``VAEDecoder`` pair, trains it on one-hot encoded
SELFIES molecules, and records per-epoch loss and periodic reconstruction
quality to TensorBoard and an in-memory history.
"""
import os
import random
import sys
from pathlib import Path
from torch.utils.data import DataLoader
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

# The autoencoder/ package sits at the repo root (two folders up from here).
# Add the root to the import path so this works from any folder.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from autoencoder.model import VAEEncoder, VAEDecoder
from config import (
    LATENT_DIM, HIDDEN_DIMS, ACTIVATION,
    GRU_STACK, GRU_NEURONS,
    BATCH_SIZE, NUM_EPOCHS, LR_ENC, LR_DEC, KLD_ALPHA,
    MODEL_SAVE_PATH, DEVICE, TENSORBOARD_LOG_DIR,
)

def set_seed(seed: int) -> None:
    """Makes training repeatable by fixing all randomness.

    Fixes the starting weights, the shuffle order and the noise ``eps``,
    and forces the GPU to do its math in a fixed order. Same seed ->
    same model -> same ``mu``.

    Parameters
    ----------
    seed : int
        Starting number for all random-number makers (``SEED`` in ``config.py``).

    Notes
    -----
    Call once at the top of the notebook, before any GPU work.
    """
    # Fix the random-number makers
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make the GPU repeat the same math
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def kl_beta(epoch: int, target_beta: float, warmup_epochs: int) -> float:
    """Compute the linearly warmed-up KL coefficient.

    Parameters
    ----------
    epoch : int
        One-based training epoch.
    target_beta : float
        Final coefficient applied to the KL term.
    warmup_epochs : int
        Epochs over which the KL weight increases linearly.

    Returns
    -------
    float
        KL coefficient at the requested epoch.
    """
    if warmup_epochs <= 0:
        return float(target_beta)
    fraction = min(max(epoch, 0) / float(warmup_epochs), 1.0)
    return float(target_beta) * fraction

def cyclical_kl_beta(epoch: int, target_beta: float, cycle_epochs: int) -> float:
    """Compute the cyclically warmed-up KL coefficient.

    Parameters
    ----------
    epoch : int
        One-based training epoch.
    target_beta : float
        Maximum coefficient applied to the KL term.
    cycle_epochs : int
        Number of epochs in each warmup cycle.

    Returns
    -------
    float
        KL coefficient for the requested epoch.
    """
    if cycle_epochs <= 0:
        return float(target_beta)

    fraction = ((epoch - 1) % cycle_epochs + 1) / cycle_epochs
    return float(target_beta) * fraction

def set_seed(seed):
    """Seed Python, NumPy and PyTorch RNGs so a full run is reproducible.

    Covers weight initialisation, the latent-space sampling in the VAE, and
    DataLoader shuffling. Call once before building/training the model.

    Parameters
    ----------
    seed : int
        Seed passed to ``random.seed``, ``np.random.seed``, ``torch.manual_seed``
        and, when CUDA is available, ``torch.cuda.manual_seed_all``.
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

    Parameters
    ----------
    batch : torch.Tensor
        Integer token indices, shape (B, T). The value ``vocab_size`` marks
        padding.
    vocab_size : int
        Number of SELFIES tokens; the number of one-hot feature columns.
    device : torch.device
        Device the one-hot tensor is built on.

    Returns
    -------
    torch.Tensor
        One-hot encoding, shape (B, T, vocab_size), float32. The padding column
        (index ``vocab_size``) is dropped, so padding positions are all-zero.
    """
    one_hot = F.one_hot(batch.to(device).long(), vocab_size + 1)
    return one_hot[..., :vocab_size].float()

def to_index_batch(batch, vocab_size, device):
    """Normalise a loader batch to (B, T) long token indices on device.

    New datasets yield (B, T) integer tensors (padding = ``vocab_size``)
    directly. Legacy one-hot (B, T, V) batches (vae_old.py) are reduced to
    indices with argmax; all-zero rows are padding and become ``vocab_size``.
    """
    if batch.dim() == 2:
        return batch.to(device=device, dtype=torch.long)
    pad_mask = (batch == 0).all(dim=-1)
    idx = batch.argmax(dim=-1).long()
    idx[pad_mask] = vocab_size
    return idx.to(device)

def cross_entropy(logits, target):
    """Manual cross-entropy, numerically stable — same result as nn.CrossEntropyLoss.

    Parameters
    ----------
    logits : torch.Tensor
        Unnormalised token scores, shape (N, C).
    target : torch.Tensor
        Ground-truth class index per row, shape (N,), values in [0, C).

    Returns
    -------
    torch.Tensor
        Scalar mean negative log-likelihood over the N rows.
    """
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -log_probs[torch.arange(len(target)), target].mean()

def compute_elbo(batch_idx, x_hat, mus, log_vars, kld_alpha=KLD_ALPHA):
    """ELBO = cross-entropy reconstruction loss + KL divergence.

    ``batch_idx`` holds the target token indices; positions equal to
    ``vocab_size`` are padding and are ignored by the loss.

    Parameters
    ----------
    batch_idx : torch.Tensor
        Integer token indices, shape (B, T).
    x_hat : torch.Tensor
        Decoder logits, shape (B, T, V).
    mus : torch.Tensor
        Encoder latent means, shape (B, L).
    log_vars : torch.Tensor
        Encoder latent log-variances, shape (B, L).
    kld_alpha : float, optional
        Weight on the KL term. Default is ``config.KLD_ALPHA``.

    Returns
    -------
    torch.Tensor
        Scalar loss: the mean cross-entropy reconstruction plus ``kld_alpha``
        times the mean KL divergence of the latent Gaussian from the unit prior.
    """
    pad_idx = x_hat.shape[2]
    logits = x_hat.reshape(-1, x_hat.shape[2])
    target = batch_idx.reshape(-1).to(device=logits.device, dtype=torch.long)
    recon_loss = F.cross_entropy(logits, target, ignore_index=pad_idx)
    kld = -0.5 * torch.mean(1.0 + log_vars - mus.pow(2) - log_vars.exp())
    return recon_loss + kld_alpha * kld


def compute_recon_quality(batch_idx, x_hat):
    """Percentage of token positions correctly reconstructed.

    Parameters
    ----------
    batch_idx : torch.Tensor
        Integer token indices, shape (B, T).
    x_hat : torch.Tensor
        Decoder logits, shape (B, T, V).

    Returns
    -------
    float
        Fraction (0-100) of token positions whose predicted token
        (``argmax`` of ``x_hat``) matches the input token (``argmax`` of ``x``).
    """
    pad_idx = x_hat.shape[2]
    pred = x_hat.argmax(dim=-1).long()
    target = batch_idx.to(device=pred.device, dtype=torch.long)
    mask = target != pad_idx
    if not mask.any():
        return 0.0
    return 100. * (pred[mask] == target[mask]).float().mean().item()


def build_vae(in_dim, vocab_size, device=DEVICE, latent_dim=LATENT_DIM):
    """Instantiate VAEEncoder and VAEDecoder and move them to device.

    ``latent_dim`` defaults to ``config.LATENT_DIM`` (unchanged single-run
    behaviour); the latent-dimension sweep passes a different value per model.

    Parameters
    ----------
    in_dim : int
        Flattened one-hot input width, ``max_seq_len * vocab_size``.
    vocab_size : int
        Decoder output width (number of SELFIES tokens).
    device : torch.device, optional
        Device to build the networks on. Default is ``config.DEVICE``.
    latent_dim : int, optional
        Size of the latent space. Default is ``config.LATENT_DIM``.

    Returns
    -------
    encoder : VAEEncoder
    decoder : VAEDecoder
        A freshly initialised encoder/decoder pair, both on ``device``.
    """
    encoder = VAEEncoder(
        in_dimension=in_dim,
        hidden_dims=HIDDEN_DIMS,
        latent_dimension=latent_dim,
        activation=ACTIVATION,
    ).to(device)

    decoder = VAEDecoder(
        latent_dimension=latent_dim,
        num_layers=GRU_STACK,
        hidden_size=GRU_NEURONS,
        out_dimension=vocab_size,
    ).to(device)

    return encoder, decoder

def train(
    encoder,
    decoder,
    train_loader,
    val_loader,
    max_seq_len,
    vocab_size,
    device=DEVICE,
    log_dir=TENSORBOARD_LOG_DIR,
    on_best=None,
):
    """Train the NHC VAE encoder/decoder pair for ``NUM_EPOCHS``.

    Each batch is one-hot encoded, flattened, encoded to a latent sample, and
    decoded back to token logits; the ELBO (see :func:`compute_elbo`) is
    minimised with per-network Adam optimisers and global gradient-norm
    clipping.

    Every 10th epoch a no-grad validation pass scores the whole validation set
    (and the first few training batches) with :func:`compute_recon_quality`,
    logging the results to TensorBoard and the returned history. Training stops
    early once validation quality has failed to improve for 20 consecutive
    report epochs while already above 60%.

    Parameters
    ----------
    encoder : VAEEncoder
        Encoder to train.
    decoder : VAEDecoder
        Decoder to train.
    train_loader : torch.utils.data.DataLoader
        Batches of integer token indices, shape (B, T).
    val_loader : torch.utils.data.DataLoader
        Batches of integer token indices, shape (B, T).
    max_seq_len : int
        Padded sequence length in tokens.
    vocab_size : int
        Number of SELFIES tokens (decoder output width).
    device : torch.device, optional
        Device to train on. Default is ``config.DEVICE``.
    log_dir : str, optional
        TensorBoard log directory. Default is ``config.TENSORBOARD_LOG_DIR``.
    on_best : callable, optional
        Function called as ``on_best(encoder, decoder, epoch)`` each time
        validation quality improves, e.g. to save the best model with
        ``latent.save_best``. Default is None (nothing is saved).

    Returns
    -------
    encoder : VAEEncoder
        The trained encoder.
    decoder : VAEDecoder
        The trained decoder.
    history : dict
        Keys ``"epoch"`` and ``"loss"`` (appended every epoch) and
        ``"report_epoch"``, ``"train_quality"``, ``"valid_quality"`` (appended
        every 10th epoch).

    Raises
    ------
    RuntimeError
        If a batch loss is non-finite.
    """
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
        #beta = kl_beta(epoch, KLD_ALPHA, warmup_epochs=0)
        beta = cyclical_kl_beta(epoch, KLD_ALPHA, cycle_epochs=10)
        # -------------------------
        # TRAIN
        # -------------------------
        encoder.train()
        decoder.train()

        epoch_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            # (B, T) integer indices; (B, T, V) one-hot for the encoder
            batch_idx = to_index_batch(batch, vocab_size, device)
            batch_one_hot = to_one_hot(batch_idx, vocab_size, device)

            # (B, T, V) -> (B, T*V)
            inp_flat = batch_one_hot.flatten(start_dim=1)

            z, mus, log_vars = encoder(inp_flat)

            out_one_hot = decoder(z, max_seq_len)
            # z_seq = z.unsqueeze(0).expand(max_seq_len, -1, -1)
            # hidden = decoder.init_hidden(batch.size(0))

            # out_seq, hidden = decoder(z_seq, hidden)

            # out_one_hot = out_seq.permute(1, 0, 2)

            loss = compute_elbo(batch_idx, out_one_hot, mus, log_vars, kld_alpha=beta)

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
                    batch_idx = to_index_batch(batch, vocab_size, device)
                    batch_one_hot = to_one_hot(batch_idx, vocab_size, device)
                    inp_flat = batch_one_hot.flatten(start_dim=1)

                    z, mus, log_vars = encoder(inp_flat)

                    out_valid = decoder(z, max_seq_len)
                    # z_in = z.unsqueeze(0)
                    # hidden = decoder.init_hidden(batch_size=batch.size(0))

                    # out_valid = torch.zeros_like(batch, device=device)

                    # for t in range(max_seq_len):
                    #     out_t, hidden = decoder(z_in, hidden)
                    #     out_valid[:, t, :] = out_t[0]

                    valid_quality += compute_recon_quality(batch_idx, out_valid)
                    val_batches += 1

                valid_quality /= max(1, val_batches)

                # ---- training quality (sample subset) ----
                train_quality = 0.0
                train_batches = 0

                for batch in train_loader:
                    batch_idx = to_index_batch(batch, vocab_size, device)
                    batch_one_hot = to_one_hot(batch_idx, vocab_size, device)
                    inp_flat = batch_one_hot.flatten(start_dim=1)

                    z, mus, log_vars = encoder(inp_flat)

                    out_train = decoder(z, max_seq_len)
                    # z_in = z.unsqueeze(0)
                    # hidden = decoder.init_hidden(batch_size=batch.size(0))

                    # out_train = torch.zeros_like(batch, device=device)

                    # for t in range(max_seq_len):
                    #     out_t, hidden = decoder(z_in, hidden)
                    #     out_train[:, t, :] = out_t[0]

                    train_quality += compute_recon_quality(batch_idx, out_train)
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
                if on_best is not None:
                    on_best(encoder, decoder, epoch)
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

    Parameters
    ----------
    encoder : VAEEncoder
    decoder : VAEDecoder
    test_loader : torch.utils.data.DataLoader
        Batches of integer token indices, shape (B, T).
    max_seq_len : int
        Padded sequence length in tokens.
    vocab_size : int
        Number of SELFIES tokens (decoder output width).
    device : torch.device, optional
        Device to run on. Default is ``config.DEVICE``.

    Returns
    -------
    float
        Mean reconstruction quality (0-100) over the test batches.
    """
    encoder.eval()
    decoder.eval()

    test_quality = 0.0
    test_batches = 0

    with torch.no_grad():
        for batch in test_loader:
            batch_idx = to_index_batch(batch, vocab_size, device)
            batch_one_hot = to_one_hot(batch_idx, vocab_size, device)

            inp_flat = batch_one_hot.flatten(start_dim=1)

            z, mus, log_vars = encoder(inp_flat)

            out_test = decoder(z, max_seq_len)

            test_quality += compute_recon_quality(batch_idx, out_test)
            test_batches += 1

    return test_quality / max(1, test_batches)


def save_checkpoint(encoder, decoder, unique_symbols, symbol_to_index, max_seq_len, path=MODEL_SAVE_PATH):
    """Save model weights and tokenizer metadata to a .pt file.

    Parameters
    ----------
    encoder : VAEEncoder
    decoder : VAEDecoder
    unique_symbols : list of str
        Token alphabet in order.
    symbol_to_index : dict
        Mapping from SELFIES token to index, used to decode later.
    max_seq_len : int
        Padded sequence length in tokens.
    path : str, optional
        Output ``.pt`` path. Default is ``config.MODEL_SAVE_PATH``.
    """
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
