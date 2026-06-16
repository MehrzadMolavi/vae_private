import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from model import VAEEncoder, VAEDecoder
from config import (
    LATENT_DIM, LAYER_1D, LAYER_2D, LAYER_3D,
    GRU_STACK, GRU_NEURONS,
    BATCH_SIZE, NUM_EPOCHS, LR_ENC, LR_DEC, KLD_ALPHA,
    MODEL_SAVE_PATH, DEVICE, TENSORBOARD_LOG_DIR,
)


def compute_elbo(x, x_hat, mus, log_vars, kld_alpha=KLD_ALPHA):
    """ELBO = cross-entropy reconstruction loss + KL divergence."""
    inp = x_hat.reshape(-1, x_hat.shape[2])
    target = x.reshape(-1, x.shape[2]).argmax(1)
    recon_loss = nn.CrossEntropyLoss()(inp, target)
    kld = -0.5 * torch.mean(1.0 + log_vars - mus.pow(2) - log_vars.exp())
    return recon_loss + kld_alpha * kld


def compute_recon_quality(x, x_hat):
    """Percentage of token positions correctly reconstructed."""
    x_idx = x.reshape(-1, x.shape[2]).argmax(1)
    x_hat_idx = x_hat.reshape(-1, x_hat.shape[2]).argmax(1)
    return 100.0 * (x_idx == x_hat_idx).float().mean().item()


def build_vae(in_dim, vocab_size, device=DEVICE):
    """Instantiate VAEEncoder and VAEDecoder and move them to device."""
    encoder = VAEEncoder(
        in_dimension=in_dim,
        layer_1d=LAYER_1D,
        layer_2d=LAYER_2D,
        layer_3d=LAYER_3D,
        latent_dimension=LATENT_DIM,
    ).to(device)

    decoder = VAEDecoder(
        latent_dimension=LATENT_DIM,
        gru_stack_size=GRU_STACK,
        gru_neurons_num=GRU_NEURONS,
        out_dimension=vocab_size,
    ).to(device)

    return encoder, decoder


def _unwrap(batch):
    """DataLoader on a TensorDataset yields ``[tensor]``; unwrap to ``tensor``.
    Pass-through if already a plain tensor."""
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


def _run_decoder(decoder, z, max_seq_len, batch_size, device):
    """Run the GRU decoder for all timesteps and return the output tensor."""
    z_in = z.unsqueeze(0)
    hidden = decoder.init_hidden(batch_size=batch_size)
    out = torch.zeros(batch_size, max_seq_len, z.shape[-1] if False else
                      decoder.decode_FC.out_features, device=device)
    for t in range(max_seq_len):
        out_t, hidden = decoder(z_in, hidden)
        out[:, t, :] = out_t[0]
    return out


def train(encoder, decoder, data_train, data_valid, max_seq_len, device=DEVICE,
          log_dir=TENSORBOARD_LOG_DIR):
    """
    Run the full training loop with validation monitoring and early stopping.

    Prints train loss + validation reconstruction quality every 10 epochs.
    Stops early if validation quality has not improved for 20 consecutive
    reporting steps (i.e. 200 epochs) and is already above 60 %.

    Logs scalars to TensorBoard (``log_dir``) live during training:
      * Loss/train          (every epoch)
      * Recon/train         (every reporting step)
      * Recon/valid         (every reporting step)
    Launch ``tensorboard --logdir runs`` in another terminal to watch.

    Returns (encoder, decoder, history) where ``history`` is a dict with
    keys ``epoch``, ``loss``, ``report_epoch``, ``train_quality`` and
    ``valid_quality`` for plotting the training curve afterwards.
    """
    opt_enc = torch.optim.Adam(encoder.parameters(), lr=LR_ENC)
    opt_dec = torch.optim.Adam(decoder.parameters(), lr=LR_DEC)

    writer = SummaryWriter(log_dir=log_dir)
    history = {
        "epoch": [], "loss": [],
        "report_epoch": [], "train_quality": [], "valid_quality": [],
    }

    best_valid_quality = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        # --- training pass ---
        encoder.train()
        decoder.train()

        epoch_loss = 0.0
        num_batches = 0

        for batch in data_train:
            batch = _unwrap(batch).to(device, non_blocking=True)
            if len(batch) == 0:
                continue

            inp_flat = batch.flatten(start_dim=1)
            z, mus, log_vars = encoder(inp_flat)

            z_in = z.unsqueeze(0)
            hidden = decoder.init_hidden(batch_size=len(batch))
            out_one_hot = torch.zeros_like(batch, device=device)
            for t in range(max_seq_len):
                out_t, hidden = decoder(z_in, hidden)
                out_one_hot[:, t, :] = out_t[0]

            loss = compute_elbo(batch, out_one_hot, mus, log_vars)
            opt_enc.zero_grad()
            opt_dec.zero_grad()
            loss.backward(retain_graph=True)
            nn.utils.clip_grad_norm_(decoder.parameters(), 0.5)
            opt_enc.step()
            opt_dec.step()
            epoch_loss += loss.item()
            num_batches += 1

        # --- record / log the average training loss for this epoch ---
        avg_loss = epoch_loss / max(1, num_batches)
        history["epoch"].append(epoch)
        history["loss"].append(avg_loss)
        writer.add_scalar("Loss/train", avg_loss, epoch)

        # --- validation pass every 10 epochs ---
        if epoch % 10 == 0:
            encoder.eval()
            decoder.eval()
            with torch.no_grad():
                # validation quality (averaged over the whole val_loader)
                valid_quality_sum = 0.0
                valid_count = 0
                for val_batch in data_valid:
                    val_batch = _unwrap(val_batch).to(device, non_blocking=True)
                    inp_flat = val_batch.flatten(start_dim=1)
                    z, mus, log_vars = encoder(inp_flat)
                    out_valid = _run_decoder(
                        decoder,
                        z,
                        max_seq_len,
                        batch_size=len(val_batch),
                        device=device,
                    )
                    valid_quality_sum += compute_recon_quality(val_batch, out_valid)
                    valid_count += 1
                valid_quality = valid_quality_sum / max(1, valid_count)

                # training quality — sample first 5 batches to keep this cheap
                train_quality_sum = 0.0
                train_count = 0
                for tr_batch in data_train:
                    tr_batch = _unwrap(tr_batch).to(device, non_blocking=True)
                    inp_flat_tr = tr_batch.flatten(start_dim=1)
                    z_tr, _, _ = encoder(inp_flat_tr)
                    out_train = _run_decoder(
                        decoder,
                        z_tr,
                        max_seq_len,
                        batch_size=len(tr_batch),
                        device=device,
                    )
                    train_quality_sum += compute_recon_quality(tr_batch, out_train)
                    train_count += 1
                    if train_count >= 5:
                        break
                train_quality = train_quality_sum / max(1, train_count)

            # record + log to TensorBoard
            history["report_epoch"].append(epoch)
            history["train_quality"].append(train_quality)
            history["valid_quality"].append(valid_quality)
            writer.add_scalar("Recon/train", train_quality, epoch)
            writer.add_scalar("Recon/valid", valid_quality, epoch)

            print(
                f"Epoch {epoch:>4d}/{NUM_EPOCHS}  |  "
                f"loss: {avg_loss:.4f}  |  "
                f"train recon: {train_quality:.1f}%  |  "
                f"valid recon: {valid_quality:.1f}%"
            )

            # --- early stopping ---
            if valid_quality > best_valid_quality:
                best_valid_quality = valid_quality
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= 20 and best_valid_quality > 60.0:
                print(f"Early stopping at epoch {epoch} "
                      f"(best valid quality: {best_valid_quality:.1f}%)")
                break

    writer.close()
    print("Training complete.")
    return encoder, decoder, history


def save_checkpoint(encoder, decoder, unique_symbols, symbol_to_index, max_seq_len, path=MODEL_SAVE_PATH):
    """Save model weights and tokenizer metadata to a .pt file."""
    state = {
        "encoder_state_dict": encoder.state_dict(),
        "decoder_state_dict": decoder.state_dict(),
        "alphabet": unique_symbols,
        "symbol_to_index": symbol_to_index,
        "max_len": max_seq_len,
        "latent_dim": LATENT_DIM,
    }
    torch.save(state, path)
    print(f"Model saved to {path}")
