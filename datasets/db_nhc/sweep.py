#!/usr/bin/env python3
"""Latent-dimension sweep.

Trains a fresh VAE for each latent dimension in ``config.LATENT_DIM_SWEEP``
(all other hyperparameters fixed), saves every per-model plot (PCA / t-SNE /
UMAP / training curve) separately per dimension, and overlays all their
Tanimoto-decay curves on a single plot with the y-axis fixed to 0-1.

The data split, weight initialisation and DataLoader shuffling use the same
SEED for every dimension, so the only thing that varies between models is the
size of the latent space -- making the overlaid curves directly comparable.
"""

from torch.utils.data import DataLoader

from config import (
    SEED,
    BATCH_SIZE,
    DEVICE,
    LATENT_DIM_SWEEP,
    N_TANIMOTO_PAIRS,
    N_INTERP_STEPS,
    TANIMOTO_SWEEP_SAVE_PATH,
    COLOR_TSNE_BY_SEGMENT,
    HIGHLIGHT_WINGTIPS,
    HIGHLIGHT_BACKBONES,
    HIGHLIGHT_LINKERS,
    SHOW_KNOWN_LIGANDS,
    COLOR_UMAP_BY_CLUSTER,
    UMAP_N_CLUSTERS,
    run_name_for,
    fig_path_for,
)
from data import NHC_WATER, split_indices
from train import set_seed, build_vae, train
from bo import encode_all_molecules
from evaluate import (
    plot_pca_latent,
    plot_tsne_latent,
    plot_umap_latent,
    plot_training_curve,
    compute_tanimoto_decay,
    plot_tanimoto_decay_multi,
)


def run_dim_sweep(
    data,
    max_seq_len,
    vocab_size,
    nhc_smiles,
    symbol_to_index,
    dims=None,
    nhc_names=None,
    lambda_dict=None,
    device=DEVICE,
    train_ratio=0.8,
    val_ratio=0.1,
):
    """Train one VAE per latent dimension and overlay their Tanimoto-decay curves.

    Parameters
    ----------
    data          : (N, max_seq_len, vocab) one-hot tensor of all molecules.
    max_seq_len   : sequence length used to size the model / decode loop.
    vocab_size    : number of SELFIES tokens (decoder output size).
    nhc_smiles    : list of original SMILES (index-aligned with ``data``).
    symbol_to_index : SELFIES token -> index map (for decoding).
    dims          : latent dimensions to sweep. Defaults to
                    ``config.LATENT_DIM_SWEEP``.
    nhc_names     : optional molecule names for t-SNE / UMAP colouring.
    lambda_dict   : known SMILES -> lambda_max map. Defaults to ``NHC_WATER``.
    device        : torch device used for training and decoding. Defaults to
                    ``config.DEVICE``.
    train_ratio   : fraction of molecules used for training (one fixed split is reused).
    val_ratio     : fraction of molecules used for validation.

    Returns
    -------
    curves : dict {latent_dim: mean_sim array} of the Tanimoto-decay curves.
    """
    dims = list(dims) if dims is not None else list(LATENT_DIM_SWEEP)
    lambda_dict = NHC_WATER if lambda_dict is None else lambda_dict

    # One fixed split, reused for every dimension so curves are comparable.
    train_idx, val_idx, _ = split_indices(
        data.size(0), train_ratio, val_ratio, seed=SEED
    )
    data_train = data[train_idx]
    data_valid = data[val_idx]
    in_dim = max_seq_len * vocab_size

    highlight_segments = {
        "wingtip": HIGHLIGHT_WINGTIPS,
        "backbone": HIGHLIGHT_BACKBONES,
        "linker": HIGHLIGHT_LINKERS,
    }

    curves = {}
    for dim in dims:
        print(f"\n=== Latent-dimension sweep: dim {dim} ===")

        # Re-seed so init + shuffling are identical for every dimension.
        set_seed(SEED)
        encoder, decoder = build_vae(
            in_dim, vocab_size, device=device, latent_dim=dim
        )

        train_loader = DataLoader(data_train, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(data_valid, batch_size=BATCH_SIZE)

        encoder, decoder, history = train(
            encoder,
            decoder,
            train_loader,
            val_loader,
            max_seq_len,
            device=device,
            log_dir=f"./runs/{run_name_for(dim)}",
        )

        all_latent_mu = encode_all_molecules(encoder, data, device=device)

        # --- per-dimension plots, saved separately (names carry the dim) ---
        plot_training_curve(
            history, save_path=fig_path_for("training_curve", dim)
        )
        plot_pca_latent(
            all_latent_mu,
            title=f"NHC VAE — latent space (PCA), dim {dim}",
            save_path=fig_path_for("pca", dim),
        )
        plot_tsne_latent(
            all_latent_mu,
            nhc_smiles,
            lambda_dict,
            title=f"NHC VAE — latent space (t-SNE), dim {dim}",
            save_path=fig_path_for("tsne", dim),
            names=nhc_names,
            color_by_segment=COLOR_TSNE_BY_SEGMENT,
            highlight_segments=highlight_segments,
            show_known=SHOW_KNOWN_LIGANDS,
        )
        plot_umap_latent(
            all_latent_mu,
            nhc_smiles,
            lambda_dict,
            title=f"NHC VAE — latent space (UMAP), dim {dim}",
            save_path=fig_path_for("umap", dim),
            names=nhc_names,
            color_by_segment=COLOR_TSNE_BY_SEGMENT,
            highlight_segments=highlight_segments,
            show_known=SHOW_KNOWN_LIGANDS,
            color_by_cluster=COLOR_UMAP_BY_CLUSTER,
            n_clusters=UMAP_N_CLUSTERS,
        )

        # --- Tanimoto-decay curve (computed only; plotted together below) ---
        curves[dim] = compute_tanimoto_decay(
            all_latent_mu,
            nhc_smiles,
            decoder,
            max_seq_len,
            symbol_to_index,
            pair_indices=val_idx,
            n_pairs=N_TANIMOTO_PAIRS,
            n_steps=N_INTERP_STEPS,
            device=device,
        )

    # --- single overlaid Tanimoto plot for the whole sweep (y-axis 0-1) ---
    plot_tanimoto_decay_multi(
        curves,
        title="Tanimoto Decay in the Latent Space",
        save_path=TANIMOTO_SWEEP_SAVE_PATH,
        y_range=(0.0, 1.0),
    )
    print(f"\nSweep complete. Combined plot saved to {TANIMOTO_SWEEP_SAVE_PATH}")
    return curves
