#!/usr/bin/env python3
"""Standalone entry point for the latent-dimension sweep.

Builds the molecule dataset (fragments -> SMILES -> SELFIES -> one-hot tensor),
then trains one VAE for every dimension in ``config.LATENT_DIM_SWEEP`` and
writes all the plots via :func:`sweep.run_dim_sweep`:

  * each dimension's PCA / t-SNE / UMAP / training-curve, saved separately, and
  * one combined Tanimoto-decay plot with every dimension overlaid (y-axis 0-1).

Run it directly:

    python3 sweep_latent_dims.py

or on the cluster by pointing gpu.sh at this file instead of vae.py.
Edit the sweep range in config.py (the LATENT_DIM_SWEEP list).
"""

from config import DEVICE, SEED, XYZ_DIR, LATENT_DIM_SWEEP
from data import (
    NHC_WATER,
    generate_nhc_smiles,
    smiles_to_selfies_list,
    build_padded_tensor,
)
from tokenizer import build_vocabulary, encode_selfies
from train import set_seed
from sweep import run_dim_sweep


def main():
    set_seed(SEED)
    print("Device:", DEVICE)
    print("Latent-dimension sweep:", LATENT_DIM_SWEEP)

    # 1. Generate molecules (fragments -> SMILES), then convert to SELFIES.
    nhc_smiles, nhc_names = generate_nhc_smiles(xyz_dir=XYZ_DIR)
    name_by_smiles = dict(zip(nhc_smiles, nhc_names))
    nhc_smiles, nhc_selfies = smiles_to_selfies_list(nhc_smiles)
    nhc_names = [name_by_smiles.get(s, "") for s in nhc_smiles]
    print(f"Molecules (SELFIES-encodable): {len(nhc_smiles)}")

    # 2. Build vocabulary and one-hot encode.
    unique_symbols, symbol_to_index, _ = build_vocabulary(nhc_selfies)
    vocab_size = len(unique_symbols)
    nhc_one_hot = encode_selfies(nhc_selfies, symbol_to_index)

    # 3. Pad into a single (N, max_seq_len, vocab) tensor.
    data, max_seq_len = build_padded_tensor(nhc_one_hot, device=DEVICE)

    # 4. Train one VAE per dimension and produce all the plots.
    run_dim_sweep(
        data,
        max_seq_len,
        vocab_size,
        nhc_smiles,
        symbol_to_index,
        dims=LATENT_DIM_SWEEP,
        nhc_names=nhc_names,
        lambda_dict=NHC_WATER,
    )


if __name__ == "__main__":
    main()
