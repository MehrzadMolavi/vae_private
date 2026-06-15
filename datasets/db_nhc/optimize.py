"""
This module performs hyperparameter optimisation for the NHC VAE using Optuna.  It runs multiple short training runs with different hyperparameters, and reports the best configuration at the end.  The best configuration is also saved to a JSON file for later use in the final long training run

The parameters optimised include:
- Architecture: latent dimension, layer sizes, GRU stack and neurons
- Optimizer: learning rates, batch size, KLD alpha
"""

import argparse
import json
import os

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from config import DEVICE, XYZ_DIR
from data import (
    generate_nhc_smiles,
    smiles_to_selfies_list,
    build_padded_tensor,
    train_val_split,
)
from tokenizer import build_vocabulary, encode_selfies
from train import build_vae, train



# Search settings


N_TRIALS              = 50
EPOCHS_PER_TRIAL      = 150     # shorter than the full run; final retrain uses NUM_EPOCHS
STUDY_NAME            = "nhc_vae"
STUDY_DB              = "sqlite:///optuna_nhc_vae.db"
BEST_CONFIG_PATH      = "best_config.json"



# Data is built once and reused across all trials

def build_dataset_once():
    """Generate molecules, tokenise, pad, and split.  Cached across trials."""
    print("Generating molecules (this only runs once)...")
    nhc_smiles, _ = generate_nhc_smiles(xyz_dir=None)  # skip XYZ during search
    nhc_smiles, nhc_selfies = smiles_to_selfies_list(nhc_smiles)

    unique_symbols, symbol_to_index, _ = build_vocabulary(nhc_selfies)
    vocab_size = len(unique_symbols)

    nhc_one_hot = encode_selfies(nhc_selfies, symbol_to_index)
    data, max_seq_len = build_padded_tensor(nhc_one_hot, device=DEVICE)
    data_train, data_valid = train_val_split(data)

    print(f"  Molecules : {len(nhc_smiles)}")
    print(f"  Vocab     : {vocab_size} tokens")
    print(f"  Max len   : {max_seq_len}")
    print(f"  Train/val : {len(data_train)} / {len(data_valid)}")
    return {
        "data_train": data_train,
        "data_valid": data_valid,
        "max_seq_len": max_seq_len,
        "vocab_size": vocab_size,
    }



# Objective
def make_objective(dataset):

    def objective(trial: optuna.Trial) -> float:
        #  Architecture
        latent_dim   = trial.suggest_categorical("latent_dim",  [8, 16, 25, 32, 64])
        layer_1d     = trial.suggest_categorical("layer_1d",    [128, 256, 512])
        layer_2d     = trial.suggest_categorical("layer_2d",    [64, 128, 256])
        layer_3d     = trial.suggest_categorical("layer_3d",    [32, 64, 128])
        gru_neurons  = trial.suggest_categorical("gru_neurons", [64, 128, 256])
        gru_stack    = trial.suggest_int("gru_stack", 1, 2)

        #  Optimizer
        lr_enc       = trial.suggest_float("lr_enc",    1e-4, 1e-2, log=True)
        lr_dec       = trial.suggest_float("lr_dec",    1e-4, 1e-2, log=True)
        batch_size   = trial.suggest_categorical("batch_size", [64, 128, 256, 512])
        kld_alpha    = trial.suggest_float("kld_alpha", 1e-3, 1.0,  log=True)

        # Build & train
        in_dim = dataset["max_seq_len"] * dataset["vocab_size"]
        encoder, decoder = build_vae(
            in_dim=in_dim,
            vocab_size=dataset["vocab_size"],
            device=DEVICE,
            latent_dim=latent_dim,
            layer_1d=layer_1d, layer_2d=layer_2d, layer_3d=layer_3d,
            gru_stack=gru_stack, gru_neurons=gru_neurons,
        )

        try:
            _, _, history = train(
                encoder, decoder,
                dataset["data_train"], dataset["data_valid"],
                dataset["max_seq_len"],
                device=DEVICE,
                log_dir=None,
                num_epochs=EPOCHS_PER_TRIAL,
                batch_size=batch_size,
                lr_enc=lr_enc, lr_dec=lr_dec,
                kld_alpha=kld_alpha,
                verbose=False,
                trial=trial,
            )
        except RuntimeError as e:
            # OOM or NaN — tell Optuna to skip this trial
            print(f"  [trial {trial.number}] runtime error: {e}")
            raise optuna.TrialPruned() from e

        valid_q = history["valid_quality"]
        if not valid_q:
            raise optuna.TrialPruned()
        best = float(max(valid_q))
        print(f"  [trial {trial.number}] best valid recon: {best:.2f}%")
        return best

    return objective


# Entry point

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Resume the existing study instead of creating a new one")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS,
                        help=f"Total trials to run (default {N_TRIALS})")
    args = parser.parse_args()

    dataset = build_dataset_once()

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STUDY_DB,
        direction="maximize",            # maximise validation reconstruction %
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(
            n_startup_trials=5,          # let the first 5 trials run uninterrupted
            n_warmup_steps=30,           # only prune after 30 epochs of evidence
        ),
        load_if_exists=args.resume,
    )

    print(f"\nStudy '{STUDY_NAME}' in {STUDY_DB}")
    print(f"Running {args.n_trials} trials on {DEVICE}\n")

    study.optimize(make_objective(dataset), n_trials=args.n_trials)

    # Report
    print("\n" + "=" * 60)
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best valid recon : {study.best_value:.2f}%")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k:<14s} = {v}")

    with open(BEST_CONFIG_PATH, "w") as f:
        json.dump({
            "best_value": study.best_value,
            "best_params": study.best_params,
            "trial_number": study.best_trial.number,
        }, f, indent=2)
    print(f"\nBest config saved to {BEST_CONFIG_PATH}")

    print("\nDrop these into config.py for the final long training run:")
    p = study.best_params
    print(f"    LATENT_DIM    = {p['latent_dim']}")
    print(f"    LAYER_1D      = {p['layer_1d']}")
    print(f"    LAYER_2D      = {p['layer_2d']}")
    print(f"    LAYER_3D      = {p['layer_3d']}")
    print(f"    GRU_STACK     = {p['gru_stack']}")
    print(f"    GRU_NEURONS   = {p['gru_neurons']}")
    print(f"    BATCH_SIZE    = {p['batch_size']}")
    print(f"    LR_ENC        = {p['lr_enc']:.2e}")
    print(f"    LR_DEC        = {p['lr_dec']:.2e}")
    print(f"    KLD_ALPHA     = {p['kld_alpha']:.4f}")


if __name__ == "__main__":
    main()
