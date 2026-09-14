import numpy as np
import torch
import selfies as sf
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from rdkit.Chem import MolToSmiles, MolFromSmiles

from config import N_BO_ITER, XI, DEVICE


def canonical(smi):
    mol = MolFromSmiles(smi)
    return MolToSmiles(mol) if mol else smi


def encode_all_molecules(encoder, data, device=DEVICE):
    """Return a (N, latent_dim) array of mu vectors for every molecule in data."""
    encoder.eval()
    latent_mus = []
    with torch.no_grad():
        for i in range(data.size(0)):
            inp_flat = data[i].unsqueeze(0).flatten(start_dim=1)
            _, mu, _ = encoder(inp_flat)
            latent_mus.append(mu.cpu().numpy()[0])
    return np.array(latent_mus)


def build_gp_training_set(nhc_smiles, all_latent_mu, lambda_dict):
    """
    Match SMILES from lambda_dict to nhc_smiles and collect latent vectors.

    Returns
    -------
    X_train       : (n_known, latent_dim) array
    y_train       : (n_known,) array of lambda_max values
    known_indices : list of int — positions in nhc_smiles
    """
    X_train, y_train, known_indices = [], [], []
    for smi, lam in lambda_dict.items():
        if smi in nhc_smiles:
            idx = nhc_smiles.index(smi)
            X_train.append(all_latent_mu[idx])
            y_train.append(lam)
            known_indices.append(idx)
            print(f"  Found molecule {idx}: lambda_max = {lam} nm")
        else:
            print(f"  WARNING: SMILES not found in dataset: {smi[:60]}...")
    return np.array(X_train), np.array(y_train), known_indices


def fit_gp(X_train, y_train_neg):
    """Fit a GP on (latent vectors, negated lambda_max) for minimisation."""
    kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e-1))
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        n_restarts_optimizer=10,
    )
    gp.fit(X_train, y_train_neg)
    return gp


def expected_improvement(X_candidates, gp, y_best_neg, xi=XI):
    """
    Expected Improvement for minimisation of negated lambda_max.

    Parameters
    ----------
    X_candidates : (n, latent_dim) array
    gp           : fitted GaussianProcessRegressor
    y_best_neg   : float — best (lowest) negated lambda seen so far
    xi           : exploration-exploitation tradeoff

    Returns
    -------
    ei : (n,) array
    """
    mu, sigma = gp.predict(X_candidates, return_std=True)
    improvement = y_best_neg - mu - xi
    Z = improvement / (sigma + 1e-9)
    ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-10] = 0.0
    return ei


def decode_latent_to_selfies(z_vector, decoder, max_seq_len, symbol_to_index, device=DEVICE):
    """Decode a single latent vector through the VAE decoder to a SELFIES string."""
    idx_to_symbol = {v: k for k, v in symbol_to_index.items()}
    decoder.eval()
    with torch.no_grad():
        z_t = (
            torch.tensor(z_vector, dtype=torch.float)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )
        hidden = decoder.init_hidden(batch_size=1)
        tokens = []
        for _ in range(max_seq_len):
            out_t, hidden = decoder(z_t, hidden)
            token_idx = out_t[0, 0].argmax().item()
            tokens.append(token_idx)

    selfies_str = "".join(
        idx_to_symbol.get(t, "")
        for t in tokens
        if idx_to_symbol.get(t, "") not in ("[nop]", "")
    )
    return selfies_str


def run_bo(
    all_latent_mu,
    X_train,
    y_train,
    known_indices,
    nhc_smiles,
    decoder,
    max_seq_len,
    symbol_to_index,
    device=DEVICE,
    n_iter=N_BO_ITER,
    xi=XI,
):
    """
    Run the Bayesian Optimisation loop over the VAE latent space.

    We maximise lambda_max by minimising its negation via Expected Improvement.
    At each iteration the GP is refit on all observed (latent, lambda) pairs,
    the highest-EI candidate is decoded, and its GP-predicted value is used as
    a surrogate label for the next round.

    Returns
    -------
    bo_results : list of dicts, one per iteration
    """
    y_train_neg = -y_train
    X_obs = X_train.copy()
    y_obs = y_train_neg.copy()
    selected_indices = set(known_indices)

    print(f"Starting BO with {len(X_obs)} known molecules")
    print(f"Current best lambda_max = {-np.min(y_obs):.1f} nm  "
          f"(molecule index {known_indices[int(np.argmin(y_obs))]})")
    print()

    bo_results = []

    for iteration in range(1, n_iter + 1):
        gp = fit_gp(X_obs, y_obs)

        y_best_neg = np.min(y_obs)
        ei_all = expected_improvement(all_latent_mu, gp, y_best_neg, xi=xi)
        for idx in selected_indices:
            ei_all[idx] = -1.0

        next_idx = int(np.argmax(ei_all))
        z_next = all_latent_mu[next_idx]
        ei_next = ei_all[next_idx]

        mu_next, sigma_next = gp.predict(z_next.reshape(1, -1), return_std=True)
        predicted_lambda = -mu_next[0]

        decoded_selfies = decode_latent_to_selfies(
            z_next, decoder, max_seq_len, symbol_to_index, device
        )
        try:
            decoded_smiles = sf.decoder(decoded_selfies) if decoded_selfies else "[decode_failed]"
        except Exception:
            decoded_smiles = "[decode_failed]"

        original_smiles = nhc_smiles[next_idx] if next_idx < len(nhc_smiles) else "N/A"

        print(f"--- BO Iteration {iteration} ---")
        print(f"  Suggested molecule index : {next_idx}")
        print(f"  EI score                 : {ei_next:.6f}")
        print(f"  GP predicted lambda_max  : {predicted_lambda:.1f} +/- {sigma_next[0]:.1f} nm")
        print(f"  Decoded SELFIES          : {decoded_selfies[:80]}{'...' if len(decoded_selfies) > 80 else ''}")
        print(f"  Decoded SMILES           : {decoded_smiles[:80]}{'...' if len(decoded_smiles) > 80 else ''}")
        print(f"  Original SMILES          : {original_smiles[:80]}{'...' if len(original_smiles) > 80 else ''}")
        print()

        bo_results.append({
            "iteration": iteration,
            "molecule_index": next_idx,
            "ei": ei_next,
            "predicted_lambda": predicted_lambda,
            "sigma": sigma_next[0],
            "decoded_selfies": decoded_selfies,
            "decoded_smiles": decoded_smiles,
            "original_smiles": original_smiles,
        })

        X_obs = np.vstack([X_obs, z_next])
        y_obs = np.append(y_obs, mu_next[0])
        selected_indices.add(next_idx)

    print(f"BO loop complete. Suggested {n_iter} new molecules.")
    return bo_results
