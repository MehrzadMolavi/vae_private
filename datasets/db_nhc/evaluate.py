import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from scipy.stats import gaussian_kde
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, SDWriter, MolToSmiles, MolFromSmiles

from config import LATENT_DIM, KLD_ALPHA, PCA_SAVE_PATH, TSNE_SAVE_PATH


def canonical(smi):
    mol = MolFromSmiles(smi)
    return MolToSmiles(mol) if mol else smi


# Training curve

def plot_training_curve(history, title=None, save_path=None):
    """Plot the training curve as two SEPARATE figures:
      1. ELBO loss   (per epoch)
      2. Reconstruction quality, train + valid  (per reporting step)

    ``history`` is the dict returned by ``train.train`` with keys
    ``epoch``, ``loss``, ``report_epoch``, ``train_quality``,
    ``valid_quality``.

    Both figures use the same title, a black y-axis, and no legend.
    If ``save_path`` is given, the two figures are saved next to it with
    ``_loss`` and ``_recon`` suffixes
    (e.g. ``foo.png`` -> ``foo_loss.png`` and ``foo_recon.png``).
    """
    if title is None:
        title = (
            f"Training Curve For the VAE, "
            f"Latent Space Dimension = {LATENT_DIM}, KLD = {KLD_ALPHA}"
        )

    loss_path = recon_path = None
    if save_path:
        base, ext = os.path.splitext(save_path)
        loss_path = f"{base}_loss{ext}"
        recon_path = f"{base}_recon{ext}"

    # --- Figure 1: ELBO loss ---
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(history["epoch"], history["loss"], color="tab:blue")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("ELBO loss", color="black")
    ax1.tick_params(axis="y", labelcolor="black")
    ax1.set_title(title)
    plt.tight_layout()
    if loss_path:
        plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.show()

    # --- Figure 2: reconstruction quality (train + valid) ---
    if history.get("report_epoch"):
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(history["report_epoch"], history["train_quality"],
                 color="tab:green", marker="o", ms=3, label="train recon %")
        ax2.plot(history["report_epoch"], history["valid_quality"],
                 color="tab:red", marker="s", ms=3, label="valid recon %")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Reconstruction quality (%)", color="black")
        ax2.tick_params(axis="y", labelcolor="black")
        ax2.set_ylim(0, 100)
        ax2.set_title(title)
        ax2.legend(loc="upper right")
        plt.tight_layout()
        if recon_path:
            plt.savefig(recon_path, dpi=300, bbox_inches="tight")
        plt.show()


# Latent space visualizations

def plot_pca_latent(
    latent_array,
    labels=None,
    title=f"NHC VAE — latent space (PCA) - Latent Dim: {LATENT_DIM} - KLD: {KLD_ALPHA}",
    save_path=PCA_SAVE_PATH,
):
    """2-D PCA scatter of latent mu vectors."""
    n_components = min(2, latent_array.shape[0], latent_array.shape[1])
    pca = PCA(n_components=n_components)
    latent_2d = pca.fit_transform(latent_array)

    plt.figure(figsize=(6, 5))
    plt.scatter(
        latent_2d[:, 0],
        latent_2d[:, 1] if n_components > 1 else [0] * len(latent_2d),
        alpha=0.8, s=80, cmap="tab10",
    )
    if labels:
        for idx, label in enumerate(labels):
            plt.annotate(
                label,
                (latent_2d[idx, 0], latent_2d[idx, 1] if n_components > 1 else 0),
                fontsize=8, ha="right",
            )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return latent_2d


def plot_tsne_latent(
    latent_array,
    nhc_smiles,
    lambda_dict,
    title=f"NHC VAE — latent space (t-SNE) - Latent Dim: {LATENT_DIM} - KLD: {KLD_ALPHA}",
    save_path=TSNE_SAVE_PATH,
):
    """t-SNE visualization with density contours and GP-predicted lambda_max colouring."""
    nhc_smiles_canonical = [canonical(s) for s in nhc_smiles]
    lambda_lookup = {canonical(smi): lmax for smi, lmax in lambda_dict.items()}
    has_lambda = [canonical(smi) in lambda_lookup for smi in nhc_smiles]
    lambda_vals = [lambda_lookup.get(canonical(smi), None) for smi in nhc_smiles]

    perplexity = min(5, len(latent_array) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca")
    latent_tsne = tsne.fit_transform(latent_array)

    X_known = np.array([latent_array[i] for i in range(len(nhc_smiles)) if has_lambda[i]])
    y_known = np.array([lv for lv in lambda_vals if lv is not None], dtype=float)
    if len(X_known) >= 2:
        gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1e-3),
            normalize_y=True, n_restarts_optimizer=5,
        )
        gp.fit(X_known, y_known)
        predicted_lambda_all, _ = gp.predict(latent_array, return_std=True)
    else:
        predicted_lambda_all = np.zeros(len(nhc_smiles))

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor("#f9f9f9")

    kde = gaussian_kde(latent_tsne.T, bw_method=0.3)
    x_min, x_max = latent_tsne[:, 0].min() - 5, latent_tsne[:, 0].max() + 5
    y_min, y_max = latent_tsne[:, 1].min() - 5, latent_tsne[:, 1].max() + 5
    xx, yy = np.mgrid[x_min:x_max:200j, y_min:y_max:200j]
    density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, density, levels=10, cmap="Blues", alpha=0.35, zorder=0)
    ax.contour(xx, yy, density, levels=10, colors="steelblue", linewidths=0.5, alpha=0.6, zorder=1)

    norm = Normalize(vmin=predicted_lambda_all.min(), vmax=predicted_lambda_all.max())
    sc = ax.scatter(
        latent_tsne[:, 0], latent_tsne[:, 1],
        c=predicted_lambda_all, cmap="RdYlGn", norm=norm,
        s=90, alpha=0.85, edgecolors="grey", linewidths=0.3, zorder=2,
    )
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("GP-predicted lambda_max (nm)", fontsize=10)

    hi_x = [latent_tsne[i, 0] for i in range(len(latent_tsne)) if has_lambda[i]]
    hi_y = [latent_tsne[i, 1] for i in range(len(latent_tsne)) if has_lambda[i]]
    hi_lv = [lambda_vals[i] for i in range(len(latent_tsne)) if has_lambda[i]]
    ax.scatter(hi_x, hi_y, c="crimson", s=200, marker="*", zorder=4,
               edgecolors="black", linewidths=0.8, label="known lambda_max")
    for x, y, lv in zip(hi_x, hi_y, hi_lv):
        txt = ax.annotate(
            f"lambda_max = {lv} nm", xy=(x, y), xytext=(10, 10), textcoords="offset points",
            fontsize=10, color="crimson", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8, ec="crimson"),
        )
        txt.set_path_effects([pe.withStroke(linewidth=2, foreground="white")])

    ax.set_xlabel("t-SNE dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE dimension 2", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return latent_tsne


def plot_bo_results(latent_array, bo_results, known_indices, y_train, save_path=None):
    """PCA scatter showing all molecules, known lambda_max, and BO-suggested candidates."""
    n_components = min(2, latent_array.shape[0], latent_array.shape[1])
    pca_bo = PCA(n_components=n_components)
    latent_2d_all = pca_bo.fit_transform(latent_array)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        latent_2d_all[:, 0],
        latent_2d_all[:, 1] if n_components > 1 else [0] * len(latent_2d_all),
        c="lightgrey", s=60, zorder=1, label="All molecules",
    )

    known_2d = latent_2d_all[known_indices]
    sc = ax.scatter(
        known_2d[:, 0],
        known_2d[:, 1] if n_components > 1 else [0] * len(known_2d),
        c=y_train, cmap="RdYlGn", s=150, zorder=3,
        edgecolors="black", linewidths=1.5, label="Known lambda_max",
    )
    plt.colorbar(sc, ax=ax, label="lambda_max (nm)")
    for i, idx in enumerate(known_indices):
        ax.annotate(
            f"lambda={y_train[i]}nm",
            (latent_2d_all[idx, 0], latent_2d_all[idx, 1] if n_components > 1 else 0),
            fontsize=8, xytext=(6, 6), textcoords="offset points",
        )

    for r in bo_results:
        idx = r["molecule_index"]
        ax.scatter(
            latent_2d_all[idx, 0],
            latent_2d_all[idx, 1] if n_components > 1 else 0,
            marker="*", s=300, color="orange", zorder=4,
            edgecolors="black", linewidths=0.8,
        )
        ax.annotate(
            f"BO iter {r['iteration']}\n~{r['predicted_lambda']:.0f}nm",
            (latent_2d_all[idx, 0], latent_2d_all[idx, 1] if n_components > 1 else 0),
            fontsize=7, xytext=(6, -14), textcoords="offset points", color="darkorange",
        )

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgrey", markersize=10, label="All molecules"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="green", markeredgecolor="black", markersize=10, label="Known lambda_max"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="orange", markeredgecolor="black", markersize=14, label="BO suggested"),
    ]
    ax.legend(handles=legend_elements, loc="best", fontsize=8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("VAE Latent Space — BO Suggestions for High lambda_max")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return latent_2d_all


def bo_results_table(bo_results):
    """Return a pandas DataFrame summarizing BO iteration results."""
    return pd.DataFrame(bo_results)[
        ["iteration", "molecule_index", "predicted_lambda", "sigma", "ei", "decoded_smiles"]
    ].rename(columns={
        "predicted_lambda": "pred lambda_max (nm)",
        "sigma": "uncertainty (sigma)",
        "ei": "EI score",
        "decoded_smiles": "Decoded SMILES",
    })


# SDF export utilities

def save_single_sdf(smi, name, fragment_type, index, out_dir):
    """Write a single-molecule SDF file for one fragment."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        print(f"  [SKIP] invalid SMILES — {fragment_type} [{index}] {name}")
        return False

    AllChem.Compute2DCoords(mol)
    mol.SetProp("_Name", name)
    mol.SetProp("Fragment_Type", fragment_type)
    mol.SetIntProp("Fragment_Index", index)
    mol.SetProp("SMILES", smi)

    safe_name = name.replace(" ", "_").replace("/", "-").replace("\\", "-")
    os.makedirs(out_dir, exist_ok=True)
    sdf_path = os.path.join(out_dir, f"{fragment_type}_{index:02d}_{safe_name}.sdf")
    with SDWriter(sdf_path) as writer:
        writer.write(mol)
    print(f"  {sdf_path}")
    return True
