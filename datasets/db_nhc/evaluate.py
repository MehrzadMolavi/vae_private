import os
import re
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import selfies as sf
from rdkit import Chem
from rdkit.Chem import AllChem, SDWriter, MolToSmiles, MolFromSmiles
from umap import UMAP

from config import (
    LATENT_DIM,
    KLD_ALPHA,
    UMAP_N_NEIGHBORS,
    UMAP_MIN_DIST,
    N_TANIMOTO_PAIRS,
    N_INTERP_STEPS,
    DEVICE,
    PCA_SAVE_PATH,
    TSNE_SAVE_PATH,
    UMAP_SAVE_PATH,
)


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

class DimensionalityReducer:
    """Turns latent vectors into 2-D points and plots them.

    ``run_pca``, ``run_tsne`` and ``run_umap`` each compute the 2-D points,
    draw them, save the picture and return the points. By default each picture
    goes to its path in ``config.py``.

    Parameters
    ----------
    latent : np.ndarray
        Latent vectors, shape (N, latent_dim). One row per molecule.
    smiles : list of str
        SMILES of the molecules, in the same order as ``latent``. Stored, but
        not used by the plots.
    lambda_dict : dict
        Known SMILES -> lambda_max values. Stored, but not used by the plots.
    names : list of str, optional
        Molecule names. Stored, but not used by the plots. Default is None.
    """

    # Axis-label prefix and title name for each method
    _LABELS = {
        "pca": ("PC", "PCA"),
        "tsne": ("t-SNE", "t-SNE"),
        "umap": ("UMAP", "UMAP"),
    }

    def __init__(self, latent, smiles, lambda_dict, names=None):
        self.latent = latent
        self.smiles = smiles
        self.lambda_dict = lambda_dict  # used later for colours
        self.names = names  # used later for colours

    # ---------- Part B: make 2-D points ----------
    def run_pca(self, save_path=PCA_SAVE_PATH):
        """Projects the latent vectors to 2-D with PCA and plots them.

        Parameters
        ----------
        save_path : str or None, optional
            Where to save the picture. Default is ``config.PCA_SAVE_PATH``.
            None shows the plot without saving it.

        Returns
        -------
        np.ndarray
            The 2-D points, shape (N, 2), in the same order as ``latent``.
        """
        pca = PCA(n_components=2)
        points = pca.fit_transform(self.latent)
        self._plot(points, "pca", save_path)
        return points

    def run_tsne(self, save_path=TSNE_SAVE_PATH, perplexity=5, seed=42):
        """Embeds the latent vectors in 2-D with t-SNE and plots them.

        Parameters
        ----------
        save_path : str or None, optional
            Where to save the picture. Default is ``config.TSNE_SAVE_PATH``.
            None shows the plot without saving it.
        perplexity : float, optional
            t-SNE perplexity. Default is 5. It must be below the number of
            points N, so it is lowered to N - 1 when needed.
        seed : int, optional
            Random seed. The same input and seed give the same plot. Default
            is 42.

        Returns
        -------
        np.ndarray
            The 2-D points, shape (N, 2), in the same order as ``latent``.
        """
        perplexity = min(
            perplexity, len(self.latent) - 1
        )  # must be smaller than number of points
        tsne = TSNE(
            n_components=2, perplexity=perplexity, random_state=seed, init="pca"
        )
        points = tsne.fit_transform(self.latent)
        self._plot(points, "tsne", save_path)
        return points

    def run_umap(self, save_path=UMAP_SAVE_PATH, seed=42):
        """Embeds the latent vectors in 2-D with UMAP and plots them.

        Parameters
        ----------
        save_path : str or None, optional
            Where to save the picture. Default is ``config.UMAP_SAVE_PATH``.
            None shows the plot without saving it.
        seed : int, optional
            Random seed. The same input and seed give the same plot. Default
            is 42.

        Returns
        -------
        np.ndarray
            The 2-D points, shape (N, 2), in the same order as ``latent``.

        Notes
        -----
        ``n_neighbors`` is ``config.UMAP_N_NEIGHBORS``, or N - 1 if that is
        smaller. ``min_dist`` is ``config.UMAP_MIN_DIST``.
        """
        n_neighbors = min(UMAP_N_NEIGHBORS, len(self.latent) - 1)
        umap = UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=UMAP_MIN_DIST,
            random_state=seed,
        )
        points = umap.fit_transform(self.latent)
        self._plot(points, "umap", save_path)
        return points

    # ---------- Part C: draw the points ----------
    def _plot(self, points, method, save_path):
        """Draws the 2-D points and saves the picture.

        Parameters
        ----------
        points : np.ndarray
            The 2-D points, shape (N, 2).
        method : str
            ``"pca"``, ``"tsne"`` or ``"umap"``. Sets the axis labels and title.
        save_path : str or None
            Where to save the picture. Missing folders are created. None shows
            the plot without saving it.
        """
        axis, name = self._LABELS[method]
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(points[:, 0], points[:, 1], s=5, alpha=0.5)
        ax.set_xlabel(f"{axis} 1")
        ax.set_ylabel(f"{axis} 2")
        ax.set_title(f"VAE latent space ({name})")
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

class LatentDistance:
    """Check how smoothly molecules change as we walk through the latent space."""

    def __init__(
        self, latent, selfies_list, decoder, max_seq_len, symbol_to_index, device=DEVICE
    ):
        self.latent = latent
        self.selfies_list = selfies_list
        self.decoder = decoder
        self.max_seq_len = max_seq_len
        self.symbol_to_index = symbol_to_index
        self.device = device

    # ---------- Part B: small tools ----------
    def tokens(self, selfies_str):
        if not selfies_str:
            return None
        return set(sf.split_selfies(selfies_str))

    def jaccard_similarity(self, selfies_a, selfies_b):
        tokens_a = self.tokens(selfies_a)
        tokens_b = self.tokens(selfies_b)
        if tokens_a is None or tokens_b is None:
            return np.nan
        shared = len(tokens_a & tokens_b)
        total = len(tokens_a | tokens_b)
        return shared / total

    # ---------- Part C: Tanimoto decay ----------
    def tanimoto_decay(self, n_pairs=N_TANIMOTO_PAIRS, n_steps=N_INTERP_STEPS, seed=42):
        from bo import decode_latent_to_selfies

        rng = np.random.default_rng(seed)
        all_curves = []

        for _ in range(n_pairs):
            i, j = rng.choice(len(self.selfies_list), size=2, replace=False)
            start = self.selfies_list[i]

            curve = []
            for frac in np.linspace(0, 1, n_steps):
                z = (1 - frac) * self.latent[i] + frac * self.latent[j]
                decoded = decode_latent_to_selfies(
                    z, self.decoder, self.max_seq_len, self.symbol_to_index, self.device
                )
                curve.append(self.jaccard_similarity(start, decoded))
            all_curves.append(curve)

        return np.nanmean(all_curves, axis=0)

    # ---------- Part D: plot ----------
    def plot_decay(self, mean_sim, save_path=None):
        plt.figure(figsize=(7, 4.5))
        plt.plot(mean_sim, marker="o")
        plt.xlabel("Interpolation step")
        plt.ylabel("Average Tanimoto similarity")
        plt.ylim(0, 1)
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.show()


# functoin for calculating the knn in the latent space for a given molecule
def knn_latent_space(latent_array, molecule_index, k=5):
    """Calculate the k-nearest neighbors in the latent space for a given molecule.

    Parameters
    ----------
    latent_array : np.ndarray
        The latent space representation of all molecules.
    molecule_index : int
        The index of the molecule for which to find the nearest neighbors.
    k : int, optional
        The number of nearest neighbors to return (default is 5).

    Returns
    -------
    distances : np.ndarray
        The distances to the k-nearest neighbors.
    indices : np.ndarray
        The indices of the k-nearest neighbors in the latent_array.
    """
    if molecule_index < 0 or molecule_index >= len(latent_array):
        raise ValueError("molecule_index is out of bounds.")

    # Calculate distances from the specified molecule to all others
    target_vector = latent_array[molecule_index]
    distances = np.linalg.norm(latent_array - target_vector, axis=1)

    # Get the indices of the k-nearest neighbors (excluding the molecule itself)
    neighbor_indices = np.argsort(distances)[1:k+1]
    neighbor_distances = distances[neighbor_indices]

    return neighbor_distances, neighbor_indices
