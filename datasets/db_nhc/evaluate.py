import os
import re
import warnings
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from scipy.stats import gaussian_kde
import pandas as pd
import selfies as sf
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, SDWriter, MolToSmiles, MolFromSmiles
from umap import UMAP

from config import (
    LATENT_DIM,
    KLD_ALPHA,
    UMAP_N_NEIGHBORS,
    UMAP_MIN_DIST,
    UMAP_N_CLUSTERS,
    N_TANIMOTO_PAIRS,
    N_INTERP_STEPS,
    TANIMOTO_FP_RADIUS,
    TANIMOTO_FP_BITS,
    DEVICE,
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

def plot_pca_latent(latent_array, labels=None, title="NHC VAE — latent space (PCA)", save_path=None):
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


_SEGMENT_PREFIX = {"wingtip": "W", "backbone": "B", "linker": "L"}


def _norm_fragment(name):
    """Normalise a fragment name to the same short token used inside molecule names."""
    return re.sub(r"[^a-zA-Z0-9]", "", name)[:10]


def segment_fragments(name, segment):
    """Return the list of fragment short-tokens of `segment` present in a molecule name.

    `segment` is one of "wingtip", "backbone", "linker". Molecule names encode
    fragments as an indexed token followed by its short name, e.g.
    "...W0_isopropyl...B0_dihydroimi...L0_ophenylene...W1_benzyl". The index
    tokens (W0, B0, L0) are matched and the following token is the fragment name.
    """
    prefix = _SEGMENT_PREFIX.get(segment)
    if prefix is None or not name:
        return []
    tokens = name.split("_")
    return [
        tokens[i + 1]
        for i, tok in enumerate(tokens[:-1])
        if re.fullmatch(prefix + r"\d+", tok) and tokens[i + 1]
    ]


def segment_combination_label(name, segment):
    """Sorted '+'-joined label of a molecule's fragments for a segment.

    Multiple fragments are sorted and joined, e.g. "benzyl + isopropyl", so
    symmetric and asymmetric ligands fall into distinct groups.
    """
    if _SEGMENT_PREFIX.get(segment) is None or not name:
        return "unknown"
    frags = segment_fragments(name, segment)
    return " + ".join(sorted(frags)) if frags else "none"


def matches_highlight(name, highlight_segments):
    """True if `name` satisfies every non-empty segment constraint (AND across segments).

    `highlight_segments` maps a segment ("wingtip"/"backbone"/"linker") to a list
    of wanted fragment names. A segment matches only when the ligand has at least
    one fragment of that segment AND *all* of its fragments are in the wanted list
    (so an asymmetric benzyl+isopropyl ligand does NOT match wingtips=["benzyl"]).
    Across segments the match is AND (every constrained segment must match).
    """
    for segment, wanted in highlight_segments.items():
        if not wanted:
            continue
        wanted_norm = {_norm_fragment(w) for w in wanted}
        frags = set(segment_fragments(name, segment))
        if not frags or not frags <= wanted_norm:
            return False
    return True


def highlight_group_label(name, highlight_segments):
    """Label a matched molecule by its fragment combination across constrained segments."""
    parts = [
        segment_combination_label(name, segment)
        for segment in ("wingtip", "backbone", "linker")
        if highlight_segments.get(segment)
    ]
    return " | ".join(parts)


def plot_tsne_latent(
    latent_array,
    nhc_smiles,
    lambda_dict,
    title="VAE latent space (t-SNE)",
    save_path=None,
    names=None,
    color_by_segment=None,
    highlight_segments=None,
    show_known=True,
):
    """t-SNE visualization with density contours and GP-predicted lambda_max colouring.

    Point colouring (in priority order):
      * highlight_segments -- dict of {segment: [fragment names]}. Ligands that
        satisfy every non-empty constraint are coloured per matched combination;
        all others are greyed out.
      * color_by_segment   -- colour every point by one segment's combination.
      * otherwise          -- GP-predicted lambda_max colourbar.
    """
    nhc_smiles_canonical = [canonical(s) for s in nhc_smiles]
    lambda_lookup = {canonical(smi): lmax for smi, lmax in lambda_dict.items()}
    has_lambda = [canonical(smi) in lambda_lookup for smi in nhc_smiles]
    lambda_vals = [lambda_lookup.get(canonical(smi), None) for smi in nhc_smiles]

    n_samples = len(latent_array)
    if n_samples < 3:
        print(f"t-SNE skipped: need at least 3 latent points, got {n_samples}.")
        return None
    # perplexity must satisfy 0 < perplexity < n_samples
    perplexity = max(1.0, min(5.0, n_samples - 1))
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

    highlight_active = bool(highlight_segments) and any(highlight_segments.values())

    def _name(i):
        return names[i] if names is not None and i < len(names) else ""

    if highlight_active and names is not None:
        # Highlight only ligands matching the specified segments; grey out the rest.
        matched = [
            i
            for i in range(len(latent_tsne))
            if matches_highlight(_name(i), highlight_segments)
        ]
        matched_set = set(matched)
        bg = [i for i in range(len(latent_tsne)) if i not in matched_set]
        if bg:
            ax.scatter(
                latent_tsne[bg, 0],
                latent_tsne[bg, 1],
                color="lightgrey",
                s=55,
                alpha=0.5,
                edgecolors="none",
                zorder=2,
                label="other",
            )
        group = {
            i: highlight_group_label(_name(i), highlight_segments) for i in matched
        }
        unique_labels = sorted(set(group.values()))
        cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
        color_map = {lab: cmap(i % cmap.N) for i, lab in enumerate(unique_labels)}
        for lab in unique_labels:
            idx = [i for i in matched if group[i] == lab]
            ax.scatter(
                latent_tsne[idx, 0],
                latent_tsne[idx, 1],
                color=color_map[lab],
                s=120,
                alpha=0.95,
                edgecolors="black",
                linewidths=0.5,
                zorder=3,
                label=lab,
            )
        print(
            f"Highlight: {len(matched)} of {len(latent_tsne)} ligands matched the specified segments."
        )
    elif color_by_segment and names is not None:
        # Categorical colouring: one colour per unique segment combination.
        labels = [
            segment_combination_label(_name(i), color_by_segment)
            for i in range(len(latent_tsne))
        ]
        unique_labels = sorted(set(labels))
        cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
        color_map = {lab: cmap(i % cmap.N) for i, lab in enumerate(unique_labels)}
        for lab in unique_labels:
            idx = [i for i, l in enumerate(labels) if l == lab]
            ax.scatter(
                latent_tsne[idx, 0],
                latent_tsne[idx, 1],
                color=color_map[lab],
                s=90,
                alpha=0.85,
                edgecolors="grey",
                linewidths=0.3,
                zorder=2,
                label=lab,
            )
    else:
        norm = Normalize(
            vmin=predicted_lambda_all.min(), vmax=predicted_lambda_all.max()
        )
        sc = ax.scatter(
            latent_tsne[:, 0],
            latent_tsne[:, 1],
            c=predicted_lambda_all,
            cmap="RdYlGn",
            norm=norm,
            s=90,
            alpha=0.85,
            edgecolors="grey",
            linewidths=0.3,
            zorder=2,
        )
        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("GP-predicted lambda_max (nm)", fontsize=10)

    if show_known:
        hi_x = [latent_tsne[i, 0] for i in range(len(latent_tsne)) if has_lambda[i]]
        hi_y = [latent_tsne[i, 1] for i in range(len(latent_tsne)) if has_lambda[i]]
        hi_lv = [lambda_vals[i] for i in range(len(latent_tsne)) if has_lambda[i]]
        ax.scatter(
            hi_x,
            hi_y,
            c="crimson",
            s=200,
            marker="*",
            zorder=4,
            edgecolors="black",
            linewidths=0.8,
            label="known lambda_max",
        )
        for x, y, lv in zip(hi_x, hi_y, hi_lv):
            txt = ax.annotate(
                f"lambda_max = {lv} nm",
                xy=(x, y),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=10,
                color="crimson",
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.25", fc="white", alpha=0.8, ec="crimson"
                ),
            )
            txt.set_path_effects([pe.withStroke(linewidth=2, foreground="white")])

    ax.set_xlabel("t-SNE dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE dimension 2", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return latent_tsne


def cluster_hue_colors(points, n_clusters):
    """Cluster 2-D `points` with KMeans and assign each cluster a colour from a
    continuous hue wheel, ordered by angle around the overall centroid so that
    spatially neighbouring clusters get similar colours.

    Returns (point_labels, color_map) where `point_labels[i]` is the cluster
    index of `points[i]` and `color_map[cluster_idx]` is its RGBA colour.
    """
    n_clusters = max(1, min(n_clusters, len(points)))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    point_labels = kmeans.fit_predict(points)
    centroids = kmeans.cluster_centers_

    overall_center = points.mean(axis=0)
    angles = np.arctan2(
        centroids[:, 1] - overall_center[1], centroids[:, 0] - overall_center[0]
    )
    order = np.argsort(angles)

    cmap = plt.get_cmap("hsv")
    color_map = {
        cluster_idx: cmap(rank / n_clusters)
        for rank, cluster_idx in enumerate(order)
    }
    return point_labels, color_map


def plot_umap_latent(
    latent_array,
    nhc_smiles,
    lambda_dict,
    title="VAE latent space (UMAP)",
    save_path=None,
    names=None,
    color_by_segment=None,
    highlight_segments=None,
    show_known=True,
    color_by_cluster=False,
    n_clusters=UMAP_N_CLUSTERS,
):
    """UMAP visualization with density contours and GP-predicted lambda_max colouring.

    Same behaviour and point colouring as ``plot_tsne_latent``, but uses UMAP
    instead of t-SNE for the 2-D projection. n_neighbors and min_dist come
    from ``config.UMAP_N_NEIGHBORS`` / ``config.UMAP_MIN_DIST``.

    When ``color_by_cluster`` is True (and no highlight/segment colouring is
    active), points are grouped into ``n_clusters`` KMeans clusters on the UMAP
    embedding and coloured with a smooth hue wheel ordered by spatial position,
    via :func:`cluster_hue_colors`.
    """
    nhc_smiles_canonical = [canonical(s) for s in nhc_smiles]
    lambda_lookup = {canonical(smi): lmax for smi, lmax in lambda_dict.items()}
    has_lambda = [canonical(smi) in lambda_lookup for smi in nhc_smiles]
    lambda_vals = [lambda_lookup.get(canonical(smi), None) for smi in nhc_smiles]

    n_samples = len(latent_array)
    if n_samples < 3:
        print(f"UMAP skipped: need at least 3 latent points, got {n_samples}.")
        return None
    # n_neighbors must satisfy 1 < n_neighbors < n_samples
    n_neighbors = max(2, min(UMAP_N_NEIGHBORS, n_samples - 1))
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=UMAP_MIN_DIST,
        random_state=42,
    )
    latent_umap = reducer.fit_transform(latent_array)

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

    kde = gaussian_kde(latent_umap.T, bw_method=0.3)
    x_min, x_max = latent_umap[:, 0].min() - 5, latent_umap[:, 0].max() + 5
    y_min, y_max = latent_umap[:, 1].min() - 5, latent_umap[:, 1].max() + 5
    xx, yy = np.mgrid[x_min:x_max:200j, y_min:y_max:200j]
    density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, density, levels=10, cmap="Blues", alpha=0.35, zorder=0)
    ax.contour(xx, yy, density, levels=10, colors="steelblue", linewidths=0.5, alpha=0.6, zorder=1)

    highlight_active = bool(highlight_segments) and any(highlight_segments.values())

    def _name(i):
        return names[i] if names is not None and i < len(names) else ""

    if highlight_active and names is not None:
        # Highlight only ligands matching the specified segments; grey out the rest.
        matched = [
            i
            for i in range(len(latent_umap))
            if matches_highlight(_name(i), highlight_segments)
        ]
        matched_set = set(matched)
        bg = [i for i in range(len(latent_umap)) if i not in matched_set]
        if bg:
            ax.scatter(
                latent_umap[bg, 0],
                latent_umap[bg, 1],
                color="lightgrey",
                s=55,
                alpha=0.5,
                edgecolors="none",
                zorder=2,
                label="other",
            )
        group = {
            i: highlight_group_label(_name(i), highlight_segments) for i in matched
        }
        unique_labels = sorted(set(group.values()))
        cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
        color_map = {lab: cmap(i % cmap.N) for i, lab in enumerate(unique_labels)}
        for lab in unique_labels:
            idx = [i for i in matched if group[i] == lab]
            ax.scatter(
                latent_umap[idx, 0],
                latent_umap[idx, 1],
                color=color_map[lab],
                s=120,
                alpha=0.95,
                edgecolors="black",
                linewidths=0.5,
                zorder=3,
                label=lab,
            )
        print(
            f"Highlight: {len(matched)} of {len(latent_umap)} ligands matched the specified segments."
        )
    elif color_by_segment and names is not None:
        # Categorical colouring: one colour per unique segment combination.
        labels = [
            segment_combination_label(_name(i), color_by_segment)
            for i in range(len(latent_umap))
        ]
        unique_labels = sorted(set(labels))
        cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
        color_map = {lab: cmap(i % cmap.N) for i, lab in enumerate(unique_labels)}
        for lab in unique_labels:
            idx = [i for i, l in enumerate(labels) if l == lab]
            ax.scatter(
                latent_umap[idx, 0],
                latent_umap[idx, 1],
                color=color_map[lab],
                s=90,
                alpha=0.85,
                edgecolors="grey",
                linewidths=0.3,
                zorder=2,
                label=lab,
            )
    elif color_by_cluster:
        # Smooth cluster colouring: KMeans clusters coloured by a hue wheel
        # ordered by spatial position, so neighbouring clusters look similar.
        point_clusters, cluster_colors = cluster_hue_colors(latent_umap, n_clusters)
        for cluster_idx in sorted(set(point_clusters)):
            idx = [i for i, c in enumerate(point_clusters) if c == cluster_idx]
            ax.scatter(
                latent_umap[idx, 0],
                latent_umap[idx, 1],
                color=cluster_colors[cluster_idx],
                s=90,
                alpha=0.85,
                edgecolors="grey",
                linewidths=0.3,
                zorder=2,
                label=f"cluster {cluster_idx}",
            )
    else:
        norm = Normalize(
            vmin=predicted_lambda_all.min(), vmax=predicted_lambda_all.max()
        )
        sc = ax.scatter(
            latent_umap[:, 0],
            latent_umap[:, 1],
            c=predicted_lambda_all,
            cmap="RdYlGn",
            norm=norm,
            s=90,
            alpha=0.85,
            edgecolors="grey",
            linewidths=0.3,
            zorder=2,
        )
        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("GP-predicted lambda_max (nm)", fontsize=10)

    if show_known:
        hi_x = [latent_umap[i, 0] for i in range(len(latent_umap)) if has_lambda[i]]
        hi_y = [latent_umap[i, 1] for i in range(len(latent_umap)) if has_lambda[i]]
        hi_lv = [lambda_vals[i] for i in range(len(latent_umap)) if has_lambda[i]]
        ax.scatter(
            hi_x,
            hi_y,
            c="crimson",
            s=200,
            marker="*",
            zorder=4,
            edgecolors="black",
            linewidths=0.8,
            label="known lambda_max",
        )
        for x, y, lv in zip(hi_x, hi_y, hi_lv):
            txt = ax.annotate(
                f"lambda_max = {lv} nm",
                xy=(x, y),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=10,
                color="crimson",
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.25", fc="white", alpha=0.8, ec="crimson"
                ),
            )
            txt.set_path_effects([pe.withStroke(linewidth=2, foreground="white")])

    ax.set_xlabel("UMAP dimension 1", fontsize=12)
    ax.set_ylabel("UMAP dimension 2", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return latent_umap


def _morgan_fp(smi, radius=TANIMOTO_FP_RADIUS, n_bits=TANIMOTO_FP_BITS):
    """Morgan (ECFP) bit-vector fingerprint for a SMILES, or None if invalid."""
    mol = MolFromSmiles(smi) if smi else None
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def compute_tanimoto_decay(
    all_latent_mu,
    nhc_smiles,
    decoder,
    max_seq_len,
    symbol_to_index,
    pair_indices=None,
    n_pairs=N_TANIMOTO_PAIRS,
    n_steps=N_INTERP_STEPS,
    fp_radius=TANIMOTO_FP_RADIUS,
    fp_bits=TANIMOTO_FP_BITS,
    device=DEVICE,
    seed=42,
):
    """Compute (without plotting) the average Tanimoto-decay curve.

    For each of ``n_pairs`` random molecule pairs (A, B) drawn from
    ``pair_indices`` (the validation molecules by default), the straight line
    from ``mu_A`` to ``mu_B`` is sampled at ``n_steps`` points. Each point is
    decoded back to a molecule and its Morgan-fingerprint Tanimoto similarity to
    the ORIGINAL start molecule A is recorded. The returned curve is the mean
    over all pairs.

    Step 0 (mu_A) reflects how well the model reconstructs A, and the curve
    decays toward the random-pair baseline as the walk approaches B. A gradual
    decay indicates a smooth, well-organised latent space; an immediate drop
    indicates a poorly structured one.

    ``decode_latent_to_selfies`` is imported lazily from ``bo`` to avoid a
    circular import at module load.

    Returns
    -------
    mean_sim : (n_steps,) array — average Tanimoto similarity per interpolation
               step, or None if no valid pairs could be decoded.
    """
    from bo import decode_latent_to_selfies

    rng = np.random.default_rng(seed)
    pool = (
        list(pair_indices) if pair_indices is not None else list(range(len(nhc_smiles)))
    )
    if len(pool) < 2:
        # Too few validation molecules to pair (e.g. tiny datasets) -> fall back
        # to all molecules so a curve is still produced.
        if pair_indices is not None and len(nhc_smiles) >= 2:
            print(
                f"Tanimoto decay: only {len(pool)} validation molecule(s); "
                f"falling back to all {len(nhc_smiles)} molecules for pairing."
            )
            pool = list(range(len(nhc_smiles)))
        else:
            print("Tanimoto decay skipped: need at least 2 molecules to interpolate.")
            return None

    fractions = np.linspace(0.0, 1.0, n_steps)
    sims = np.full((n_pairs, n_steps), np.nan)

    n_done = 0
    attempts = 0
    max_attempts = n_pairs * 20  # guard against a dataset full of invalid SMILES
    while n_done < n_pairs and attempts < max_attempts:
        attempts += 1
        i, j = (int(x) for x in rng.choice(pool, size=2, replace=False))
        fp_start = _morgan_fp(nhc_smiles[i], fp_radius, fp_bits)
        if fp_start is None:
            continue  # start molecule must be valid to compare against

        mu_a = np.asarray(all_latent_mu[i], dtype=float)
        mu_b = np.asarray(all_latent_mu[j], dtype=float)
        row = np.full(n_steps, np.nan)
        for s, frac in enumerate(fractions):
            z = (1.0 - frac) * mu_a + frac * mu_b
            selfies_str = decode_latent_to_selfies(
                z, decoder, max_seq_len, symbol_to_index, device
            )
            try:
                smi = sf.decoder(selfies_str) if selfies_str else None
            except Exception:
                smi = None
            fp = _morgan_fp(smi, fp_radius, fp_bits)
            if fp is not None:
                row[s] = DataStructs.TanimotoSimilarity(fp_start, fp)
        sims[n_done] = row
        n_done += 1

    if n_done == 0:
        print("Tanimoto decay skipped: no valid molecule pairs could be decoded.")
        return None

    # A step where every pair failed to decode a valid molecule becomes NaN
    # (plotted as a gap); suppress numpy's "empty slice" warning for that case.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_sim = np.nanmean(sims[:n_done], axis=0)
    print(f"Tanimoto decay averaged over {n_done} interpolation pairs.")
    return mean_sim


def plot_tanimoto_decay(
    all_latent_mu,
    nhc_smiles,
    decoder,
    max_seq_len,
    symbol_to_index,
    pair_indices=None,
    n_pairs=N_TANIMOTO_PAIRS,
    n_steps=N_INTERP_STEPS,
    fp_radius=TANIMOTO_FP_RADIUS,
    fp_bits=TANIMOTO_FP_BITS,
    device=DEVICE,
    seed=42,
    latent_dim=LATENT_DIM,
    title="Tanimoto Decay in the Latent Space",
    save_path=None,
    y_range=(0.0, 1.0),
):
    """Single-model Tanimoto-decay curve (one latent dimension).

    Computes the curve via :func:`compute_tanimoto_decay` and plots it. The
    y-axis is fixed to ``y_range`` (default 0-1). Returns the ``mean_sim`` array
    (or None if no valid pairs could be decoded).
    """
    mean_sim = compute_tanimoto_decay(
        all_latent_mu, nhc_smiles, decoder, max_seq_len, symbol_to_index,
        pair_indices=pair_indices, n_pairs=n_pairs, n_steps=n_steps,
        fp_radius=fp_radius, fp_bits=fp_bits, device=device, seed=seed,
    )
    if mean_sim is None:
        return None

    plt.figure(figsize=(7, 4.5))
    plt.plot(
        np.arange(len(mean_sim)),
        mean_sim,
        marker="o",
        color="tab:red",
        label=f"dim {latent_dim}",
    )
    plt.xlabel("Interpolation step")
    plt.ylabel("Average Tanimoto similarity")
    plt.title(title)
    plt.grid(True, alpha=0.4)
    plt.legend()
    if y_range is not None:
        plt.ylim(*y_range)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return mean_sim


def plot_tanimoto_decay_multi(
    curves,
    title="Tanimoto Decay in the Latent Space",
    save_path=None,
    y_range=(0.0, 1.0),
):
    """Overlay several latent dimensions' Tanimoto-decay curves on one plot.

    Parameters
    ----------
    curves : mapping or iterable of (latent_dim, mean_sim) pairs. ``mean_sim``
        is the per-step curve from :func:`compute_tanimoto_decay`; None entries
        (dimensions that produced no valid curve) are skipped.
    title : figure title.
    save_path : optional image path; parent directories are created. The figure is
        always shown as well.
    y_range : (low, high) limits for the y-axis, fixed to 0-1 by default; None
        leaves the axis automatic.

    Curves are drawn sorted by latent dimension with distinct colours and a
    "latent dim" legend, matching the axes of the single-model plot.
    """
    items = sorted(
        ((int(dim), mean_sim) for dim, mean_sim in dict(curves).items()
         if mean_sim is not None),
        key=lambda kv: kv[0],
    )
    if not items:
        print("Tanimoto sweep plot skipped: no curves to plot.")
        return

    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(7, 4.5))
    for k, (dim, mean_sim) in enumerate(items):
        plt.plot(
            np.arange(len(mean_sim)),
            mean_sim,
            marker="o",
            color=cmap(k % 10),
            label=f"dim {dim}",
        )
    plt.xlabel("Interpolation step")
    plt.ylabel("Average Tanimoto similarity")
    plt.title(title)
    plt.grid(True, alpha=0.4)
    plt.legend(title="latent dim")
    if y_range is not None:
        plt.ylim(*y_range)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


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
