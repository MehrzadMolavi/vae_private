"""Headless Matplotlib output for latent-space analyses.

The cluster workflow does not assume a display server.  Figures are built directly
with Matplotlib's Agg canvas and saved to disk; this module never calls ``show()``
or changes the process-wide Matplotlib backend.
"""

import warnings
from pathlib import Path

import numpy as np

from analysis.data import _standard_smiles


def figure_path(path):
    """Validate a figure destination and create its parent directory.

    Parameters
    ----------
    path
        Destination ending in ``.png``, ``.pdf``, or ``.svg``.

    Returns
    -------
    pathlib.Path
        Expanded path ready to be passed to Matplotlib.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("Figure output must end in .png, .pdf, or .svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _figure():
    """Create an isolated 8-by-6-inch figure backed by a noninteractive canvas."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 6))
    FigureCanvasAgg(fig)
    return fig, fig.subplots()


def _mark_molecules(ax, points, dataset, smiles, labels=None):
    """Draw a red star on each requested molecule and write its optional label.

    Parameters
    ----------
    ax
        Axes that already show the projected points.
    points
        Coordinates shaped ``(n_rows, 2)``, aligned with ``dataset``.
    dataset
        Plotted :class:`analysis.data.LatentDataset`; it must contain ``smiles``.
    smiles
        One SMILES string or a list of them.  Your SMILES and the plotted rows'
        SMILES are both turned into RDKit's standard form before comparing, so
        ``"OCC"`` finds ``"CCO"``.  A SMILES that RDKit cannot read, or that is
        not among the plotted rows, is skipped with a warning.  If the molecule
        appears in several rows, every one of those rows is marked.
    labels
        Optional text for each SMILES, in the same order.  ``None`` or ``""``
        for an entry means that molecule gets a star but no text.
    """
    if isinstance(smiles, str):
        smiles = [smiles]
    if isinstance(labels, str):
        labels = [labels]
    if labels is None:
        labels = [None] * len(smiles)
    if len(labels) != len(smiles):
        raise ValueError("highlight_labels must have one entry per highlight SMILES")
    if "smiles" not in dataset.metadata:
        raise ValueError("Marking molecules requires SMILES in the latent archive; use 'analysis export'")
    from rdkit.rdBase import BlockLogs

    with BlockLogs():  # hide RDKit messages for unreadable file rows
        file_smiles = np.array([_standard_smiles(s) for s in dataset.metadata["smiles"]], dtype=object)
    for target, label in zip(smiles, labels):
        standard = _standard_smiles(target)
        if standard is None:
            warnings.warn(f"RDKit could not read this SMILES, skipped: {target}")
            continue
        rows = np.flatnonzero(file_smiles == standard)
        if not len(rows):
            warnings.warn(f"SMILES not found in the plotted rows, skipped: {target}")
            continue
        ax.scatter(
            points[rows, 0], points[rows, 1], marker="*", s=250, c="tab:red",
            edgecolors="black", linewidths=0.8, zorder=3,
        )
        if label:
            for row in rows:
                ax.annotate(
                    label, xy=points[row], xytext=(7, 7), textcoords="offset points",
                    fontsize=9, zorder=4, bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.8},
                )


def save_projection_figure(points, method, path, dataset, color_by="none", title=None, highlight_smiles=None, highlight_labels=None):
    """Render a two-dimensional latent projection.

    Parameters
    ----------
    points
        Coordinates shaped ``(n_rows, 2)``.
    method
        Projection identifier: ``"pca"``, ``"tsne"``, ``"umap"``, or ``"flodr"``.
    path
        Figure destination supported by :func:`figure_path`.
    dataset
        Selected :class:`analysis.data.LatentDataset` aligned with ``points``.
    color_by
        ``"none"`` for one series, ``"split"`` for categorical train/valid/test
        coloring, or ``"log-variance"`` for the mean posterior log variance.
    title
        Optional plot title.  A method-specific title is used by default.
    highlight_smiles
        Optional SMILES string or list of SMILES to mark with a red star.
        See :func:`_mark_molecules`.
    highlight_labels
        Optional label for each highlighted SMILES, written beside its star.

    Returns
    -------
    pathlib.Path
        Path of the saved figure.
    """
    path = figure_path(path)
    fig, ax = _figure()
    if color_by == "split":
        if "split" not in dataset.metadata:
            raise ValueError("Split coloring requires split labels; use 'analysis export' to add them")
        labels = dataset.metadata["split"]
        for label in np.unique(labels):
            selected = labels == label
            ax.scatter(points[selected, 0], points[selected, 1], s=12, alpha=0.7, label=label)
        ax.legend(title="Dataset split")
    elif color_by == "log-variance":
        if dataset.log_var is None:
            raise ValueError("Log-variance coloring requires posterior log_var; use 'analysis export'")
        scatter = ax.scatter(points[:, 0], points[:, 1], c=dataset.log_var.mean(axis=1), s=12, alpha=0.7)
        fig.colorbar(scatter, ax=ax, label="Mean posterior log variance")
    elif color_by == "none":
        ax.scatter(points[:, 0], points[:, 1], s=12, alpha=0.7)
    else:
        raise ValueError("color_by must be none, split, or log-variance")
<<<<<<< HEAD
    label = {"pca": "PC", "tsne": "t-SNE", "umap": "UMAP", 'flodr': 'FloDR'}[method]
=======
    if highlight_smiles is not None:
        _mark_molecules(ax, points, dataset, highlight_smiles, highlight_labels)
    label = {"pca": "PC", "tsne": "t-SNE", "umap": "UMAP"}[method]
>>>>>>> a8d7e39 (Add Mark Option to the Plots)
    ax.set(title=title or f"Latent space ({label})", xlabel=f"{label} 1", ylabel=f"{label} 2")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.clear()
    return path


def save_decay_figure(fractions, mean, std, path, similarity):
    """Render the mean interpolation-similarity curve and one-standard-deviation band.

    ``fractions`` locates interpolation points between endpoint latent vectors.
    ``mean`` and ``std`` are computed across valid decoded pairs at each fraction;
    the shaded region is descriptive variability, not a confidence interval.

    Returns
    -------
    pathlib.Path
        Path of the saved figure.
    """
    path = figure_path(path)
    fig, ax = _figure()
    ax.plot(fractions, mean, marker="o", markersize=3)
    ax.fill_between(fractions, np.maximum(0, mean - std), np.minimum(1, mean + std), alpha=0.2)
    label = "Morgan fingerprint Tanimoto" if similarity == "morgan" else "SELFIES token-set Jaccard"
    ax.set(xlabel="Interpolation fraction", ylabel=f"Mean {label} similarity", title="Latent interpolation decay", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.clear()
    return path
