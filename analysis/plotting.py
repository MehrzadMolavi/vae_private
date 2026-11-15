"""Headless Matplotlib output for latent-space analyses.

The cluster workflow does not assume a display server.  Figures are built directly
with Matplotlib's Agg canvas and saved to disk; this module never calls ``show()``
or changes the process-wide Matplotlib backend.
"""

from pathlib import Path

import numpy as np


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


def save_projection_figure(points, method, path, dataset, color_by="none", title=None):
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
    label = {"pca": "PC", "tsne": "t-SNE", "umap": "UMAP", 'flodr': 'FloDR'}[method]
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
