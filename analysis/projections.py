"""PCA, t-SNE, and UMAP projections with reproducible numeric sidecars.

Each operation writes both a figure and an NPZ file.  The NPZ output contains the
two-dimensional coordinates, effective algorithm parameters, and the source row
metadata needed to trace every point back to the representation archive.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analysis.data import LatentDataset, _matrix
from analysis.plotting import figure_path, save_projection_figure


@dataclass(frozen=True)
class ProjectionResult:
    """Paths and coordinates produced by a projection.

    Attributes
    ----------
    coordinates
        Matrix shaped ``(n_selected_rows, 2)``.
    figure_path
        Saved PNG, PDF, or SVG path.
    data_path
        Saved NPZ path containing coordinates and provenance.
    """

    coordinates: np.ndarray
    figure_path: Path
    data_path: Path


def _seed(seed):
    """Validate a seed accepted by NumPy and projection libraries."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")


class DimensionalityReducer:
    """Project a validated latent dataset into two dimensions.

    Parameters
    ----------
    dataset
        Selected latent rows to project.  All result coordinates and metadata keep
        this dataset's row order.
    """

    def __init__(self, dataset: LatentDataset):
        """Validate and retain the latent matrix used by all projection methods."""
        _matrix(dataset.embeddings, "embeddings")
        self.dataset = dataset

    def run_pca(self, save_path, *, color_by="none", title=None):
        """Run deterministic principal-component analysis.

        The first two principal components are saved.  A one-dimensional latent
        space is represented with a zero-valued second plotting coordinate.

        Returns
        -------
        ProjectionResult
            Coordinates, figure path, and NPZ sidecar path.  The sidecar also
            includes the explained-variance ratios.
        """
        from cuml.decomposition import PCA

        if len(self.dataset.embeddings) < 2:
            raise ValueError("PCA requires at least two latent rows")
        reducer = PCA(n_components=min(2, *self.dataset.embeddings.shape))
        points = reducer.fit_transform(self.dataset.embeddings)
        if hasattr(points, "get"):
            points = points.get()
        if points.shape[1] == 1:
            points = np.column_stack((points[:, 0], np.zeros(len(points))))
        return self._save(points, "pca", save_path, color_by, title, {
            "explained_variance_ratio": np.nan_to_num(reducer.explained_variance_ratio_),
        })

    def run_tsne(self, save_path, *, perplexity=5.0, seed=42, color_by="none", title=None):
        """Run seeded t-distributed stochastic neighbor embedding.

        Parameters
        ----------
        save_path
            Figure destination.
        perplexity
            Positive neighborhood-size parameter.  It is capped at ``n_rows - 1``
            for small selections and the effective value is saved.
        seed
            Seed controlling the stochastic optimization.
        color_by, title
            Plot styling forwarded to :func:`save_projection_figure`.

        Returns
        -------
        ProjectionResult
            Figure and row-aligned numeric results.
        """
        from cuml.manifold import TSNE

        _seed(seed)
        if len(self.dataset.embeddings) < 3:
            raise ValueError("t-SNE requires at least three latent rows")
        if not np.isfinite(perplexity) or perplexity <= 0:
            raise ValueError("perplexity must be finite and positive")
        perplexity = min(float(perplexity), len(self.dataset.embeddings) - 1)
        points = TSNE(
            n_components=2, perplexity=perplexity, random_state=seed,
            init="pca" if self.dataset.embeddings.shape[1] >= 2 else "random",
            method="fft",
        ).fit_transform(self.dataset.embeddings)
        if hasattr(points, "get"):
            points = points.get()
        return self._save(points, "tsne", save_path, color_by, title, {"perplexity": perplexity, "seed": seed})


    def run_umap(self, save_path, *, n_neighbors=15, min_dist=0.1, seed=42, color_by="none", title=None):
        """Run a seeded two-dimensional UMAP projection.

        ``n_neighbors`` is capped at ``n_rows - 1``.  ``min_dist`` must be in the
        closed interval from zero to one.  UMAP is imported lazily, so it is only a
        runtime dependency when this method is selected.

        Returns
        -------
        ProjectionResult
            Figure and row-aligned numeric results.
        """
        from cuml.manifold import UMAP

        _seed(seed)
        if len(self.dataset.embeddings) < 3:
            raise ValueError("UMAP requires at least three latent rows")
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int) or n_neighbors < 2:
            raise ValueError("n_neighbors must be an integer of at least two")
        if not np.isfinite(min_dist) or not 0 <= min_dist <= 1:
            raise ValueError("min_dist must be between zero and one")
        n_neighbors = min(n_neighbors, len(self.dataset.embeddings) - 1)
        points = UMAP(
            n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
            random_state=seed, init="random",
        ).fit_transform(self.dataset.embeddings)
        if hasattr(points, "get"):
            points = points.get()
        return self._save(points, "umap", save_path, color_by, title, {
            "n_neighbors": n_neighbors, "min_dist": min_dist, "seed": seed,
        })

    def run_flodr(
        self,
        save_path,
        *,
        w=2.0,
        axes="variance",
        density=True,
        max_iter=None,
        seed=42,
        device=None,
        verbose=True,
        color_by="split",
        title=None,
    ):
        """Run a seeded two-dimensional FloDR projection.

        Parameters
        ----------
        save_path
            Figure destination.
        w
            Weight of the distance-order preservation term.
        axes
            Initialization geometry: ``"variance"`` or ``"heat"``.
        density
            Whether to fit the residual density.
        max_iter
            Number of training steps. Defaults to FloDR's internal default.
        seed
            Random seed.
        device
            Computation device. Defaults to automatic device selection.
        verbose
            Whether to display the training progress bar.
        color_by, title
            Plot styling forwarded to :func:`save_projection_figure`.

        Returns
        -------
        ProjectionResult
            Figure and row-aligned numeric results.
        """
        from flodr import FloDR

        _seed(seed)

        if len(self.dataset.embeddings) < 3:
            raise ValueError("FloDR requires at least three latent rows")

        points = FloDR(n_components=2,
                       w=w,
                       axes=axes,
                       density=density,
                       max_iter=max_iter,
                       random_state=seed,
                       device=device,
                       verbose=verbose).fit_transform(self.dataset.embeddings)
        return self._save(
            points,
            "flodr",
            save_path,
            color_by,
            title,
            {
                "w": w,
                "axes": axes,
                "density": density,
                "max_iter": 3600,
                "seed": seed,
            },
        )

    def _save(self, points, method, path, color_by, title, parameters):
        """Validate coordinates and save the figure plus provenance NPZ."""
        path = figure_path(path)
        points = _matrix(points, "projected coordinates")
        if points.shape != (len(self.dataset.embeddings), 2):
            raise ValueError("Projection must produce two coordinates for each selected row")
        save_projection_figure(points, method, path, self.dataset, color_by, title)
        data_path = path.with_suffix(".npz")
        np.savez_compressed(
            data_path, coordinates=points, method=np.asarray(method), color_by=np.asarray(color_by),
            **parameters, **self.dataset.row_metadata(),
        )
        return ProjectionResult(points, path, data_path)
