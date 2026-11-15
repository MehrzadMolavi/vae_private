"""PCA, t-SNE, UMAP, and FloDR projections with reproducible numeric sidecars.

PCA, t-SNE and UMAP use cuML on the GPU when available and otherwise scikit-learn /
``umap-learn`` on the CPU (see ``resolve_projection_device``); FloDR needs a GPU.

Each operation writes both a figure and an NPZ file.  The NPZ output contains the
two-dimensional coordinates, effective algorithm parameters, and the source row
metadata needed to trace every point back to the representation archive.
"""

import re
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


def gpu_available() -> bool:
    """Report whether RAPIDS cuML and a CUDA device can be used."""
    try:
        import cuml  # noqa: F401
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # missing package, driver or device
        return False


def resolve_projection_device(device: str = "auto") -> str:
    """Resolve a device label to ``"cuda"`` or ``"cpu"`` for the projections.

    Accepts the same labels as the ``--device`` option of ``analysis decay`` and
    ``analysis export`` (``auto``, ``cpu``, ``cuda``, ``cuda:N``).  ``auto`` uses the GPU
    (cuML) when cuML and a CUDA device are available and otherwise the CPU (scikit-learn
    for PCA and t-SNE, ``umap-learn`` for UMAP).  An explicit ``cuda`` raises when cuML or
    a CUDA device is missing instead of falling back; ``cuda:N`` also selects GPU ``N``.
    """
    label = str(device)
    if label == "cpu":
        return "cpu"
    if label != "auto" and not (label == "cuda" or re.fullmatch(r"cuda:\d+", label)):
        raise ValueError(f"device must be auto, cpu, cuda or cuda:N for projections, got {device!r}")
    if gpu_available():
        if ":" in label:
            import cupy

            cupy.cuda.Device(int(label.split(":")[1])).use()
        return "cuda"
    if label != "auto":
        raise RuntimeError(f"device {label!r} needs the cuml package and a CUDA device; use 'auto' or 'cpu'")
    print("No GPU/cuML found; using the CPU (scikit-learn / umap-learn).")
    return "cpu"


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
    device
        ``"auto"`` (default) runs PCA, t-SNE and UMAP on the GPU with cuML when one is
        available and otherwise on the CPU with scikit-learn (PCA, t-SNE) and
        ``umap-learn`` (UMAP).  ``"cuda"`` or ``"cuda:N"`` requires the GPU and ``"cpu"``
        forces the CPU.  FloDR always needs a GPU.
    """

    def __init__(self, dataset: LatentDataset, device: str = "auto"):
        """Validate and retain the latent matrix used by all projection methods."""
        _matrix(dataset.embeddings, "embeddings")
        self.dataset = dataset
        self.requested_device = device
        self._device = None

    @property
    def device(self) -> str:
        """Device in use, ``"cuda"`` or ``"cpu"``; resolved on first use."""
        if self._device is None:
            self._device = resolve_projection_device(self.requested_device)
        return self._device

    def run_pca(
        self,
        save_path,
        *,
        color_by="none",
        title=None,
        highlight_smiles=[
            "c1ccc(cc1)CN1[C]N(c2ccccc12)Cc1ccccc1CN1[C]N(c2ccccc12)Cc1ccccc1",
            "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1",
            "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)c1cccc2cccc(c12)N1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1",
        ],
        highlight_labels=[784, 79, 744],
    ):
        """Run deterministic principal-component analysis.

        The first two principal components are saved.  A one-dimensional latent
        space is represented with a zero-valued second plotting coordinate.
        ``highlight_smiles`` (one SMILES or a list) marks those molecules with a
        red star; ``highlight_labels`` optionally writes a label beside each.

        Returns
        -------
        ProjectionResult
            Coordinates, figure path, and NPZ sidecar path.  The sidecar also
            includes the explained-variance ratios.
        """
        if self.device == "cuda":
            from cuml.decomposition import PCA
        else:
            from sklearn.decomposition import PCA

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

    def run_tsne(
        self,
        save_path,
        *,
        perplexity=5.0,
        seed=42,
        color_by="none",
        title=None,
        highlight_smiles=None,
        highlight_labels=None,
    ):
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
        highlight_smiles, highlight_labels
            Optional SMILES (one or a list) to mark with a red star, and an
            optional label for each, forwarded to :func:`save_projection_figure`.

        Returns
        -------
        ProjectionResult
            Figure and row-aligned numeric results.
        """
        if self.device == "cuda":
            from cuml.manifold import TSNE

            extra = {"method": "fft"}
        else:
            from sklearn.manifold import TSNE

            extra = {}

        _seed(seed)
        if len(self.dataset.embeddings) < 3:
            raise ValueError("t-SNE requires at least three latent rows")
        if not np.isfinite(perplexity) or perplexity <= 0:
            raise ValueError("perplexity must be finite and positive")
        perplexity = min(float(perplexity), len(self.dataset.embeddings) - 1)
        points = TSNE(
            n_components=2, perplexity=perplexity, random_state=seed,
            init="pca" if self.dataset.embeddings.shape[1] >= 2 else "random",
            **extra,
        ).fit_transform(self.dataset.embeddings)
        return self._save(points, "tsne", save_path, color_by, title, {"perplexity": perplexity, "seed": seed})

    def run_umap(
        self,
        save_path,
        *,
        n_neighbors=15,
        min_dist=0.1,
        seed=42,
        color_by="none",
        title=None,
        highlight_smiles=None,
        highlight_labels=None,
    ):
        """Run a seeded two-dimensional UMAP projection.

        ``n_neighbors`` is capped at ``n_rows - 1``.  ``min_dist`` must be in the
        closed interval from zero to one.  UMAP is imported lazily, so it is only a
        runtime dependency when this method is selected.

        Returns
        -------
        ProjectionResult
            Figure and row-aligned numeric results.
        """
        if self.device == "cuda":
            from cuml.manifold import UMAP
        else:
            from umap import UMAP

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
        return self._save(points, "umap", save_path, color_by, title, {
            "n_neighbors": n_neighbors, "min_dist": min_dist, "seed": seed,
        })

    def run_flodr(
        self, save_path, *, w=2.0,
        axes="variance", density=True, max_iter=None, seed=42,
        device=None, verbose=True, color_by="none", title=None,
    ):
        """Run a seeded two-dimensional FloDR projection.

        Parameters
        ----------
        save_path
            Figure destination.
        w
            Weight of the distance-order preservation term. Recorded in the NPZ sidecar;
            note that the fit itself currently uses a fixed ``w=50.0``.
        axes
            Initialization geometry: ``"variance"`` or ``"heat"``. Recorded in the sidecar;
            the fit currently always uses ``"variance"``.
        density
            Whether to fit the residual density. Recorded in the sidecar; the fit currently
            always fits it.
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
        if self.requested_device == "cpu" or not gpu_available():
            raise RuntimeError("FloDR is only available on a GPU (needs cuml and a CUDA device)")
        if device is None and str(self.requested_device).startswith("cuda"):
            device = self.requested_device
        from flodr import FloDR

        _seed(seed)

        if len(self.dataset.embeddings) < 3:
            raise ValueError("FloDR requires at least three latent rows")

        points = FloDR(n_components=2, w=50.0, axes='variance', density=True,
                       max_iter=max_iter, random_state=seed, device=device, verbose=verbose,
                       advanced={"checkpoint": True}).fit_transform(self.dataset.embeddings)
        #"edge_batch": 100000,
        return self._save(
            points, "flodr", save_path, color_by, title, {
            "w": w, "axes": axes, "density": density, "max_iter": max_iter, "seed": seed, "device": "cuda",
        })

    def _save(self, points, method, path, color_by, title, parameters):
        """Validate coordinates and save the figure plus provenance NPZ."""
        path = figure_path(path)
        points = _matrix(points, "projected coordinates")
        if points.shape != (len(self.dataset.embeddings), 2):
            raise ValueError("Projection must produce two coordinates for each selected row")
        save_projection_figure(
            points,
            method,
            path,
            self.dataset,
            color_by,
            title,
            highlight_smiles,
            highlight_labels,
        )
        data_path = path.with_suffix(".npz")
        np.savez_compressed(
            data_path, coordinates=points, method=np.asarray(method), color_by=np.asarray(color_by),
            **parameters, **self.dataset.row_metadata(),
        )
        return ProjectionResult(points, path, data_path)
