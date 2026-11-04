"""C2MCI latent-space analysis package.

The public :class:`LatentDataset` type loads and selects analysis-ready latent
archives.  File-oriented workflows for PCA, t-SNE, UMAP, decay, and inference-only
latent export live in :mod:`analysis.pipeline`; reusable algorithms live in
:mod:`analysis.projections` and :mod:`analysis.decay`.

Heavy optional dependencies are imported only by the operation that needs them, so
importing :mod:`analysis` itself requires only NumPy.
"""

from analysis.data import LatentDataset

__all__ = ["LatentDataset"]
