"""Load, validate, and select rows from C2MCI latent NPZ archives.

Every analysis must preserve the relationship between a latent vector and its
source molecule.  :class:`LatentDataset` keeps embeddings, posterior statistics,
source row identifiers, split labels, and molecular strings aligned while rows are
filtered or sampled.  Validation is performed when an archive is loaded so later
analysis code can rely on these invariants.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoencoder.tokens import validate_tokenizer


def _matrix(value, name):
    """Convert *value* to a finite, nonempty, two-dimensional numeric array."""
    value = np.asarray(value)
    if (
        value.ndim != 2 or min(value.shape) < 1
        or value.dtype.kind not in "iuf"
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} must be a finite, nonempty numeric matrix")
    return value


def _standard_smiles(smiles):
    """Return RDKit's standard (canonical) SMILES, or ``None`` if RDKit cannot read it.

    Stereochemistry is kept, so stereoisomers stay different molecules.
    """
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule) if molecule is not None else None


def _text(payload, name):
    """Read an optional scalar string from an open NumPy archive."""
    if name not in payload:
        return None
    value = np.asarray(payload[name])
    if value.shape != ():
        raise ValueError(f"{name} must be a scalar string")
    return str(value.item())


@dataclass(frozen=True)
class LatentDataset:
    """Validated latent vectors and row-aligned provenance.

    Parameters
    ----------
    embeddings
        Matrix shaped ``(n_molecules, latent_size)`` used by projections and
        interpolation analyses.  For a VAE this normally contains posterior means.
    row_indices
        Stable source-dataset row identifiers, one per embedding.
    metadata
        Row-aligned arrays such as ``smiles``, ``selfies``, ``names``, and ``split``.
    mu, log_var
        Optional posterior mean and log-variance matrices with the same shape as
        ``embeddings``.
    model_fingerprint
        Identifier of the exact model that generated the embeddings.
    run_name
        Optional training-run label retained for provenance.
    tokenizer
        Optional ordered SELFIES vocabulary and sequence dimensions required by
        model-dependent decoding analyses.
    """

    embeddings: np.ndarray
    row_indices: np.ndarray
    metadata: dict[str, np.ndarray]
    mu: np.ndarray | None = None
    log_var: np.ndarray | None = None
    model_fingerprint: str | None = None
    run_name: str | None = None
    tokenizer: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path):
        """Read and validate a latent archive.

        Parameters
        ----------
        path
            ``.npz`` file produced during training or by ``analysis export``.

        Returns
        -------
        LatentDataset
            An immutable container whose arrays share the same row order.

        Notes
        -----
        Older NPZ files containing only ``embeddings`` (or ``mu``) remain usable
        for geometric projections.  Model-dependent decay additionally requires
        the fingerprint, molecule metadata, and tokenizer fields from the current
        export format.
        """
        path = Path(path).expanduser()
        if path.suffix.lower() != ".npz":
            raise ValueError("Analysis expects a latent .npz archive; create one with 'analysis export'")
        with np.load(path, allow_pickle=False) as payload:
            key = "embeddings" if "embeddings" in payload else "mu"
            if key not in payload:
                raise ValueError("Latent archive requires an 'embeddings' or 'mu' matrix")
            embeddings = _matrix(payload[key], key)
            stats = {}
            for name in ("mu", "log_var"):
                stats[name] = _matrix(payload[name], name) if name in payload else None
                if stats[name] is not None and stats[name].shape != embeddings.shape:
                    raise ValueError(f"{name} must have the same shape as embeddings")
            metadata = {}
            for name in ("smiles", "selfies", "names", "split"):
                if name in payload:
                    values = np.asarray(payload[name])
                    if values.ndim != 1 or len(values) != len(embeddings):
                        raise ValueError(f"{name} must contain one value per latent row")
                    metadata[name] = values.astype(str)
            rows = np.asarray(payload["row_indices"]) if "row_indices" in payload else np.arange(len(embeddings))
            if (
                rows.ndim != 1 or len(rows) != len(embeddings)
                or not np.issubdtype(rows.dtype, np.integer)
                or np.any(rows < 0) or len(np.unique(rows)) != len(rows)
            ):
                raise ValueError("row_indices must be unique nonnegative integers, one per latent row")
            tokenizer = {}
            if any(key in payload for key in ("unique_symbols", "size_s", "size_v")):
                if not all(key in payload for key in ("unique_symbols", "size_s", "size_v")):
                    raise ValueError("Latent tokenizer metadata requires unique_symbols, size_s, and size_v")
                symbols = np.asarray(payload["unique_symbols"])
                size_s, size_v = np.asarray(payload["size_s"]), np.asarray(payload["size_v"])
                if (
                    symbols.ndim != 1 or size_s.shape != () or size_v.shape != ()
                    or size_s.dtype.kind not in "iu" or size_v.dtype.kind not in "iu"
                    or size_s.item() < 1 or size_v.item() != len(symbols) or not len(symbols)
                ):
                    raise ValueError("Invalid latent tokenizer dimensions")
                tokenizer = {"unique_symbols": symbols.astype(str).tolist(), "size_s": int(size_s), "size_v": int(size_v)}
                endings = {key: int(payload[key]) for key in ("tokenizer_version", "eos_index", "padding_index") if key in payload}
                validate_tokenizer({**tokenizer, **endings})
            return cls(
                embeddings, rows, metadata,
                mu=stats["mu"], log_var=stats["log_var"],
                model_fingerprint=_text(payload, "model_fingerprint"),
                run_name=_text(payload, "run_name"),
                tokenizer=tokenizer,
            )

    def select(self, n_sample: int | None = None, seed: int = 42, split: str = "all", keep_smiles=None):
        """Return a reproducible row-aligned subset.

        Parameters
        ----------
        n_sample
            Maximum number of rows to retain.  ``None`` keeps all eligible rows.
        seed
            Nonnegative random seed used only when sampling is necessary.
        split
            ``"all"``, ``"train"``, ``"valid"``, or ``"test"``.  Split filtering
            happens before sampling.
        keep_smiles
            Optional SMILES string or list of SMILES that must survive sampling.
            Matching rows inside the chosen split are always kept and count
            toward ``n_sample``; the rest are filled at random.  Matching uses
            RDKit's standard form, which takes about 1.5 minutes for 750k rows.
            Molecules that are unreadable or not in the split are simply not
            kept (the projection plot warns about them).

        Returns
        -------
        LatentDataset
            New immutable dataset containing the selected rows.  Sampled indices
            are sorted so their original archive order is retained.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if n_sample is not None and (isinstance(n_sample, bool) or not isinstance(n_sample, int) or n_sample < 1):
            raise ValueError("n_sample must be a positive integer")
        if split not in {"all", "train", "valid", "test"}:
            raise ValueError("split must be all, train, valid, or test")
        indices = np.arange(len(self.embeddings))
        if split != "all":
            if "split" not in self.metadata:
                raise ValueError("This archive has no split labels; re-export it with 'analysis export'")
            indices = indices[self.metadata["split"] == split]
        if not len(indices):
            raise ValueError(f"No latent rows are available for split {split!r}")
        if n_sample is not None and n_sample < len(indices):
            keep = self._rows_with_smiles(keep_smiles, indices) if keep_smiles is not None else np.array([], dtype=int)
            rest = np.setdiff1d(indices, keep)
            chosen = np.random.default_rng(seed).choice(rest, max(n_sample - len(keep), 0), replace=False)
            indices = np.sort(np.concatenate([keep, chosen]))
        return LatentDataset(
            self.embeddings[indices], self.row_indices[indices],
            {key: values[indices] for key, values in self.metadata.items()},
            mu=self.mu[indices] if self.mu is not None else None,
            log_var=self.log_var[indices] if self.log_var is not None else None,
            model_fingerprint=self.model_fingerprint, run_name=self.run_name,
            tokenizer=dict(self.tokenizer),
        )

    def _rows_with_smiles(self, smiles, indices):
        """Return the rows in *indices* whose molecule matches one of *smiles*.

        Both sides are compared in RDKit's standard form.  Unreadable SMILES are
        ignored here; the projection plot warns about them later.
        """
        from rdkit.rdBase import BlockLogs

        if "smiles" not in self.metadata:
            raise ValueError("Keeping molecules requires SMILES in the latent archive; use 'analysis export'")
        if isinstance(smiles, str):
            smiles = [smiles]
        with BlockLogs():  # hide RDKit messages for unreadable SMILES
            targets = {_standard_smiles(s) for s in smiles} - {None}
            rows = [i for i in indices if _standard_smiles(self.metadata["smiles"][i]) in targets]
        return np.array(rows, dtype=int)

    def row_metadata(self):
        """Return provenance arrays suitable for an analysis result NPZ sidecar.

        Returns
        -------
        dict
            Stable row identifiers and all row-aligned metadata, plus scalar model
            fingerprint and run name when present.
        """
        result = {"row_indices": self.row_indices, **self.metadata}
        if self.model_fingerprint is not None:
            result["model_fingerprint"] = np.asarray(self.model_fingerprint)
        if self.run_name is not None:
            result["run_name"] = np.asarray(self.run_name)
        return result
