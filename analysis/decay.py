"""Measure molecular similarity along straight paths through latent space.

Decay analysis samples pairs of molecules, linearly interpolates between their
stored latent means, decodes every interpolation point, and compares each decoded
molecule with the pair's original start molecule.  It can reproduce the legacy
SELFIES token-set Jaccard metric or use chemically meaningful Morgan-fingerprint
Tanimoto similarity.

Because decoding depends on learned weights and on the ordered tokenizer, this
module refuses to combine a latent archive with a different checkpoint.
"""

from dataclasses import dataclass

import numpy as np
import torch

from analysis.data import LatentDataset
from analysis.plotting import figure_path, save_decay_figure
from autoencoder.inference import model_fingerprint


@dataclass(frozen=True)
class DecayResult:
    """Complete numeric output of a latent interpolation experiment.

    Attributes
    ----------
    fractions
        Interpolation fractions shaped ``(n_steps,)`` from zero to one.
    similarities
        Per-pair similarity matrix shaped ``(n_pairs, n_steps)``.  Invalid decodes
        are represented by ``NaN``.
    mean_similarity, std_similarity
        Column-wise summary statistics computed from valid decodes only.
    valid_counts
        Number of finite similarity values contributing at every step.
    pair_row_indices
        Source representation row identifiers for each start/end pair.
    decoded_selfies
        Decoded SELFIES string at every pair and interpolation step.
    latent_distances
        Euclidean distance travelled from each start vector at every step.
    similarity
        Metric identifier, ``"selfies-jaccard"`` or ``"morgan"``.
    seed, fp_radius, fp_bits
        Reproducibility seed and Morgan fingerprint settings used for the run.
    """

    fractions: np.ndarray
    similarities: np.ndarray
    mean_similarity: np.ndarray
    std_similarity: np.ndarray
    valid_counts: np.ndarray
    pair_row_indices: np.ndarray
    decoded_selfies: np.ndarray
    latent_distances: np.ndarray
    similarity: str
    seed: int
    fp_radius: int
    fp_bits: int

    def save(self, path, dataset):
        """Save the decay figure and all measurements used to build it.

        Parameters
        ----------
        path
            Figure destination ending in PNG, PDF, or SVG.  The numeric sidecar is
            written beside it with the same stem and an ``.npz`` suffix.
        dataset
            Selected latent dataset whose row metadata is added to the sidecar.

        Returns
        -------
        tuple[pathlib.Path, pathlib.Path]
            Figure path followed by numeric sidecar path.
        """
        path = figure_path(path)
        save_decay_figure(self.fractions, self.mean_similarity, self.std_similarity, path, self.similarity)
        data_path = path.with_suffix(".npz")
        np.savez_compressed(
            data_path, fractions=self.fractions, similarities=self.similarities,
            mean_similarity=self.mean_similarity, std_similarity=self.std_similarity,
            valid_counts=self.valid_counts, pair_row_indices=self.pair_row_indices,
            decoded_selfies=self.decoded_selfies, latent_distances=self.latent_distances,
            similarity=np.asarray(self.similarity), seed=self.seed,
            fp_radius=self.fp_radius, fp_bits=self.fp_bits,
            **dataset.row_metadata(),
        )
        return path, data_path


class LatentDistance:
    """Decode latent paths and evaluate molecular similarity decay.

    Parameters
    ----------
    dataset
        Latent vectors with model fingerprint, molecule strings, and preferably
        tokenizer provenance.
    model
        Restored composed autoencoder used to decode interpolated vectors.
    tokenizer
        Checkpoint tokenizer record containing an ordered ``unique_symbols`` list,
        ``symbol_to_index`` mapping, ``size_s``, and ``size_v``.

    Raises
    ------
    ValueError
        If the model fingerprint, latent dimension, vocabulary order, or sequence
        length differs between the latent archive and checkpoint.
    """

    def __init__(self, dataset: LatentDataset, model, tokenizer):
        """Validate model/tokenizer provenance before allowing any decoding."""
        if dataset.model_fingerprint is None:
            raise ValueError("Latent archive has no model fingerprint; regenerate it with 'analysis export'")
        if dataset.model_fingerprint != model_fingerprint(model):
            raise ValueError("Latent archive and checkpoint model fingerprints do not match")
        if dataset.embeddings.shape[1] != model.checkpoint_config().get("size_z"):
            raise ValueError("Latent dimensions do not match the checkpoint")
        self.symbols = list(tokenizer.get("unique_symbols", []))
        self.size_s = tokenizer.get("size_s")
        size_v = tokenizer.get("size_v")
        mapping = tokenizer.get("symbol_to_index", {})
        if (
            not self.symbols or len(self.symbols) != size_v
            or not isinstance(self.size_s, int) or self.size_s < 1
            or mapping != {symbol: index for index, symbol in enumerate(self.symbols)}
        ):
            raise ValueError("Checkpoint requires a complete ordered SELFIES vocabulary and sequence length")
        if dataset.tokenizer and dataset.tokenizer != {"unique_symbols": self.symbols, "size_s": self.size_s, "size_v": size_v}:
            raise ValueError("Latent archive vocabulary or sequence length does not match the checkpoint")
        self.dataset = dataset
        self.model = model

    def _source_selfies(self):
        """Return reference SELFIES, strictly encoding aligned SMILES if necessary."""
        import selfies as sf

        if "selfies" in self.dataset.metadata:
            return self.dataset.metadata["selfies"].tolist()
        if "smiles" not in self.dataset.metadata:
            raise ValueError("Decay requires row-aligned SELFIES or SMILES in the latent archive")
        result = []
        for row, smiles in zip(self.dataset.row_indices, self.dataset.metadata["smiles"]):
            try:
                result.append(sf.encoder(smiles, strict=True))
            except Exception as exc:
                raise ValueError(f"Cannot encode reference SMILES at row {row}") from exc
        return result

    def _similarity_function(self, similarity, sources, radius, bits):
        """Build a cached comparison function for the requested molecular metric."""
        import selfies as sf

        if similarity == "selfies-jaccard":
            def tokens(value):
                """Return the set of non-padding SELFIES tokens in one string."""
                return set(sf.split_selfies(value)) - {"[nop]"} if value else set()

            references = [tokens(value) for value in sources]
            if any(not reference for reference in references):
                raise ValueError("Reference SELFIES must contain real molecular tokens")

            def compare(index, decoded):
                """Compare a decoded token set with one reference molecule."""
                try:
                    current = tokens(decoded)
                except ValueError:
                    return np.nan
                return len(references[index] & current) / len(references[index] | current) if current else np.nan

            return compare

        if similarity != "morgan":
            raise ValueError("similarity must be selfies-jaccard or morgan")
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator

        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
        references = []
        original_smiles = self.dataset.metadata.get("smiles")
        for index, source in enumerate(sources):
            smiles = str(original_smiles[index]) if original_smiles is not None else sf.decoder(source)
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError(f"Invalid reference SMILES at row {self.dataset.row_indices[index]}")
            references.append(generator.GetFingerprint(molecule))
        cache = {}

        def compare(index, decoded):
            """Compare a decoded molecule with one cached reference fingerprint."""
            if decoded not in cache:
                try:
                    smiles = sf.decoder(decoded) if decoded else ""
                    molecule = Chem.MolFromSmiles(smiles) if smiles else None
                    cache[decoded] = generator.GetFingerprint(molecule) if molecule is not None else None
                except (ValueError, sf.DecoderError):
                    cache[decoded] = None
            current = cache[decoded]
            return DataStructs.TanimotoSimilarity(references[index], current) if current is not None else np.nan

        return compare

    def decode_latents(self, latents, batch_size=256):
        """Decode latent vectors in bounded batches through the model decoder.

        Parameters
        ----------
        latents
            Array shaped ``(n_vectors, latent_size)``.
        batch_size
            Maximum number of vectors decoded in one model call.

        Returns
        -------
        list[str]
            SELFIES strings in input order, with padding tokens removed.

        Notes
        -----
        The method temporarily switches the model to evaluation mode, disables
        gradient recording, and restores its previous training/evaluation state.
        """
        from autoencoder.tokens import decode_tokens

        parameter = next(self.model.parameters())
        index_to_symbol = dict(enumerate(self.symbols))
        decoded = []
        was_training = self.model.training
        try:
            self.model.eval()
            with torch.no_grad():
                for start in range(0, len(latents), batch_size):
                    z = torch.as_tensor(latents[start:start + batch_size], dtype=parameter.dtype, device=parameter.device)
                    logits = self.model.decode(z)
                    if logits.shape != (len(z), self.size_s, len(self.symbols)) or not torch.isfinite(logits).all():
                        raise ValueError("Decoder must return finite (batch, sequence, vocabulary) logits")
                    for row in logits.argmax(dim=-1).cpu().tolist():
                        decoded.append(decode_tokens(row, index_to_symbol))
        finally:
            self.model.train(was_training)
        return decoded

    def compute(self, *, n_pairs=50, n_steps=11, seed=42, similarity="selfies-jaccard", batch_size=256, fp_radius=2, fp_bits=2048):
        """Compute similarity decay from random straight-line latent interpolations.

        Parameters
        ----------
        n_pairs
            Number of randomly drawn start/end pairs.  Endpoints inside one pair
            are distinct; the same pair may occur in separate draws.
        n_steps
            Number of evenly spaced interpolation fractions, including both
            endpoints.
        seed
            Nonnegative seed used to sample molecule pairs.
        similarity
            ``"selfies-jaccard"`` compares sets of SELFIES tokens.  ``"morgan"``
            compares RDKit Morgan bit fingerprints with Tanimoto similarity.
        batch_size
            Maximum number of interpolated vectors decoded at once.
        fp_radius, fp_bits
            Radius and bit-vector size used only by the Morgan metric.

        Returns
        -------
        DecayResult
            Per-pair values, aggregate statistics, decoded strings, distances, and
            provenance needed to reproduce or inspect the curve.

        Notes
        -----
        Every interpolation point is compared to its pair's original start
        molecule, not to the previous point.  The decoded fraction-zero point is
        not forced to a similarity of one.  Invalid decoded molecules are recorded
        as ``NaN``, excluded from mean/std calculations, and counted separately.
        """
        for name, value, minimum in (("n_pairs", n_pairs, 1), ("n_steps", n_steps, 2), ("batch_size", batch_size, 1), ("fp_radius", fp_radius, 0), ("fp_bits", fp_bits, 1), ("seed", seed, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if len(self.dataset.embeddings) < 2:
            raise ValueError("Decay requires at least two selected molecules")
        sources = self._source_selfies()
        compare = self._similarity_function(similarity, sources, fp_radius, fp_bits)
        rng = np.random.default_rng(seed)
        pairs = np.asarray([rng.choice(len(sources), 2, replace=False) for _ in range(n_pairs)])
        fractions = np.linspace(0, 1, n_steps)
        starts, ends = self.dataset.embeddings[pairs[:, 0]], self.dataset.embeddings[pairs[:, 1]]
        paths = starts[:, None, :] * (1 - fractions[None, :, None]) + ends[:, None, :] * fractions[None, :, None]
        decoded = self.decode_latents(paths.reshape(-1, paths.shape[-1]), batch_size)
        decoded = np.asarray(decoded, dtype=str).reshape(n_pairs, n_steps)
        scores = np.asarray([[compare(int(pairs[pair, 0]), value) for value in row] for pair, row in enumerate(decoded)])
        valid = np.isfinite(scores)
        counts = valid.sum(axis=0)
        if not counts.any():
            raise ValueError("No valid decoded molecules were produced for decay analysis")
        safe = np.where(valid, scores, 0)
        mean = np.divide(safe.sum(axis=0), counts, out=np.full(n_steps, np.nan), where=counts > 0)
        second = np.divide((safe * safe).sum(axis=0), counts, out=np.full(n_steps, np.nan), where=counts > 0)
        std = np.sqrt(np.maximum(0, second - mean * mean))
        distances = np.linalg.norm(ends - starts, axis=1)[:, None] * fractions[None, :]
        return DecayResult(fractions, scores, mean, std, counts, self.dataset.row_indices[pairs], decoded, distances, similarity, seed, fp_radius, fp_bits)
