"""Project-level preprocessing helpers for model training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.pipeline import AutoencoderDatasetBundle
from autoencoder.tokens import tokenizer_metadata, validate_tokenizer


BatchAdapter = Callable[
    [Any, Any],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
]


class TokenBatchConfig(Protocol):
    """Protocol for config objects used by token-index batch adapters.

    Parameters
    ----------
    size_v : int
        Number of real vocabulary symbols. The padding index equals this value.
    device : Any
        PyTorch device or device label. The label auto selects CUDA, then MPS, then CPU.
    """

    size_v: int
    device: Any


def to_one_hot(batch: torch.Tensor, size_v: int, device) -> torch.Tensor:
    """Turn token indices into one-hot features.

    Parameters
    ----------
    batch : torch.Tensor
        Token-index tensor with shape ``(size_b, size_s)``.
    size_v : int
        Vocabulary size. Padding is expected to use index ``size_v``.
    device : str or torch.device
        Torch device for the returned tensor.

    Returns
    -------
    torch.Tensor
        One-hot tensor with shape ``(size_b, size_s, size_v)``. Padding positions become
        all-zero rows because the temporary padding channel is removed.

    Examples
    --------
    >>> tokens = torch.tensor([[0, 2]])
    >>> to_one_hot(tokens, size_v=2, device="cpu").tolist()
    [[[1.0, 0.0], [0.0, 0.0]]]
    """
    one_hot = F.one_hot(batch.to(device).long(), size_v + 1)
    return one_hot[..., :size_v].float()


def token_index_batch_to_flat_one_hot(
    batch: torch.Tensor,
    config: TokenBatchConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Prepare token-index batches for the current MLP encoder VAE.

    Parameters
    ----------
    batch : torch.Tensor
        Token-index tensor with shape ``(size_b, size_s)``.
    config : TokenBatchConfig
        Training config with ``size_v`` and ``device`` attributes.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        Tuple of ``model_input``, ``batch_x`` and ``target_tokens``. The ``model_input``
        tensor is flattened to shape ``(size_b, size_s * size_v)``, ``batch_x`` keeps shape
        ``(size_b, size_s, size_v)`` for reconstruction loss, and ``target_tokens`` keeps
        token indices on the training device.
    """
    batch_x = to_one_hot(batch, config.size_v, config.device)
    model_input = batch_x.flatten(start_dim=1)
    target_tokens = batch.to(config.device).long()
    return model_input, batch_x, target_tokens


BATCH_ADAPTERS = {
    "token_index_batch_to_flat_one_hot": token_index_batch_to_flat_one_hot,
}


def get_batch_adapter(name: str | None) -> BatchAdapter | None:
    """Return a registered batch adapter by config name.

    Parameters
    ----------
    name : str | None
        Registry name from ``data.preprocessing.batch_adapter``. ``None``, ``"none"`` and an
        empty string mean batches are already prepared.

    Returns
    -------
    BatchAdapter | None
        Batch adapter callable, or ``None`` for prepared batches.

    Raises
    ------
    ValueError
        If ``name`` does not match a registered adapter.
    """
    if name is None or name.strip().lower() in {"", "none"}:
        return None
    try:
        return BATCH_ADAPTERS[name]
    except KeyError as exc:
        supported = ", ".join(sorted(BATCH_ADAPTERS))
        raise ValueError(
            f"Unknown batch adapter {name!r}. Supported adapters: {supported}"
        ) from exc


def load_autoencoder_dataset(
    path_data: str | Path,
    seed: int,
    data_format: str = "token_indices_npz",
    representation_key: str | None = "token_indices",
    split_source: str = "file_or_create",
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
) -> AutoencoderDatasetBundle:
    """Load token-index representations and split metadata from ``.npz``.

    Parameters
    ----------
    path_data : str | Path
        Path to the representation ``.npz`` file.
    seed : int
        Random seed used when split indices are not present in the file.
    data_format : str, optional
        Persisted representation format. Currently only ``"token_indices_npz"`` is
        supported.
        Default: ``'token_indices_npz'``.
    representation_key : str | None, optional
        Name of the array containing token-index data.
        Default: ``'token_indices'``.
    split_source : str, optional
        Whether to read splits from file, create them or do either.
        Default: ``'file_or_create'``.
    train_ratio : float, optional
        Training-set fraction used when creating split indices.
        Default: ``0.8``.
    valid_ratio : float, optional
        Validation-set fraction used when creating split indices.
        Default: ``0.1``.

    Returns
    -------
    AutoencoderDatasetBundle
        Loaded token-index tensors and metadata needed for training.

    Raises
    ------
    KeyError
        If no supported representation array is present.
    ValueError
        If the data format is unsupported, the file has no samples, the representation array
        does not have shape ``(size_b, size_s)``, token indices fall outside the vocabulary,
        or the metadata, tokenizer or split indices are inconsistent.
    """
    # check that the data format is supported
    if data_format != "token_indices_npz":
        raise ValueError(
            f"Unsupported data format {data_format!r}. Supported formats: token_indices_npz."
        )

    # load the data file and read the token indices, metadata, and split indices
    path = Path(path_data).expanduser()
    with np.load(path, allow_pickle=True) as payload:
        files = set(payload.files)
        token_indices = _read_token_indices(payload, representation_key)
        if token_indices.shape[0] == 0:
            raise ValueError("Representation file must contain at least one sample.")
        metadata = _read_metadata(payload)
        for key, values in metadata.items():
            if values.ndim != 1 or len(values) != len(token_indices):
                raise ValueError(f"{key} metadata must contain one value per representation row")
        unique_symbols = _read_unique_symbols(payload)
        size_s = _read_int_scalar(payload, "max_seq_len", token_indices.shape[1])
        size_v = _read_size_v(payload, unique_symbols, token_indices)

        indices_train, indices_valid, indices_test = _read_or_create_splits(
            payload,
            num_samples=token_indices.shape[0],
            seed=seed,
            source=split_source,
            train_ratio=train_ratio,
            valid_ratio=valid_ratio,
        )
        _validate_split_indices(
            indices_train,
            indices_valid,
            indices_test,
            num_samples=token_indices.shape[0],
        )

        if not unique_symbols:
            unique_symbols = [str(index) for index in range(size_v)]

        symbol_to_index = _read_symbol_to_index(payload, unique_symbols)
        tokenizer = tokenizer_metadata(unique_symbols, size_s)
        tokenizer.update(size_v=size_v, symbol_to_index=symbol_to_index)
        for key in ("tokenizer_version", "eos_index", "padding_index"):
            if key in files:
                tokenizer[key] = _read_int_scalar(payload, key)
        validate_tokenizer(tokenizer)
        if size_s != token_indices.shape[1]:
            raise ValueError("max_seq_len must match the token matrix width")
        if np.any(token_indices < 0) or np.any(token_indices > size_v):
            raise ValueError("Token indices must be between zero and padding_index")
        if tokenizer["eos_index"] is not None:
            _validate_sequence_endings(token_indices, tokenizer["eos_index"], size_v)
        _validate_molecule_splits(metadata, (indices_train, indices_valid, indices_test))

    if files:
        print(f"Representation file: {path}")
    print(
        f"Tensor shape: {token_indices.shape} (N, size_s={size_s}, size_v={size_v})",
        flush=True,
    )

    data = torch.as_tensor(token_indices, dtype=torch.long)
    data_train = data[indices_train]
    data_valid = data[indices_valid]
    data_test = data[indices_test]
    print(f"Train: {len(data_train)} | Valid: {len(data_valid)} | Test: {len(data_test)}")

    return AutoencoderDatasetBundle(
        data=data,
        data_train=data_train,
        data_valid=data_valid,
        data_test=data_test,
        indices_train=indices_train,
        indices_valid=indices_valid,
        indices_test=indices_test,
        size_s=size_s,
        size_v=size_v,
        unique_symbols=unique_symbols,
        symbol_to_index=symbol_to_index,
        metadata=metadata,
    )


def _read_token_indices(
    payload,
    representation_key: str | None,
) -> np.ndarray:
    """Select a token matrix from a representation archive.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.
    representation_key : str | None
        NPZ key containing the integer token matrix. None or ``"auto"`` (or a missing
        ``"token_indices"``) falls back to discovery of token_indices, representations, or
        data.

    Returns
    -------
    numpy.ndarray
        Selected two-dimensional integer token array.

    Raises
    ------
    KeyError
        If an explicitly named key (other than ``"token_indices"``) is absent, or no
        supported key is found.
    ValueError
        If the selected array is not a two-dimensional integer matrix.
    """
    if representation_key and representation_key != "auto":
        if representation_key in payload.files:
            return _validate_token_indices(np.asarray(payload[representation_key]))
        if representation_key != "token_indices":
            raise KeyError(f"Representation file does not contain {representation_key!r}.")

    for key in ("token_indices", "representations", "data"):
        if key in payload.files:
            return _validate_token_indices(np.asarray(payload[key]), key=key)
    raise KeyError(
        "Representation file must contain one of: 'token_indices', 'representations' or 'data'."
    )


def _validate_token_indices(
    token_indices: np.ndarray,
    key: str = "representation_key",
) -> np.ndarray:
    """Require a two-dimensional integer representation array.

    Parameters
    ----------
    token_indices : np.ndarray
        Representation matrix with shape (samples, sequence length).
    key : str, optional
        Array name used in the error message.
        Default: ``'representation_key'``.

    Returns
    -------
    numpy.ndarray
        The input array after checking its shape and integer dtype.

    Raises
    ------
    ValueError
        If the array is not two-dimensional or does not have an integer dtype.
    """
    if token_indices.ndim != 2:
        raise ValueError(
            f"Expected {key!r} to have shape (size_b, size_s); got {token_indices.shape}."
        )
    if not np.issubdtype(token_indices.dtype, np.integer):
        raise ValueError("Token representations must contain integer indices")
    return token_indices


def _read_metadata(payload) -> dict[str, np.ndarray]:
    """Read the available per-molecule string metadata.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.

    Returns
    -------
    dict[str, numpy.ndarray]
        Available smiles, selfies, names, and molecule_ids arrays, without reordering.
    """
    metadata = {}
    for key in ("smiles", "selfies", "names", "molecule_ids"):
        if key in payload.files:
            metadata[key] = np.asarray(payload[key])
    return metadata


def _validate_sequence_endings(tokens, eos_index, padding_index):
    """Each new sequence has one EOS, with only padding after it."""
    for start in range(0, len(tokens), 8192):
        batch = tokens[start:start + 8192]  # Check large archives in small chunks.
        endings = batch == eos_index
        if not np.all(endings.sum(axis=1) == 1):
            raise ValueError("Each molecule must contain exactly one EOS token")
        end = endings.argmax(axis=1)[:, None]
        after_end = np.arange(batch.shape[1])[None, :] > end
        if not np.array_equal(batch == padding_index, after_end):
            raise ValueError("PAD must appear only after EOS; regenerate the representations")


def _validate_molecule_splits(metadata, splits):
    """Reject the same chemical molecule in different splits, even with different SELFIES."""
    if not any(key in metadata for key in ("molecule_ids", "smiles", "selfies")):
        return  # Generic numeric datasets do not provide molecular identities.
    cache = {}
    seen = set()
    for name, rows in zip(("train", "valid", "test"), splits):
        current = set()
        for row in rows:
            if "molecule_ids" in metadata:
                identity = str(metadata["molecule_ids"][row])
            else:
                from rdkit import Chem, rdBase

                if "smiles" in metadata:
                    smiles = str(metadata["smiles"][row])
                else:
                    import selfies as sf
                    smiles = sf.decoder(str(metadata["selfies"][row]))
                if smiles not in cache:
                    with rdBase.BlockLogs():
                        molecule = Chem.MolFromSmiles(smiles)
                    if molecule is None:
                        raise ValueError(f"Invalid molecular metadata at row {row}")
                    cache[smiles] = Chem.MolToSmiles(molecule)
                identity = cache[smiles]
            if identity in seen:
                raise ValueError(f"Molecule leakage in {name}; regenerate deduplicated splits")
            current.add(identity)
        seen.update(current)


def _read_unique_symbols(payload) -> list[str]:
    """Read ordered vocabulary symbols from an archive.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.

    Returns
    -------
    list[str]
        Vocabulary symbols in archive order, or an empty list when absent.
    """
    if "unique_symbols" not in payload.files:
        return []
    return [str(symbol) for symbol in np.asarray(payload["unique_symbols"]).tolist()]


def _read_size_v(
    payload,
    unique_symbols: list[str],
    token_indices: np.ndarray,
) -> int:
    """Determine vocabulary size from metadata or observed token indices.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.
    unique_symbols : list[str]
        Ordered vocabulary symbols; each position defines that symbol's integer index.
    token_indices : np.ndarray
        Integer representation matrix with shape (samples, sequence length).

    Returns
    -------
    int
        Vocabulary size from explicit metadata, symbols, padding index, or maximum observed
        token.

    Notes
    -----
    When neither vocabulary nor padding metadata is present, max(token)+1 cannot distinguish
    padding from a real token. Provide vocab_size or unique_symbols for padded datasets.
    """
    if "vocab_size" in payload.files:
        return _read_int_scalar(payload, "vocab_size")
    if unique_symbols:
        return len(unique_symbols)
    if "padding_index" in payload.files:
        return _read_int_scalar(payload, "padding_index")
    if token_indices.size == 0:
        raise ValueError("Cannot infer vocab_size from an empty representation array.")
    return int(np.max(token_indices)) + 1


def _read_int_scalar(payload, key: str, default: int | None = None) -> int:
    """Read an integer scalar with an optional fallback.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.
    key : str
        Name of the scalar or array to read from the NPZ archive.
    default : int | None, optional
        Value returned when the requested optional scalar is absent.
        Default: ``None``.

    Returns
    -------
    int
        Scalar converted to an integer, or the supplied default.
    """
    if key not in payload.files:
        if default is None:
            raise KeyError(f"Missing required scalar {key!r}.")
        return int(default)
    return int(np.asarray(payload[key]).item())


def _read_or_create_splits(
    payload,
    num_samples: int,
    seed: int,
    source: str,
    train_ratio: float,
    valid_ratio: float,
) -> tuple[list[int], list[int], list[int]]:
    """Read saved splits or construct a reproducible random partition.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.
    num_samples : int
        Number of rows in the complete representation matrix.
    seed : int
        Seed for reproducible data splits and Python, NumPy, and PyTorch random generators.
    source : str
        Split policy: file, create, or file_or_create.
    train_ratio : float
        Fraction assigned to training when creating splits. It must be positive.
    valid_ratio : float
        Fraction assigned to validation; train_ratio + valid_ratio must be less than one.

    Returns
    -------
    tuple[list[int], list[int], list[int]]
        Training, validation, and test row indices in that order.

    Notes
    -----
    Saved splits are used when all three split arrays exist and source is not create.
    Otherwise a seeded NumPy permutation is partitioned. Very small input datasets can leave
    the test split empty.

    Raises
    ------
    KeyError
        If ``source`` is ``"file"`` but the saved split arrays are missing.
    ValueError
        If ``source`` is not one of file, create, or file_or_create.
    """
    split_keys = ("train_indices", "valid_indices", "test_indices")
    split_exists = all(key in payload.files for key in split_keys)
    if source == "file" and not split_exists:
        raise KeyError("Split source is 'file', but split indices are missing.")
    if source not in {"file", "create", "file_or_create"}:
        raise ValueError("data.split.source must be one of: 'file', 'create', 'file_or_create'.")
    if source != "create" and split_exists:
        return (
            _read_index_list(payload, "train_indices"),
            _read_index_list(payload, "valid_indices"),
            _read_index_list(payload, "test_indices"),
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)

    num_train = max(1, int(train_ratio * num_samples)) if num_samples else 0
    remaining = max(0, num_samples - num_train)
    num_valid = min(remaining, max(1, int(valid_ratio * num_samples)))
    num_valid = num_valid if remaining else 0

    indices_train = indices[:num_train]
    indices_valid = indices[num_train : num_train + num_valid]
    indices_test = indices[num_train + num_valid :]
    return indices_train.tolist(), indices_valid.tolist(), indices_test.tolist()


def _read_index_list(payload, key: str) -> list[int]:
    """Read a saved split as a list of row indices.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.
    key : str
        Name of the scalar or array to read from the NPZ archive.

    Returns
    -------
    list[int]
        Stored split array converted to integer row indices.
    """
    indices = np.asarray(payload[key])
    if indices.ndim != 1:
        raise ValueError(f"{key} must be a one-dimensional integer array")
    if indices.size and not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"{key} must contain integer indices")
    return indices.astype(np.int64).tolist()


def _validate_split_indices(
    indices_train: list[int],
    indices_valid: list[int],
    indices_test: list[int],
    num_samples: int,
) -> None:
    """Check that split indices are in bounds, unique, and disjoint.

    Parameters
    ----------
    indices_train : list[int]
        Row indices selected for the training subset.
    indices_valid : list[int]
        Row indices selected for the validation subset.
    indices_test : list[int]
        Row indices selected for the test subset.
    num_samples : int
        Number of rows in the complete representation matrix.

    Returns
    -------
    None
        Returns after checking a nonempty training split, bounds, duplicates, and overlap.

    Notes
    -----
    Unused rows and empty validation/test subsets are allowed. The same row index may
    appear only once across all three splits.
    """
    if not indices_train:
        raise ValueError("Training split must contain at least one sample.")

    seen = set()
    for split_name, split_indices in (
        ("train_indices", indices_train),
        ("valid_indices", indices_valid),
        ("test_indices", indices_test),
    ):
        invalid = [index for index in split_indices if index < 0 or index >= num_samples]
        if invalid:
            raise ValueError(
                f"{split_name} contains indices outside [0, {num_samples}): {invalid[:5]}"
            )
        unique_indices = set(split_indices)
        if len(unique_indices) != len(split_indices):
            raise ValueError(f"{split_name} contains duplicate indices")
        overlap = seen.intersection(unique_indices)
        if overlap:
            raise ValueError(
                f"{split_name} overlaps another split at indices: {sorted(overlap)[:5]}"
            )
        seen.update(unique_indices)


def _read_symbol_to_index(
    payload,
    unique_symbols: list[str],
) -> dict[str, int]:
    """Read or reconstruct the vocabulary lookup mapping.

    Parameters
    ----------
    payload : numpy.lib.npyio.NpzFile
        Open NumPy NPZ archive containing representation arrays and optional metadata.
    unique_symbols : list[str]
        Ordered vocabulary symbols; each position defines that symbol's integer index.

    Returns
    -------
    dict[str, int]
        Stored symbol mapping, or a mapping reconstructed from ordered symbols.
    """
    if "symbol_to_index" in payload.files:
        value = np.asarray(payload["symbol_to_index"])
        if value.shape == ():
            maybe_mapping = value.item()
            if isinstance(maybe_mapping, dict):
                return {str(key): int(index) for key, index in maybe_mapping.items()}
    return {symbol: index for index, symbol in enumerate(unique_symbols)}


__all__ = [
    "BATCH_ADAPTERS",
    "BatchAdapter",
    "TokenBatchConfig",
    "get_batch_adapter",
    "load_autoencoder_dataset",
    "to_one_hot",
    "token_index_batch_to_flat_one_hot",
]
