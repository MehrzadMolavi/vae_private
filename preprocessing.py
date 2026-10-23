"""Project-level preprocessing helpers for model training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.pipeline import AutoencoderDatasetBundle


BatchAdapter = Callable[
    [Any, Any],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
]


class TokenBatchConfig(Protocol):
    """Protocol for config objects used by token-index batch adapters."""

    size_v: int
    device: Any


def to_one_hot(batch: torch.Tensor, size_v: int, device) -> torch.Tensor:
    """Turn token indices into one-hot features.

    Args:
        batch: Token-index tensor with shape ``(size_b, size_s)``.
        size_v: Vocabulary size. Padding is expected to use index ``size_v``.
        device: Torch device for the returned tensor.

    Returns:
        One-hot tensor with shape ``(size_b, size_s, size_v)``. Padding positions
        become all-zero rows because the temporary padding channel is removed.
    """
    one_hot = F.one_hot(batch.to(device).long(), size_v + 1)
    return one_hot[..., :size_v].float()


def token_index_batch_to_flat_one_hot(
    batch: torch.Tensor,
    config: TokenBatchConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Prepare token-index batches for the current MLP encoder VAE.

    Args:
        batch: Token-index tensor with shape ``(size_b, size_s)``.
        config: Training config with ``size_v`` and ``device`` attributes.

    Returns:
        Tuple of ``model_input``, ``batch_x`` and ``target_tokens``. The
        ``model_input`` tensor is flattened to shape ``(size_b, size_s * size_v)``,
        ``batch_x`` keeps shape ``(size_b, size_s, size_v)`` for reconstruction
        loss, and ``target_tokens`` keeps token indices on the training device.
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

    Args:
        name: Registry name from ``data.preprocessing.batch_adapter``. ``None``,
            ``"none"`` and an empty string mean batches are already prepared.

    Returns:
        Batch adapter callable, or ``None`` for prepared batches.

    Raises:
        ValueError: If ``name`` does not match a registered adapter.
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

    Args:
        path_data: Path to the representation ``.npz`` file.
        seed: Random seed used when split indices are not present in the file.
        data_format: Persisted representation format. Currently only
            ``"token_indices_npz"`` is supported.
        representation_key: Name of the array containing token-index data.
        split_source: Whether to read splits from file, create them or do either.
        train_ratio: Training-set fraction used when creating split indices.
        valid_ratio: Validation-set fraction used when creating split indices.

    Returns:
        Loaded token-index tensors and metadata needed for training.

    Raises:
        KeyError: If no supported representation array is present.
        ValueError: If the representation array does not have shape
            ``(size_b, size_s)``.
    """
    # check that the data format is supported
    if data_format != "token_indices_npz":
        raise ValueError(
            f"Unsupported data format {data_format!r}. "
            "Supported formats: token_indices_npz."
        )

    # load the data file and read the token indices, metadata, and split indices
    path = Path(path_data).expanduser()
    with np.load(path, allow_pickle=True) as payload:
        files = set(payload.files)
        token_indices = _read_token_indices(payload, representation_key)
        if token_indices.shape[0] == 0:
            raise ValueError("Representation file must contain at least one sample.")
        metadata = _read_metadata(payload)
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

    if files:
        print(f"Representation file: {path}")
    print(
        f"Tensor shape: {token_indices.shape} "
        f"(N, size_s={size_s}, size_v={size_v})",
        flush=True,
    )

    data = torch.as_tensor(token_indices, dtype=torch.long)
    data_train = data[indices_train]
    data_valid = data[indices_valid]
    data_test = data[indices_test]
    print(
        f"Train: {len(data_train)} | "
        f"Valid: {len(data_valid)} | "
        f"Test: {len(data_test)}"
    )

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
    if representation_key and representation_key != "auto":
        if representation_key in payload.files:
            return _validate_token_indices(np.asarray(payload[representation_key]))
        if representation_key != "token_indices":
            raise KeyError(
                f"Representation file does not contain {representation_key!r}."
            )

    for key in ("token_indices", "representations", "data"):
        if key in payload.files:
            return _validate_token_indices(np.asarray(payload[key]), key=key)
    raise KeyError(
        "Representation file must contain one of: "
        "'token_indices', 'representations' or 'data'."
    )


def _validate_token_indices(
    token_indices: np.ndarray,
    key: str = "representation_key",
) -> np.ndarray:
    if token_indices.ndim != 2:
        raise ValueError(
            f"Expected {key!r} to have shape (size_b, size_s); "
            f"got {token_indices.shape}."
        )
    return token_indices


def _read_metadata(payload) -> dict[str, np.ndarray]:
    metadata = {}
    for key in ("smiles", "selfies", "names"):
        if key in payload.files:
            metadata[key] = np.asarray(payload[key])
    return metadata


def _read_unique_symbols(payload) -> list[str]:
    if "unique_symbols" not in payload.files:
        return []
    return [str(symbol) for symbol in np.asarray(payload["unique_symbols"]).tolist()]


def _read_size_v(
    payload,
    unique_symbols: list[str],
    token_indices: np.ndarray,
) -> int:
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
    split_keys = ("train_indices", "valid_indices", "test_indices")
    split_exists = all(key in payload.files for key in split_keys)
    if source == "file" and not split_exists:
        raise KeyError("Split source is 'file', but split indices are missing.")
    if source not in {"file", "create", "file_or_create"}:
        raise ValueError(
            "data.split.source must be one of: 'file', 'create', 'file_or_create'."
        )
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
    indices_valid = indices[num_train:num_train + num_valid]
    indices_test = indices[num_train + num_valid:]
    return indices_train.tolist(), indices_valid.tolist(), indices_test.tolist()


def _read_index_list(payload, key: str) -> list[int]:
    return np.asarray(payload[key], dtype=np.int64).tolist()


def _validate_split_indices(
    indices_train: list[int],
    indices_valid: list[int],
    indices_test: list[int],
    num_samples: int,
) -> None:
    if not indices_train:
        raise ValueError("Training split must contain at least one sample.")

    for split_name, split_indices in (
        ("train_indices", indices_train),
        ("valid_indices", indices_valid),
        ("test_indices", indices_test),
    ):
        invalid = [
            index
            for index in split_indices
            if index < 0 or index >= num_samples
        ]
        if invalid:
            raise ValueError(
                f"{split_name} contains indices outside [0, {num_samples}): "
                f"{invalid[:5]}"
            )


def _read_symbol_to_index(
    payload,
    unique_symbols: list[str],
) -> dict[str, int]:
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
