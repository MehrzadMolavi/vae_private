"""Source-level pipeline for training autoencoders from prepared objects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from autoencoder.base import BaseAutoencoder
from autoencoder.models import build_autoencoder_model
from autoencoder.inference import model_fingerprint
from autoencoder.trainer import AutoencoderTrainer, AutoencoderTrainingConfig, set_seed
from autoencoder.tokens import tokenizer_metadata, validate_tokenizer
from config import ExperimentSettings, resolve_device


DEFAULT_LATENT_OUTPUT_DIR = Path("latents")


@dataclass
class AutoencoderDatasetBundle:
    """Data and metadata loaded from a representation ``.npz`` file.

    Parameters
    ----------
    data : torch.Tensor
        Input representations and, for a dataset bundle, the associated vocabulary and split
        metadata.
    data_train : torch.Tensor
        Training rows selected from the complete representation tensor.
    data_valid : torch.Tensor
        Validation rows selected from the complete representation tensor.
    data_test : torch.Tensor
        Held-out test rows selected from the complete representation tensor. The supplied
        training pipeline does not evaluate this subset.
    indices_train : list[int]
        Row indices selected for the training subset.
    indices_valid : list[int]
        Row indices selected for the validation subset.
    indices_test : list[int]
        Row indices selected for the test subset.
    size_s : int
        Number of sequence positions decoded per sample.
    size_v : int
        Number of real vocabulary symbols. The padding index equals this value.
    unique_symbols : list[str]
        Ordered vocabulary symbols; each position defines that symbol's integer index.
    symbol_to_index : dict[str, int]
        Mapping from SELFIES token strings to integer vocabulary indices.
    metadata : dict[str, np.ndarray], optional
        Optional molecular metadata aligned row-for-row with the representation matrix.
    """

    data: torch.Tensor
    data_train: torch.Tensor
    data_valid: torch.Tensor
    data_test: torch.Tensor
    indices_train: list[int]
    indices_valid: list[int]
    indices_test: list[int]
    size_s: int
    size_v: int
    unique_symbols: list[str]
    symbol_to_index: dict[str, int]
    metadata: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def tokenizer(self):
        return tokenizer_metadata(self.unique_symbols, self.size_s)


@dataclass
class AutoencoderPipelineResult:
    """Summary and artifacts produced by an autoencoder training run.

    Parameters
    ----------
    settings : ExperimentSettings
        Parsed ExperimentSettings used to construct data/model/trainer objects.
    model : BaseAutoencoder
        Composed autoencoder implementing the BaseAutoencoder interface.
    history : dict[str, list[float | int]]
        Recorded epoch, loss, reporting epoch, training quality, and validation quality
        series.
    path_model_save : str
        Destination model checkpoint path.
    path_latent_output : str | None
        Destination of the saved latent NPZ file, or None when latent export was skipped.
    run_name : str
        Label identifying a run in artifact names and metadata.
    num_samples : int
        Number of rows in the complete representation matrix.
    size_s : int
        Number of sequence positions decoded per sample.
    size_v : int
        Number of real vocabulary symbols. The padding index equals this value.
    """

    settings: ExperimentSettings
    model: BaseAutoencoder
    history: dict[str, list[float | int]]
    path_model_save: str
    path_latent_output: str | None
    run_name: str
    num_samples: int
    size_s: int
    size_v: int


def train_autoencoder(
    settings: ExperimentSettings,
    dataset: AutoencoderDatasetBundle,
    batch_adapter=None,
    path_latent_output: str | Path | None = None,
    save_latents: bool = True,
    path_source_data: str | Path | None = None,
) -> AutoencoderPipelineResult:
    """Train the configured autoencoder from prepared settings and data.

    Parameters
    ----------
    settings : ExperimentSettings
        Loaded experiment settings.
    dataset : AutoencoderDatasetBundle
        Prepared autoencoder dataset bundle.
    batch_adapter : object, optional
        Optional callable that converts raw dataloader batches into model input,
        reconstruction target and target tokens.
        Default: ``None``.
    path_latent_output : str | Path | None, optional
        Destination ``.npz`` path for the latent embeddings. The string ``'def'`` uses
        ``latents/{run_name}.npz``. Only used when ``save_latents`` is True and must then be
        a real path or ``'def'`` (the CLI passes ``settings.path_latent_output``). It must
        end in ``.npz`` and differ from the checkpoint and source-data paths.
        Default: ``None``.
    save_latents : bool, optional
        Whether to encode all samples and save latent embeddings. The CLI sets this to False
        when ``paths.path_latent_output`` is null.
        Default: ``True``.
    path_source_data : str | Path | None, optional
        Optional source data path stored in the checkpoint and latent-output metadata, and
        protected from being overwritten by the latent output.
        Default: ``None``.

    Returns
    -------
    AutoencoderPipelineResult
        Training summary, trained model, history, and artifact paths. The checkpoint is
        written to ``settings.path_model_save``.

    Raises
    ------
    ValueError
        If the latent output does not end in ``.npz`` or would overwrite the checkpoint or
        source data.
    """
    path_latent_resolved = str(
        path_latent_output if path_latent_output != 'def' else path_default_latent_output(settings.run_name)
    ) if save_latents else None
    if path_latent_resolved is not None:
        latent_path = Path(path_latent_resolved).expanduser()
        if latent_path.suffix != ".npz":
            raise ValueError("Latent output must end in .npz")
        protected = {Path(settings.path_model_save).expanduser().resolve()}
        if path_source_data is not None:
            protected.add(Path(path_source_data).expanduser().resolve())
        if latent_path.resolve() in protected:
            raise ValueError("Latent output must differ from the checkpoint and representation input paths")
    device = resolve_device(settings.device)
    set_seed(settings.seed)

    print("Device:", device)
    print("Run name:", settings.run_name)
    print("Seed:", settings.seed)

    train_loader = DataLoader(
        dataset.data_train,
        batch_size=settings.training.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        dataset.data_valid,
        batch_size=settings.training.batch_size,
    )
    # The test split is only monitored (TensorBoard); it never drives model selection.
    test_loader = (
        DataLoader(dataset.data_test, batch_size=settings.training.batch_size)
        if len(dataset.data_test) else None
    )

    model_params = dict(settings.autoencoder.params)
    model_params.update(
        size_x=dataset.size_s * dataset.size_v,
        size_output=dataset.size_v,
        size_s=dataset.size_s,
    )
    model = build_autoencoder_model(
        settings.autoencoder.model_name,
        **model_params,
    ).to(device)

    training_config = AutoencoderTrainingConfig(
        size_s=dataset.size_s,
        size_v=dataset.size_v,
        num_epochs=settings.training.num_epochs,
        lr_enc=settings.training.lr_enc,
        lr_dec=settings.training.lr_dec,
        kld_alpha=settings.training.kld_alpha,
        kld_warmup_epochs=settings.training.kld_warmup_epochs,
        kld_cycle_epochs=settings.training.kld_cycle_epochs,
        device=device,
        log_dir=settings.tensorboard_log_dir,
        eos_index=dataset.tokenizer["eos_index"],
        symbols=dataset.unique_symbols,
    )
    training_result = AutoencoderTrainer(
        model,
        training_config,
        batch_adapter=batch_adapter,
    ).fit(
        train_loader,
        val_loader,
        test_loader,
    )
    model = training_result.model
    history = training_result.history

    fingerprint = save_autoencoder_checkpoint(
        model=model,
        path_checkpoint=settings.path_model_save,
        tokenizer=dataset.tokenizer,
        configs={
            "experiment": settings,
            "training": training_config,
        },
        metadata={
            "run_name": settings.run_name,
            "path_source_data": path_source_data,
            "history": history,
            "best_epoch": training_result.best_epoch,
            "best_valid_quality": training_result.best_valid_quality,
            "evaluation_mode": "mean",
        },
    )

    if save_latents:
        statistics = encode_latent_statistics(
            model,
            dataset.data,
            size_v=dataset.size_v,
            device=device,
            batch_size=settings.training.batch_size,
            batch_adapter=batch_adapter,
            batch_config=training_config,
        )
        print(f"Latent matrix: {statistics['embeddings'].shape}")
        save_latent_outputs(
            path_latent_resolved,
            statistics["embeddings"],
            metadata=dataset.metadata,
            path_source_data=path_source_data,
            run_name=settings.run_name,
            statistics={key: value for key, value in statistics.items() if key != "embeddings"},
            split_indices={
                "train": dataset.indices_train,
                "valid": dataset.indices_valid,
                "test": dataset.indices_test,
            },
            tokenizer=dataset.tokenizer,
            fingerprint=fingerprint,
            path_checkpoint=settings.path_model_save,
            architecture=model.architecture_name,
        )

    return AutoencoderPipelineResult(
        settings=settings,
        model=model,
        history=history,
        path_model_save=settings.path_model_save,
        path_latent_output=path_latent_resolved,
        run_name=settings.run_name,
        num_samples=len(dataset.data),
        size_s=dataset.size_s,
        size_v=dataset.size_v,
    )


def encode_all_representations(
    model: BaseAutoencoder,
    data: torch.Tensor,
    size_v: int,
    device,
    batch_size: int,
    batch_adapter=None,
    batch_config: Any | None = None,
) -> np.ndarray:
    """Encode all representations with the trained autoencoder.

    Parameters
    ----------
    model : BaseAutoencoder
        Trained autoencoder model.
    data : torch.Tensor
        Token-index tensor with shape ``(size_b, size_s)``.
    size_v : int
        Vocabulary size.
    device : str or torch.device
        Torch device used for model inference.
    batch_size : int
        Number of rows to encode at a time.
    batch_adapter : object, optional
        Optional adapter used to prepare raw batches for the model.
        Default: ``None``.
    batch_config : Any | None, optional
        Config object passed to ``batch_adapter``.
        Default: ``None``.

    Returns
    -------
    np.ndarray
        Latent embeddings as a NumPy array with shape ``(size_b, size_z)``.
    """
    return encode_latent_statistics(
        model, data, size_v, device, batch_size, batch_adapter, batch_config
    )["embeddings"]


def encode_latent_statistics(
    model: BaseAutoencoder,
    data: torch.Tensor,
    size_v: int,
    device,
    batch_size: int,
    batch_adapter=None,
    batch_config: Any | None = None,
) -> dict[str, np.ndarray]:
    """Export stable embeddings and available Gaussian parameters in input-row order.

    Encoder sampling does not alter the caller's RNG state. Model mode is restored even
    if inference fails. Deterministic architectures need not provide Gaussian parameters.

    Parameters
    ----------
    model : BaseAutoencoder
        Trained autoencoder model.
    data : torch.Tensor
        Token-index tensor with shape ``(size_b, size_s)``.
    size_v : int
        Vocabulary size, used by the default batch preparation.
    device : str or torch.device
        Torch device used for model inference.
    batch_size : int
        Number of rows to encode at a time; must be a positive integer.
    batch_adapter : object, optional
        Optional adapter used to prepare raw batches for the model.
        Default: ``None``.
    batch_config : Any | None, optional
        Config object passed to ``batch_adapter``. None builds one from ``size_v`` and
        ``device``.
        Default: ``None``.

    Returns
    -------
    dict[str, np.ndarray]
        ``embeddings`` plus ``mu`` and ``log_var`` when the encoder provides them, each with
        shape ``(size_b, size_z)``. An empty input returns only an empty ``embeddings``.

    Raises
    ------
    ValueError
        If ``batch_size`` is invalid or the encoder outputs are non-finite, not matrices, or
        inconsistent across batches.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    device = torch.device(device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    was_training = model.training
    collected = {}
    adapter_config = _EncodingBatchConfig(size_v=size_v, device=device) if batch_config is None else batch_config
    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            for batch in DataLoader(data, batch_size=batch_size):
                model_input = _model_input_for_encoding(batch, batch_adapter, adapter_config, device)
                encoded = model.encode(model_input)
                values = {"embeddings": encoded.embedding}
                values.update({key: encoded.aux[key] for key in ("mu", "log_var") if key in encoded.aux})
                if collected and set(values) != set(collected):
                    raise ValueError("Encoder statistics must be consistent across batches")
                for key, value in values.items():
                    if value.ndim != 2 or value.shape[0] != model_input.shape[0] or not torch.isfinite(value).all():
                        raise ValueError(f"Encoder {key} must be a finite matrix with one row per input")
                    if value.shape != encoded.embedding.shape:
                        raise ValueError(f"Encoder {key} must match the embedding dimensions")
                    collected.setdefault(key, []).append(value.detach().cpu())
    finally:
        model.train(was_training)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
    if not collected:
        return {"embeddings": np.empty((0, model.size_z), dtype=np.float32)}
    return {key: torch.cat(values).numpy() for key, values in collected.items()}


def save_latent_outputs(
    path: str | Path,
    embeddings: np.ndarray,
    metadata: dict[str, np.ndarray] | None = None,
    path_source_data: str | Path | None = None,
    run_name: str | None = None,
    *,
    statistics: Mapping[str, np.ndarray] | None = None,
    split_indices: Mapping[str, list[int]] | None = None,
    tokenizer: Mapping[str, Any] | None = None,
    fingerprint: str | None = None,
    path_checkpoint: str | Path | None = None,
    architecture: str | None = None,
) -> None:
    """Save latent embeddings and available sample metadata to ``.npz``.

    Parameters
    ----------
    path : str | Path
        Destination ``.npz`` path; parent directories are created.
    embeddings : np.ndarray
        Latent embedding matrix.
    metadata : dict[str, np.ndarray] | None, optional
        Optional sample metadata loaded from the representation file.
        Default: ``None``.
    path_source_data : str | Path | None, optional
        Optional path of the representation file used for training.
        Default: ``None``.
    run_name : str | None, optional
        Optional run name stored for traceability.
        Default: ``None``.
    statistics : Mapping[str, np.ndarray] | None, optional
        Available mu and log_var matrices, each matching embeddings.
    split_indices : Mapping[str, list[int]] | None, optional
        Disjoint train/valid/test row IDs, used to save aligned split labels.
    tokenizer : Mapping[str, Any] | None, optional
        Ordered unique_symbols and size_s/size_v dimensions.
    fingerprint : str | None, optional
        Fingerprint identifying the model weights used for these latent rows.
    path_checkpoint, architecture : optional
        Saved model path and registered architecture name for provenance.

    Returns
    -------
    None
        Writes the compressed NPZ archive containing embeddings and available metadata.

    Raises
    ------
    ValueError
        If the path does not end in ``.npz``, the embeddings are not a finite nonempty
        matrix, or metadata, statistics or split indices are malformed.
    """
    path = Path(path).expanduser()
    if path.suffix != ".npz":
        raise ValueError("Latent output must end in .npz")
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or min(embeddings.shape) < 1 or embeddings.dtype.kind not in "iuf" or not np.isfinite(embeddings).all():
        raise ValueError("embeddings must be a finite nonempty matrix")
    payload: dict[str, Any] = {
        "format_version": np.asarray(2), "embeddings": embeddings,
        "row_indices": np.arange(len(embeddings), dtype=np.int64),
    }
    reserved = {"embeddings", "mu", "log_var", "row_indices", "split", "model_fingerprint", "run_name", "format_version", "path_source_data", "path_checkpoint", "architecture", "unique_symbols", "size_s", "size_v", "tokenizer_version", "eos_index", "padding_index"}
    for key, values in (metadata or {}).items():
        values = np.asarray(values)
        if key in reserved or values.ndim != 1 or len(values) != len(embeddings):
            raise ValueError(f"Metadata {key!r} must be an unreserved array with one value per latent row")
        payload[key] = values.astype(str) if values.dtype.kind == "O" else values
    for key, values in (statistics or {}).items():
        values = np.asarray(values)
        if key not in {"mu", "log_var"} or values.shape != embeddings.shape or not np.isfinite(values).all():
            raise ValueError("Latent statistics must be finite mu/log_var arrays matching embeddings")
        payload[key] = values
    if split_indices is not None:
        labels = np.full(len(embeddings), "unassigned", dtype="<U10")
        for name, indices in split_indices.items():
            indices = np.asarray(indices)
            if name not in {"train", "valid", "test"} or indices.ndim != 1:
                raise ValueError("Invalid latent split definition")
            if not indices.size:
                continue
            if not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0) or np.any(indices >= len(embeddings)):
                raise ValueError("Latent split indices must be integers within the dataset")
            if len(np.unique(indices)) != len(indices) or np.any(labels[indices] != "unassigned"):
                raise ValueError("Latent split indices must be unique and disjoint")
            labels[indices] = name
            payload[f"{name}_indices"] = indices
        payload["split"] = labels
    if tokenizer is not None:
        validate_tokenizer(tokenizer)
        payload["unique_symbols"] = np.asarray(tokenizer["unique_symbols"], dtype=str)
        payload["size_s"] = np.asarray(tokenizer["size_s"])
        payload["size_v"] = np.asarray(tokenizer["size_v"])
        endings = tokenizer_metadata(tokenizer["unique_symbols"], tokenizer["size_s"])
        for key in ("tokenizer_version", "eos_index", "padding_index"):
            if endings[key] is not None:
                payload[key] = np.asarray(endings[key])
    if fingerprint is not None:
        payload["model_fingerprint"] = np.asarray(fingerprint)
    if path_checkpoint is not None:
        payload["path_checkpoint"] = np.asarray(str(path_checkpoint))
    if architecture is not None:
        payload["architecture"] = np.asarray(architecture)
    if path_source_data is not None:
        payload["path_source_data"] = np.asarray(str(path_source_data))
    if run_name is not None:
        payload["run_name"] = np.asarray(run_name)
    _ensure_parent_dir(path)
    np.savez_compressed(path, **payload)
    print(f"Latent outputs saved to {path}")


def save_autoencoder_checkpoint(
    model: BaseAutoencoder,
    path_checkpoint: str | Path,
    *,
    tokenizer: Mapping[str, Any] | None = None,
    configs: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save an autoencoder checkpoint with model-owned architecture metadata.

    Parameters
    ----------
    model : BaseAutoencoder
        Trained autoencoder model.
    path_checkpoint : str | Path
        Destination checkpoint path.
    tokenizer : Mapping[str, Any] | None, optional
        Optional tokenizer or vocabulary metadata.
        Default: ``None``.
    configs : Mapping[str, Any] | None, optional
        Optional run, data, model, or training configuration objects.
        Default: ``None``.
    metadata : Mapping[str, Any] | None, optional
        Optional free-form run metadata.
        Default: ``None``.

    Returns
    -------
    str
        Fingerprint of the saved architecture and weights, also stored in the checkpoint.
    """
    path_checkpoint = Path(path_checkpoint).expanduser()
    _ensure_parent_dir(path_checkpoint)
    model_config = _to_checkpoint_value(model.checkpoint_config())
    fingerprint = model_fingerprint(model)
    checkpoint: dict[str, Any] = {
        "model": {
            "architecture": model.architecture_name,
            "config": model_config,
            "state_dict": model.state_dict(),
            "fingerprint": fingerprint,
        },
        "configs": _to_checkpoint_value(configs or {}),
        "metadata": _to_checkpoint_value(metadata or {}),
    }
    if tokenizer is not None:
        validate_tokenizer(tokenizer)
        saved_tokenizer = {**tokenizer_metadata(tokenizer["unique_symbols"], tokenizer["size_s"]), **tokenizer}
        checkpoint["tokenizer"] = _to_checkpoint_value(saved_tokenizer)

    torch.save(checkpoint, path_checkpoint)
    print(f"Model saved to {path_checkpoint}")
    return fingerprint


def path_default_latent_output(run_name: str) -> Path:
    """Return the default latent-output path for a run name.

    Parameters
    ----------
    run_name : str
        Label identifying a run in artifact names and metadata.

    Returns
    -------
    pathlib.Path
        Default NPZ path under latents/ for the run label.
    """
    return DEFAULT_LATENT_OUTPUT_DIR / f"{run_name}.npz"


@dataclass(frozen=True)
class _EncodingBatchConfig:
    """Minimal batch-adapter configuration used when encoding without a training config.

    Parameters
    ----------
    size_v : int
        Number of real vocabulary symbols. The padding index equals this value.
    device : Any
        PyTorch device or device label. The label auto selects CUDA, then MPS, then CPU.
    """

    size_v: int
    device: Any


def _model_input_for_encoding(
    batch: Any,
    batch_adapter,
    batch_config: Any,
    device,
) -> torch.Tensor:
    """Prepare a loader batch for latent inference.

    Parameters
    ----------
    batch : Any
        Raw loader batch, or a prepared (model_input, target, target_tokens) triple when no
        adapter is provided.
    batch_adapter : object
        Callable that converts a loader batch into model input, reconstruction targets, and
        optional target tokens.
    batch_config : Any
        Training or encoding settings passed to the batch adapter.
    device : str or torch.device
        PyTorch device or device label. The label auto selects CUDA, then MPS, then CPU.

    Returns
    -------
    torch.Tensor
        Prepared encoder input moved to the requested device.
    """
    if batch_adapter is None:
        if not isinstance(batch, (tuple, list)) or len(batch) != 3:
            raise TypeError(
                "Encoding requires either a batch_adapter or batches shaped as "
                "(model_input, target, target_tokens)."
            )
        model_input = batch[0]
    else:
        model_input, _, _ = batch_adapter(batch, batch_config)
    return model_input.to(device)


def _ensure_parent_dir(path: str | Path) -> None:
    """Create the destination file's parent directory.

    Parameters
    ----------
    path : str | Path
        Destination file path. Relative paths use the current working directory.

    Returns
    -------
    None
        Creates missing parent directories; does not create the file itself.
    """
    parent = Path(path).expanduser().parent
    if str(parent) not in {"", "."}:
        parent.mkdir(parents=True, exist_ok=True)


def _to_checkpoint_value(value: Any) -> Any:
    """Convert configuration metadata into checkpoint-friendly values.

    Parameters
    ----------
    value : Any
        Value to validate or convert before constructing settings.

    Returns
    -------
    object
        Recursively converted value suitable for the checkpoint metadata.

    Notes
    -----
    Dataclasses become dictionaries; Path and torch.device become strings; NumPy scalar
    values become Python scalars. Nested mappings, tuples, and lists are handled
    recursively. Mapping entries whose value is None are dropped.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return _to_checkpoint_value(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _to_checkpoint_value(item) for key, item in value.items() if item is not None
        }
    if isinstance(value, tuple):
        return tuple(_to_checkpoint_value(item) for item in value)
    if isinstance(value, list):
        return [_to_checkpoint_value(item) for item in value]
    return value


__all__ = [
    "AutoencoderDatasetBundle",
    "AutoencoderPipelineResult",
    "path_default_latent_output",
    "encode_all_representations",
    "encode_latent_statistics",
    "save_autoencoder_checkpoint",
    "save_latent_outputs",
    "train_autoencoder",
]
