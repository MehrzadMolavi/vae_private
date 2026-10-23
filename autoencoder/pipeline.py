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
from autoencoder.trainer import AutoencoderTrainer, AutoencoderTrainingConfig, set_seed
from config import ExperimentSettings, resolve_device


DEFAULT_LATENT_OUTPUT_DIR = Path("practice") / "latent"


@dataclass
class AutoencoderDatasetBundle:
    """Data and metadata loaded from a representation ``.npz`` file."""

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


@dataclass
class AutoencoderPipelineResult:
    """Summary and artifacts produced by an autoencoder training run."""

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

    Args:
        settings: Loaded experiment settings.
        dataset: Prepared autoencoder dataset bundle.
        batch_adapter: Optional callable that converts raw dataloader batches
            into model input, reconstruction target and target tokens.
        path_latent_output: Optional path for saved latent embeddings. If omitted,
            the path is derived from the run name.
        save_latents: Whether to encode all samples and save latent embeddings.
        path_source_data: Optional source data path stored in latent-output metadata.

    Returns:
        Training summary, trained model, history, and artifact paths.
    """
    device = resolve_device(settings.runtime.device)
    set_seed(settings.runtime.seed)

    print("Device:", device)
    print("Run name:", settings.run_name)
    print("Seed:", settings.runtime.seed)

    #
    # Prepare pytorch data loaders for training and validation
    #
    train_loader = DataLoader(
        dataset.data_train,
        batch_size=settings.training.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        dataset.data_valid,
        batch_size=settings.training.batch_size,
    )

    #
    # Build the autoencoder model from the params and dataset dimensions
    #
    model_params = dict(settings.autoencoder.params)
    model_params.update(
        size_x=dataset.size_s * dataset.size_v,
        size_output=dataset.size_v,
        size_s=dataset.size_s,
    )
    # this returns an instance of autoencoder.base.BaseAutoencoder
    model = build_autoencoder_model(
        settings.autoencoder.model_name,
        **model_params,
    ).to(device)

    #
    # Train the model and save the checkpoint
    #
    training_config = AutoencoderTrainingConfig(
        size_s=dataset.size_s,
        size_v=dataset.size_v,
        num_epochs=settings.training.num_epochs,
        lr_enc=settings.training.lr_enc,
        lr_dec=settings.training.lr_dec,
        kld_alpha=settings.training.kld_alpha,
        device=device,
        log_dir=settings.tensorboard_log_dir,
    )
    # this returns an instance of autoencoder.trainer.AutoencoderTrainingResult
    training_result = AutoencoderTrainer(
        model,
        training_config,
        batch_adapter=batch_adapter,
    ).fit(
        train_loader,
        val_loader,
    )
    model = training_result.model
    history = training_result.history

    save_autoencoder_checkpoint(
        model=model,
        path_checkpoint=settings.paths.path_model_save,
        tokenizer={
            "unique_symbols": dataset.unique_symbols,
            "symbol_to_index": dataset.symbol_to_index,
            "size_s": dataset.size_s,
            "size_v": dataset.size_v,
        },
        configs={
            "experiment": settings,
            "training": training_config,
        },
        metadata={
            "run_name": settings.run_name,
            "path_source_data": path_source_data,
        },
    )

    #
    # Encode all samples and save latent embeddings if requested
    #
    path_latent_resolved = None
    if save_latents:
        path_latent_resolved = str(
            path_latent_output
            if path_latent_output is not None
            else path_default_latent_output(settings.run_name)
        )
        embeddings = encode_all_representations(
            model,
            dataset.data,
            size_v=dataset.size_v,
            device=device,
            batch_size=settings.training.batch_size,
            batch_adapter=batch_adapter,
            batch_config=training_config,
        )
        print(f"Latent matrix: {embeddings.shape}")
        save_latent_outputs(
            path_latent_resolved,
            embeddings,
            metadata=dataset.metadata,
            path_source_data=path_source_data,
            run_name=settings.run_name,
        )

    return AutoencoderPipelineResult(
        settings=settings,
        model=model,
        history=history,
        path_model_save=settings.paths.path_model_save,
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

    Args:
        model: Trained autoencoder model.
        data: Token-index tensor with shape ``(size_b, size_s)``.
        size_v: Vocabulary size.
        device: Torch device used for model inference.
        batch_size: Number of rows to encode at a time.
        batch_adapter: Optional adapter used to prepare raw batches for the model.
        batch_config: Config object passed to ``batch_adapter``.

    Returns:
        Latent embeddings as a NumPy array with shape ``(size_b, size_z)``.
    """
    model.eval()
    embeddings = []
    loader = DataLoader(data, batch_size=batch_size)
    adapter_config = (
        _EncodingBatchConfig(size_v=size_v, device=device)
        if batch_config is None
        else batch_config
    )
    with torch.no_grad():
        for batch in loader:
            model_input = _model_input_for_encoding(
                batch,
                batch_adapter,
                adapter_config,
                device,
            )
            embedding = model.get_embedding(model_input)
            embeddings.append(embedding.detach().cpu())
    if not embeddings:
        return np.empty((0, model.size_z), dtype=np.float32)
    return torch.cat(embeddings, dim=0).numpy()


def save_latent_outputs(
    path: str | Path,
    embeddings: np.ndarray,
    metadata: dict[str, np.ndarray] | None = None,
    path_source_data: str | Path | None = None,
    run_name: str | None = None,
) -> None:
    """Save latent embeddings and available sample metadata to ``.npz``.

    Args:
        path: Destination ``.npz`` path.
        embeddings: Latent embedding matrix.
        metadata: Optional sample metadata loaded from the representation file.
        path_source_data: Optional path of the representation file used for training.
        run_name: Optional run name stored for traceability.
    """
    _ensure_parent_dir(path)
    payload: dict[str, Any] = {"embeddings": np.asarray(embeddings)}
    if metadata is not None:
        payload.update(metadata)
    if path_source_data is not None:
        payload["path_source_data"] = np.asarray(str(path_source_data))
    if run_name is not None:
        payload["run_name"] = np.asarray(run_name)
    np.savez_compressed(path, **payload)
    print(f"Latent outputs saved to {path}")


def save_autoencoder_checkpoint(
    model: BaseAutoencoder,
    path_checkpoint: str | Path,
    *,
    tokenizer: Mapping[str, Any] | None = None,
    configs: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Save an autoencoder checkpoint with model-owned architecture metadata.

    Args:
        model: Trained autoencoder model.
        path_checkpoint: Destination checkpoint path.
        tokenizer: Optional tokenizer or vocabulary metadata.
        configs: Optional run, data, model, or training configuration objects.
        metadata: Optional free-form run metadata.
    """
    _ensure_parent_dir(path_checkpoint)
    model_config = _to_checkpoint_value(model.checkpoint_config())
    checkpoint: dict[str, Any] = {
        "model": {
            "architecture": model.architecture_name,
            "config": model_config,
            "state_dict": model.state_dict(),
        },
        "configs": _to_checkpoint_value(configs or {}),
        "metadata": _to_checkpoint_value(metadata or {}),
    }
    if tokenizer is not None:
        checkpoint["tokenizer"] = _to_checkpoint_value(tokenizer)

    torch.save(checkpoint, path_checkpoint)
    print(f"Model saved to {path_checkpoint}")


def path_default_latent_output(run_name: str) -> Path:
    """Return the default latent-output path for a run name."""
    return DEFAULT_LATENT_OUTPUT_DIR / f"latent_{run_name}.npz"


@dataclass(frozen=True)
class _EncodingBatchConfig:
    size_v: int
    device: Any


def _model_input_for_encoding(
    batch: Any,
    batch_adapter,
    batch_config: Any,
    device,
) -> torch.Tensor:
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
    parent = Path(path).expanduser().parent
    if str(parent) not in {"", "."}:
        parent.mkdir(parents=True, exist_ok=True)


def _to_checkpoint_value(value: Any) -> Any:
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
            str(key): _to_checkpoint_value(item)
            for key, item in value.items()
            if item is not None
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
    "save_autoencoder_checkpoint",
    "save_latent_outputs",
    "train_autoencoder",
]
