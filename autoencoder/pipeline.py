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
        Destination or source latent NPZ file, depending on the operation.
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
        Optional path for saved latent embeddings. If omitted, the path is derived from the
        run name.
        Default: ``None``.
    save_latents : bool, optional
        Whether to encode all samples and save latent embeddings.
        Default: ``True``.
    path_source_data : str | Path | None, optional
        Optional source data path stored in latent-output metadata.
        Default: ``None``.

    Returns
    -------
    AutoencoderPipelineResult
        Training summary, trained model, history, and artifact paths.
    """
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
        device=device,
        log_dir=settings.tensorboard_log_dir,
    )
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
        path_checkpoint=settings.path_model_save,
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
    model.eval()
    embeddings = []
    loader = DataLoader(data, batch_size=batch_size)
    adapter_config = (
        _EncodingBatchConfig(size_v=size_v, device=device) if batch_config is None else batch_config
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

    Parameters
    ----------
    path : str | Path
        Destination ``.npz`` path.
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

    Returns
    -------
    None
        Writes the compressed NPZ archive containing embeddings and available metadata.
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
    None
        Writes the nested model, configuration, tokenizer, and metadata checkpoint using
        torch.save.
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
    """Return the default latent-output path for a run name.

    Parameters
    ----------
    run_name : str
        Label identifying a run in artifact names and metadata.

    Returns
    -------
    pathlib.Path
        Default NPZ path under practice/latent/ for the run label.
    """
    return DEFAULT_LATENT_OUTPUT_DIR / f"latent_{run_name}.npz"


@dataclass(frozen=True)
class _EncodingBatchConfig:
    """Settings for _EncodingBatchConfig.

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
        Input or output filesystem path. Relative paths use the current working directory.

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
    recursively.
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
    "save_autoencoder_checkpoint",
    "save_latent_outputs",
    "train_autoencoder",
]
