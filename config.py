"""YAML-backed configuration helpers for project workflows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


PATH_CONFIG_DEFAULT = Path(__file__).resolve().parent / "configs" / "autoencoder.yaml"


@dataclass(frozen=True)
class PathSettings:
    path_model_save: str


@dataclass(frozen=True)
class RuntimeSettings:
    seed: int
    device: str


@dataclass(frozen=True)
class DataPreprocessingSettings:
    batch_adapter: str | None


@dataclass(frozen=True)
class DataSplitSettings:
    source: str
    train_ratio: float
    valid_ratio: float


@dataclass(frozen=True)
class DataSettings:
    path: str
    format: str
    representation_key: str | None
    split: DataSplitSettings
    preprocessing: DataPreprocessingSettings


@dataclass(frozen=True)
class AutoencoderSettings:
    model_name: str
    params: dict[str, Any]

    @property
    def latent_dim(self) -> int | None:
        """Return the configured latent size when the selected model has one."""
        value = self.params.get("size_z")
        if value is None:
            return None
        return int(value)


@dataclass(frozen=True)
class TrainingSettings:
    batch_size: int
    num_epochs: int
    lr_enc: float
    lr_dec: float
    kld_alpha: float


@dataclass(frozen=True)
class DataWorkflowPathSettings:
    path_output: str
    path_xyz_dir: str | None


@dataclass(frozen=True)
class DataWorkflowRuntimeSettings:
    seed: int
    num_cores: int | None


@dataclass(frozen=True)
class DataWorkflowSettings:
    dataset: str
    run_name: str
    paths: DataWorkflowPathSettings
    runtime: DataWorkflowRuntimeSettings
    split: DataSplitSettings
    validate_roundtrip: bool


@dataclass(frozen=True)
class ExperimentSettings:
    data: DataSettings
    paths: PathSettings
    runtime: RuntimeSettings
    autoencoder: AutoencoderSettings
    training: TrainingSettings

    @property
    def run_name(self) -> str:
        return self.run_name_for(self.autoencoder.latent_dim)

    def run_name_for(self, latent_dim: int | None = None) -> str:
        kld_alpha = _format_run_value(self.training.kld_alpha)
        lr_enc = _format_run_value(self.training.lr_enc)
        model_label = self.autoencoder.model_name
        if latent_dim is not None:
            model_label = f"{model_label}_ld{_format_run_value(latent_dim)}"
        return (
            f"{model_label}"
            f"_ep{self.training.num_epochs}"
            f"_bs{self.training.batch_size}"
            f"_kld{kld_alpha}_lr{lr_enc}"
        )

    @property
    def tensorboard_log_dir(self) -> str:
        return f"./runs/{self.run_name}"

    def tensorboard_log_dir_for(self, latent_dim: int) -> str:
        return f"./runs/{self.run_name_for(latent_dim)}"


def load_config(path: str | Path | None = None) -> ExperimentSettings:
    """Load experiment settings from YAML."""
    path_config = Path(path) if path is not None else PATH_CONFIG_DEFAULT
    return _load_config_cached(str(path_config.expanduser().resolve()))


def load_data_config(path: str | Path) -> DataWorkflowSettings:
    """Load data-generation workflow settings from YAML."""
    path_config = Path(path)
    return _load_data_config_cached(str(path_config.expanduser().resolve()))


def resolve_device(device: str):
    """Resolve ``auto``, ``cpu``, ``cuda`` or ``mps`` to a ``torch.device``."""
    import torch

    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@lru_cache(maxsize=None)
def _load_config_cached(path: str) -> ExperimentSettings:
    raw = _read_yaml_mapping(Path(path))
    return _build_settings(raw)


@lru_cache(maxsize=None)
def _load_data_config_cached(path: str) -> DataWorkflowSettings:
    raw = _read_yaml_mapping(Path(path))
    return _build_data_workflow_settings(raw)


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        data = _read_simple_yaml_mapping(text)
    else:
        data = yaml.safe_load(text) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def _build_settings(raw: dict[str, Any]) -> ExperimentSettings:
    data = _as_mapping(raw.get("data", {}), "data")
    paths = raw.get("paths", {})
    runtime = raw.get("runtime", {})
    autoencoder = raw.get("autoencoder", {})
    training = raw.get("training", {})
    split = _as_mapping(data.get("split", {}), "data.split")
    preprocessing = _as_mapping(
        data.get("preprocessing", {}),
        "data.preprocessing",
    )

    return ExperimentSettings(
        data=DataSettings(
            path=str(
                data.get(
                    "path",
                    "./practice/representations/autoencoder_representations.npz",
                )
            ),
            format=str(data.get("format", "token_indices_npz")),
            representation_key=_optional_str(
                data.get("representation_key", "token_indices")
            ),
            split=DataSplitSettings(
                source=str(split.get("source", "file_or_create")),
                train_ratio=float(split.get("train_ratio", 0.8)),
                valid_ratio=float(split.get("valid_ratio", 0.1)),
            ),
            preprocessing=DataPreprocessingSettings(
                batch_adapter=_optional_str(
                    preprocessing.get(
                        "batch_adapter",
                        "token_index_batch_to_flat_one_hot",
                    )
                ),
            ),
        ),
        paths=PathSettings(
            path_model_save=str(
                paths.get("path_model_save", "./practice/autoencoder_model.pt")
            ),
        ),
        runtime=RuntimeSettings(
            seed=int(runtime.get("seed", 42)),
            device=str(runtime.get("device", "auto")),
        ),
        autoencoder=AutoencoderSettings(
            model_name=str(
                autoencoder.get("model", "mlp_encoder_gru_decoder_vae")
            ),
            params=_build_autoencoder_params(autoencoder),
        ),
        training=TrainingSettings(
            batch_size=int(training.get("batch_size", 256)),
            num_epochs=int(training.get("num_epochs", 100)),
            lr_enc=float(training.get("lr_enc", 0.001)),
            lr_dec=float(training.get("lr_dec", 0.001)),
            kld_alpha=float(training.get("kld_alpha", 1.0)),
        ),
    )


def _build_data_workflow_settings(raw: dict[str, Any]) -> DataWorkflowSettings:
    paths = _as_mapping(raw.get("paths", {}), "paths")
    runtime = _as_mapping(raw.get("runtime", {}), "runtime")
    split = _as_mapping(raw.get("split", {}), "split")
    validation = _as_mapping(raw.get("validation", {}), "validation")

    dataset = str(raw.get("dataset", "nhc"))
    seed = int(runtime.get("seed", 42))
    run_name = str(raw.get("run_name", f"{dataset}_seed{seed}"))
    num_cores = runtime.get("num_cores", None)

    return DataWorkflowSettings(
        dataset=dataset,
        run_name=run_name,
        paths=DataWorkflowPathSettings(
            path_output=str(
                paths.get(
                    "path_output",
                    "./practice/representations/nhc_ligand_representations.npz",
                )
            ),
            path_xyz_dir=_optional_str(paths.get("path_xyz_dir", "./practice/xyz/")),
        ),
        runtime=DataWorkflowRuntimeSettings(
            seed=seed,
            num_cores=None if num_cores is None else int(num_cores),
        ),
        split=DataSplitSettings(
            source=str(split.get("source", "create")),
            train_ratio=float(split.get("train_ratio", 0.8)),
            valid_ratio=float(split.get("valid_ratio", 0.1)),
        ),
        validate_roundtrip=bool(validation.get("roundtrip", True)),
    )


def _as_mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping.")
    return value


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _build_autoencoder_params(autoencoder: dict[str, Any]) -> dict[str, Any]:
    raw_params = autoencoder.get("params")
    if raw_params is None:
        params: dict[str, Any] = {
            "size_z": autoencoder.get("latent_dim", 16),
            "layers": autoencoder.get("layers", [256, 128, 64]),
            "activation": autoencoder.get("activation", "relu"),
            "num_layers": autoencoder.get("gru_stack", 1),
            "hidden_size": autoencoder.get("gru_neurons", 128),
        }
    elif isinstance(raw_params, dict):
        params = dict(raw_params)
    else:
        raise ValueError("autoencoder.params must be a YAML mapping.")

    _rename_param(params, old_name="latent_dim", new_name="size_z")
    _rename_param(params, old_name="gru_stack", new_name="num_layers")
    _rename_param(params, old_name="gru_neurons", new_name="hidden_size")
    return _normalize_autoencoder_params(params)


def _rename_param(params: dict[str, Any], old_name: str, new_name: str) -> None:
    if old_name in params and new_name not in params:
        params[new_name] = params.pop(old_name)


def _normalize_autoencoder_params(params: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(params)
    if "layers" in normalized:
        normalized["layers"] = _as_int_list(normalized["layers"])
    for key in (
        "size_z",
        "num_layers",
        "hidden_size",
        "size_output",
        "size_s",
        "size_x",
    ):
        if key in normalized and normalized[key] is not None:
            normalized[key] = int(normalized[key])
    return normalized


def _as_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    return [int(item) for item in value]


def _format_run_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _read_simple_yaml_mapping(text: str) -> dict[str, Any]:
    """Parse the small YAML subset used by project config files.

    This keeps the project runnable in environments where PyYAML is not
    installed. It supports nested mappings, inline or block lists and scalar
    values.
    """
    text = _inline_block_lists(text)
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if sep != ":":
            raise ValueError(f"Unsupported YAML line: {raw_line}")

        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        value = value.strip()
        if not value:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)

    return root


def _inline_block_lists(text: str) -> str:
    lines = text.splitlines()
    normalized: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        content = line.split("#", 1)[0].rstrip()
        if not content.strip() or not content.strip().endswith(":"):
            normalized.append(line)
            index += 1
            continue

        indent = len(content) - len(content.lstrip(" "))
        items: list[str] = []
        lookahead = index + 1
        while lookahead < len(lines):
            item_line = lines[lookahead]
            item_content = item_line.split("#", 1)[0].rstrip()
            if not item_content.strip():
                lookahead += 1
                continue
            item_indent = len(item_content) - len(item_content.lstrip(" "))
            item_text = item_content.strip()
            if item_indent <= indent or not item_text.startswith("- "):
                break
            items.append(item_text[2:].strip())
            lookahead += 1

        if items:
            normalized.append(f"{content} [{', '.join(items)}]")
            index = lookahead
        else:
            normalized.append(line)
            index += 1

    return "\n".join(normalized)


def _parse_scalar(value: str) -> Any:
    if value in {"null", "None", "~"}:
        return None
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item.strip()) for item in inner.split(",")]
    if (
        (value.startswith('"') and value.endswith('"'))
        or (value.startswith("'") and value.endswith("'"))
    ):
        return value[1:-1]

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value


__all__ = [
    "AutoencoderSettings",
    "PATH_CONFIG_DEFAULT",
    "DataWorkflowPathSettings",
    "DataWorkflowRuntimeSettings",
    "DataWorkflowSettings",
    "DataPreprocessingSettings",
    "DataSettings",
    "DataSplitSettings",
    "ExperimentSettings",
    "PathSettings",
    "RuntimeSettings",
    "TrainingSettings",
    "load_config",
    "load_data_config",
    "resolve_device",
]
