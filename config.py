"""Settings for the YAML files in configs/. Paths are relative to the working directory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import math
import yaml

from autoencoder.schedules import KLDWeightSchedule

PATH_CONFIG_DEFAULT = Path(__file__).resolve().parent / "configs" / "autoencoder.yaml"


@dataclass(frozen=True)
class DataSettings:
    """Describe a persisted token dataset and its preprocessing policy.

    Parameters
    ----------
    path : str, optional
        Path of the input representation NPZ file. Relative paths use the current working
        directory.
        Default: ``'dataset.npz'``.
    format : str, optional
        Persisted representation format; the current loader supports token_indices_npz.
        Default: ``'token_indices_npz'``.
    representation_key : str | None, optional
        NPZ key containing the integer token matrix. Automatic discovery accepts
        token_indices, representations, or data.
        Default: ``'token_indices'``.
    split_source : str, optional
        Use saved splits (file), create seeded splits (create), or prefer saved splits
        (file_or_create).
        Default: ``'file_or_create'``.
    train_ratio : float, optional
        Fraction assigned to training when creating splits. It must be positive.
        Default: ``0.8``.
    valid_ratio : float, optional
        Fraction assigned to validation; train_ratio + valid_ratio must be less than one.
        Default: ``0.1``.
    batch_adapter : str | None, optional
        Registered batch-adapter name, or None for already prepared batches. The YAML stores
        this name, not a Python callable.
        Default: ``'token_index_batch_to_flat_one_hot'``.
    """

    path: str = "dataset.npz"
    format: str = "token_indices_npz"
    representation_key: str | None = "token_indices"
    split_source: str = "file_or_create"
    train_ratio: float = 0.8
    valid_ratio: float = 0.1
    batch_adapter: str | None = "token_index_batch_to_flat_one_hot"


@dataclass(frozen=True)
class AutoencoderSettings:
    """Select an architecture and its constructor parameters.

    Parameters
    ----------
    model_name : str, optional
        Architecture name registered in AUTOENCODER_MODEL_REGISTRY.
        Default: ``'mlp_encoder_gru_decoder_vae'``.
    params : dict[str, Any], optional
        Constructor arguments for the selected architecture. Dataset dimensions are supplied
        by the pipeline.
    """

    model_name: str = "mlp_encoder_gru_decoder_vae"
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def latent_dim(self):
        """Return the selected model's configured latent size.

        Returns
        -------
        int or None
            Configured size_z, or None for architectures without that parameter.
        """
        return self.params.get("size_z")


@dataclass(frozen=True)
class TrainingSettings:
    """Configure batching and the VAE training objective.

    Parameters
    ----------
    batch_size : int, optional
        Number of samples processed per loader batch.
        Default: ``256``.
    num_epochs : int, optional
        Maximum number of training epochs.
        Default: ``100``.
    lr_enc : float, optional
        Learning rate for encoder parameters.
        Default: ``0.0001``.
    lr_dec : float, optional
        Learning rate for decoder parameters.
        Default: ``0.0001``.
    kld_alpha : float, optional
        Target nonnegative weight multiplying the Gaussian KL-divergence term.
        Default: ``1.0``.
    kld_warmup_epochs : int, optional
        Epochs to ramp from zero to kld_alpha; zero disables warmup.
        Default: ``0``.
    kld_cycle_epochs : int | None, optional
        Total length of each repeated ramp-and-hold cycle, or None for one warmup.
        Default: ``None``.
    """

    batch_size: int = 256
    num_epochs: int = 100
    lr_enc: float = 0.0001
    lr_dec: float = 0.0001
    kld_alpha: float = 1.0
    kld_warmup_epochs: int = 0
    kld_cycle_epochs: int | None = None


@dataclass(frozen=True)
class ExperimentSettings:
    """Collect the data, model, training, output, and runtime settings.

    Parameters
    ----------
    data : DataSettings
        Input representations and, for a dataset bundle, the associated vocabulary and split
        metadata.
    autoencoder : AutoencoderSettings
        Selected architecture and its model constructor parameters.
    training : TrainingSettings
        Batch size, epoch count, learning rates, and KL-divergence weight.
    path_model_save : str, optional
        Destination model checkpoint path. ``'def'`` (or ``None``) uses
        ``./models/{run_name}.pt``.
        Default: ``'def'``.
    path_latent_output : str, optional
        Destination latent NPZ path. ``'def'`` uses ``./latents/{run_name}.npz``;
        ``None`` (YAML ``null``) skips latent export.
        Default: ``'def'``.
    seed : int, optional
        Seed for reproducible data splits and Python, NumPy, and PyTorch random generators.
        Default: ``42``.
    device : str, optional
        PyTorch device or device label. The label auto selects CUDA, then MPS, then CPU.
        Default: ``'auto'``.
    """

    data: DataSettings
    autoencoder: AutoencoderSettings
    training: TrainingSettings
    path_model_save: str | None = "def"
    path_latent_output: str | None = "def"
    seed: int = 42
    device: str = "auto"

    def __post_init__(self):
        ## resolve the "def" keyword into the default paths, which share the same run name
        if self.path_model_save is None or self.path_model_save == "def":
            object.__setattr__(self, "path_model_save", f"./models/{self.run_name}.pt")
        if self.path_latent_output == "def":
            object.__setattr__(self, "path_latent_output", f"./latents/{self.run_name}.npz")

    @property
    def run_name(self):
        """Return the experiment label used for artifacts.

        Returns
        -------
        str
            Architecture and training hyperparameters combined into a filename label.
        """
        return self.run_name_for(self.autoencoder.latent_dim)

    def run_name_for(self, latent_dim=None):
        """Build an experiment label for a given latent dimension.

        Parameters
        ----------
        latent_dim : int or None, optional
            Latent dimension to include in the derived run name or figure label.
            Default: ``None``.

        Returns
        -------
        str
            Run label using the supplied latent dimension.
        """
        model = self.autoencoder.model_name
        if latent_dim is not None:
            model += f"_ld{latent_dim}"
        t = self.training
        name = f"{model}_ep{t.num_epochs}_bs{t.batch_size}_kld{t.kld_alpha:g}_lr{t.lr_enc:g}"
        if t.kld_warmup_epochs:
            name += f"_warmup{t.kld_warmup_epochs}"
        if t.kld_cycle_epochs is not None:
            name += f"_cycle{t.kld_cycle_epochs}"
        return name

    @property
    def tensorboard_log_dir(self):
        """Return the TensorBoard directory for the configured model.

        Returns
        -------
        str
            TensorBoard directory derived from this configuration's run label.
        """
        return f"./tensorboard/{self.run_name}"

    def tensorboard_log_dir_for(self, latent_dim):
        """Return the TensorBoard directory for another latent dimension.

        Parameters
        ----------
        latent_dim : int or None
            Latent dimension to include in the derived run name or figure label.

        Returns
        -------
        str
            TensorBoard directory derived from the specified latent dimension.
        """
        return f"./tensorboard/{self.run_name_for(latent_dim)}"


@dataclass(frozen=True)
class DataWorkflowSettings:
    """Configure NHC enumeration, tokenization, and dataset splitting.

    Parameters
    ----------
    dataset : str, optional
        Dataset identifier. The representation-generation workflow accepts nhc.
        Default: ``'nhc'``.
    run_name : str, optional
        Label identifying a run in artifact names and metadata.
        Default: ``'nhc_seed42'``.
    path_output : str, optional
        Destination compressed representation NPZ file.
        Default: ``'./data/nhc_ligand_representations.npz'``.
    path_xyz_dir : str | None, optional
        Root for the original category folders, or None to suppress folder creation. The
        generator does not write XYZ coordinates.
        Default: ``None``.
    seed : int, optional
        Seed for reproducible data splits and Python, NumPy, and PyTorch random generators.
        Default: ``42``.
    num_cores : int | None, optional
        Positive worker count, or None to use the workflow worker default.
        Default: ``None``.
    train_ratio : float, optional
        Fraction assigned to training when creating splits. It must be positive.
        Default: ``0.8``.
    valid_ratio : float, optional
        Fraction assigned to validation; train_ratio + valid_ratio must be less than one.
        Default: ``0.1``.
    validate_roundtrip : bool, optional
        Whether to check that token decoding reproduces up to 100 input SELFIES strings.
        Default: ``True``.
    path_ligands : str | None, optional
        Fragment library YAML (fragments and assembly templates). None uses the built-in
        ``configs/ligands.yaml``.
        Default: ``None``.
    ligand_templates : list[str], optional
        Keys of the library templates to generate, for example ``bidentate`` or ``WBLB``.
        Default: ``['bidentate']``.
    """

    dataset: str = "nhc"
    run_name: str = "nhc_seed42"
    path_output: str = "./data/nhc_ligand_representations.npz"
    path_xyz_dir: str | None = None
    seed: int = 42
    num_cores: int | None = None
    train_ratio: float = 0.8
    valid_ratio: float = 0.1
    validate_roundtrip: bool = True
    path_ligands: str | None = None
    ligand_templates: list[str] = field(default_factory=lambda: ["bidentate"])


def _mapping(value, name, allowed=None):
    """Validate and copy a configuration mapping.

    Parameters
    ----------
    value : object
        Value to validate or convert before constructing settings.
    name : str
        Name of the setting, registered component, or array being requested.
    allowed : set[str] or None, optional
        Permitted mapping keys; None leaves key validation to the caller.
        Default: ``None``.

    Returns
    -------
    dict
        A copy of the validated mapping.

    Raises
    ------
    ValueError
        If the value is not a string-keyed mapping or contains an unexpected key.
    """
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    if allowed is not None and set(value) - set(allowed):
        raise ValueError(f"Unknown {name} setting(s): {sorted(set(value) - set(allowed))}")
    return dict(value)


def _read_yaml(path):
    """Read a YAML file using PyYAML.

    Parameters
    ----------
    path : str or pathlib.Path
        YAML file to read. Relative paths use the current working directory.

    Returns
    -------
    dict
        Parsed root mapping. A non-mapping document is rejected.

    Raises
    ------
    OSError
        If the YAML file cannot be opened.
    yaml.YAMLError
        If PyYAML cannot parse the document.
    ValueError
        If the document root is not a mapping.
    """
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        return _mapping(yaml.safe_load(stream), "config")


def _settings(cls, name, **values):
    """Construct a settings dataclass and report unknown fields as configuration errors.

    Parameters
    ----------
    cls : type
        Settings dataclass to initialize with the supplied keyword fields.
    name : str
        Name of the setting, registered component, or array being requested.
    **values : dict
        Keyword values used to initialize the settings dataclass.

    Returns
    -------
    dataclass instance
        Initialized instance of cls.

    Raises
    ------
    ValueError
        If the supplied fields do not match the dataclass constructor.
    """
    try:
        return cls(**values)
    except TypeError as exc:
        raise ValueError(f"Invalid {name} settings: {exc}") from exc


def _validate_split(train, valid):
    """Check that split fractions leave room for a held-out test set.

    Parameters
    ----------
    train : float
        Training fraction used to create a split.
    valid : float
        Validation fraction; together with train it must leave a positive test fraction.

    Returns
    -------
    None
        Returns normally when both fractions are positive and their sum is less than one.

    Raises
    ------
    ValueError
        If fractions are nonpositive, non-finite, or sum to one or more.
    """
    if (
        any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in (train, valid)
        )
        or train + valid >= 1
    ):
        raise ValueError("Split ratios must be positive and sum to less than 1")


def _positive_int(value, name, minimum=1):
    """Validate an integer lower bound without accepting booleans.

    Parameters
    ----------
    value : object
        Value to validate or convert before constructing settings.
    name : str
        Name of the setting, registered component, or array being requested.
    minimum : int, optional
        Smallest accepted integer, inclusive.
        Default: ``1``.

    Returns
    -------
    None
        Returns normally when the integer satisfies the lower bound.

    Raises
    ------
    ValueError
        If value is a boolean, is not an integer, or is below minimum.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def load_config(path: str | Path | None = None) -> ExperimentSettings:
    """Load a training YAML file into experiment settings. Each call reads the file afresh.

    Parameters
    ----------
    path : str | Path | None, optional
        YAML training configuration to read. Relative paths use the current working
        directory. None reads the packaged ``configs/autoencoder.yaml``.
        Default: ``None``.

    Returns
    -------
    ExperimentSettings
        Freshly parsed settings. The ``def`` values of ``paths.path_model_save`` and
        ``paths.path_latent_output`` are already resolved to ``./models/{run_name}.pt`` and
        ``./latents/{run_name}.npz``; a null latent path stays None (no latent export).

    Raises
    ------
    OSError
        If the configuration file is unavailable.
    yaml.YAMLError
        If the YAML syntax is invalid.
    ValueError
        If a section, field, split ratio, seed, epoch count, or learning-rate setting is
        invalid.

    Examples
    --------
    >>> settings = load_config("configs/autoencoder.yaml")
    >>> settings.autoencoder.model_name
    'mlp_encoder_pos_gru_decoder_vae'

    Notes
    -----
    Only the canonical YAML schema is accepted (sections: data, paths, runtime, autoencoder,
    training). The file is read on every call; no cache is kept. Paths use the current
    working directory. TensorBoard directories and run labels are derived from the parsed
    settings.
    """
    raw = _read_yaml(path or PATH_CONFIG_DEFAULT)
    unknown = set(raw) - {"data", "paths", "runtime", "autoencoder", "training"}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    data = _mapping(
        raw.get("data", {}),
        "data",
        {"path", "format", "representation_key", "split", "preprocessing"},
    )
    split = _mapping(data.pop("split", {}), "data.split")
    preprocessing = _mapping(data.pop("preprocessing", {}), "data.preprocessing")
    if set(split) - {"source", "train_ratio", "valid_ratio"}:
        raise ValueError("Unknown data.split setting")
    if set(preprocessing) - {"batch_adapter"}:
        raise ValueError("Unknown data.preprocessing setting")
    data_settings = _settings(
        DataSettings,
        "data",
        **data,
        split_source=split.get("source", "file_or_create"),
        train_ratio=split.get("train_ratio", 0.8),
        valid_ratio=split.get("valid_ratio", 0.1),
        batch_adapter=preprocessing.get("batch_adapter", "token_index_batch_to_flat_one_hot"),
    )
    _validate_split(data_settings.train_ratio, data_settings.valid_ratio)
    if data_settings.split_source not in ("file", "create", "file_or_create"):
        raise ValueError("data.split.source must be file, create, or file_or_create")
    model = _mapping(raw.get("autoencoder", {}), "autoencoder")
    if set(model) - {"model", "params"}:
        raise ValueError("Use autoencoder.model and autoencoder.params")
    model_name = model.get("model", "mlp_encoder_gru_decoder_vae")
    params = _mapping(model.get("params", {}), "autoencoder.params")
    if model_name in ("mlp_encoder_gru_decoder_vae", "mlp_encoder_pos_gru_decoder_vae"):
        params = (
            dict(size_z=16, layers=[256, 128, 64], activation="relu", num_layers=1, hidden_size=128)
            | params
        )
    training = _settings(
        TrainingSettings, "training", **_mapping(raw.get("training", {}), "training")
    )
    _positive_int(training.batch_size, "training.batch_size")
    _positive_int(training.num_epochs, "training.num_epochs")
    rates = {}
    for name in ("lr_enc", "lr_dec", "kld_alpha"):
        value = getattr(training, name)
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"training.{name} must be a number") from exc
        if (
            isinstance(value, bool)
            or not math.isfinite(numeric)
            or numeric < 0
            or numeric == 0
            and name != "kld_alpha"
        ):
            raise ValueError(f"Invalid training.{name}")
        rates[name] = numeric
    training = TrainingSettings(
        training.batch_size,
        training.num_epochs,
        **rates,
        kld_warmup_epochs=training.kld_warmup_epochs,
        kld_cycle_epochs=training.kld_cycle_epochs,
    )
    KLDWeightSchedule(training.kld_alpha, training.kld_warmup_epochs, training.kld_cycle_epochs)
    settings = _settings(
        ExperimentSettings,
        "experiment",
        data=data_settings,
        autoencoder=AutoencoderSettings(model_name, params),
        training=training,
        **_mapping(raw.get("paths", {}), "paths", {"path_model_save", "path_latent_output"}),
        **_mapping(raw.get("runtime", {}), "runtime", {"seed", "device"}),
    )
    _positive_int(settings.seed, "runtime.seed", minimum=0)
    if settings.seed > 2**32 - 1:
        raise ValueError("runtime.seed must be <= 4294967295")
    return settings


def load_data_config(path: str | Path) -> DataWorkflowSettings:
    """Load the NHC generation settings from the canonical project YAML schema.

    Parameters
    ----------
    path : str | Path
        Data-generation YAML file to read. Relative paths use the current working directory.

    Returns
    -------
    DataWorkflowSettings
        Flat data-generation settings; paths remain relative to the working directory.

    Raises
    ------
    OSError
        If the configuration file is unavailable.
    yaml.YAMLError
        If the YAML syntax is invalid.
    ValueError
        If the dataset, split policy, seed, worker count, or validation setting is invalid.

    Notes
    -----
    This loader configures data generation only; it does not enumerate molecules. The
    remaining fraction after training and validation becomes the test split.
    """
    raw = _read_yaml(path)
    unknown = set(raw) - {"dataset", "run_name", "paths", "runtime", "split", "validation", "ligands"}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    paths = _mapping(raw.pop("paths", {}), "paths", {"path_output", "path_xyz_dir"})
    runtime = _mapping(raw.pop("runtime", {}), "runtime", {"seed", "num_cores"})
    split = _mapping(raw.pop("split", {}), "split", {"source", "train_ratio", "valid_ratio"})
    if split.pop("source", "create") != "create":
        raise ValueError("Data generation creates new split indices; use source: create")
    validation = _mapping(raw.pop("validation", {}), "validation")
    if set(validation) - {"roundtrip"}:
        raise ValueError("Unknown validation setting")
    ligands = _mapping(raw.pop("ligands", {}), "ligands", {"path", "templates"})
    raw.setdefault("run_name", f"nhc_seed{runtime.get('seed', 42)}")
    settings = _settings(
        DataWorkflowSettings,
        "data generation",
        **raw,
        **paths,
        **runtime,
        **split,
        validate_roundtrip=validation.get("roundtrip", True),
        path_ligands=ligands.get("path"),
        ligand_templates=ligands.get("templates", ["bidentate"]),
    )
    if settings.dataset != "nhc":
        raise ValueError("Only dataset: nhc is supported")
    _validate_split(settings.train_ratio, settings.valid_ratio)
    _positive_int(settings.seed, "runtime.seed", minimum=0)
    if settings.seed > 2**32 - 1:
        raise ValueError("runtime.seed must be <= 4294967295")
    if settings.num_cores is not None:
        _positive_int(settings.num_cores, "runtime.num_cores")
    if not isinstance(settings.validate_roundtrip, bool):
        raise ValueError("validation.roundtrip must be a boolean")
    templates = settings.ligand_templates
    if not isinstance(templates, list) or not templates or not all(isinstance(t, str) for t in templates):
        raise ValueError("ligands.templates must be a non-empty list of template names")
    return settings


def resolve_device(device: str):
    """Resolve a device label without allocating model tensors.

    Parameters
    ----------
    device : str
        PyTorch device or device label. The label auto selects CUDA, then MPS, then CPU.

    Returns
    -------
    torch.device
        Resolved device descriptor; explicit device requests are not availability-checked
        here.

    Notes
    -----
    For auto selection the preference is CUDA, MPS, then CPU. An explicit device label is
    converted directly, so actual device availability may fail later when tensors are
    allocated.
    """
    import torch

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    return torch.device(device)
