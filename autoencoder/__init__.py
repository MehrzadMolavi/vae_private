"""Autoencoder package."""

from __future__ import annotations

from importlib import import_module


_LAZY_EXPORTS = {
    "AutoencoderOutput": "autoencoder.base",
    "BaseAutoencoder": "autoencoder.base",
    "BaseDecoder": "autoencoder.base",
    "BaseEncoder": "autoencoder.base",
    "EncoderOutput": "autoencoder.base",
    "GRUDecoder": "autoencoder.decoders",
    "GaussianMLPEncoder": "autoencoder.encoders",
    "MLPEncoderGRUDecoderVAE": "autoencoder.models",
    "MLPEncoderPositionalGRUDecoderVAE": "autoencoder.models",
    "PositionalGRUDecoder": "autoencoder.decoders",
    "available_autoencoder_models": "autoencoder.models",
    "build_autoencoder_model": "autoencoder.models",
    "AutoencoderDatasetBundle": "autoencoder.pipeline",
    "AutoencoderPipelineResult": "autoencoder.pipeline",
    "path_default_latent_output": "autoencoder.pipeline",
    "encode_all_representations": "autoencoder.pipeline",
    "encode_latent_statistics": "autoencoder.pipeline",
    "load_autoencoder_checkpoint": "autoencoder.inference",
    "model_fingerprint": "autoencoder.inference",
    "save_autoencoder_checkpoint": "autoencoder.pipeline",
    "save_latent_outputs": "autoencoder.pipeline",
    "train_autoencoder": "autoencoder.pipeline",
    "AutoencoderTrainer": "autoencoder.trainer",
    "AutoencoderTrainingConfig": "autoencoder.trainer",
    "AutoencoderTrainingResult": "autoencoder.trainer",
    "compute_elbo": "autoencoder.metrics",
    "compute_recon_quality": "autoencoder.metrics",
    "cross_entropy": "autoencoder.metrics",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    """Resolve a lazily exported autoencoder API object.

    Parameters
    ----------
    name : str
        Name of the setting, registered component, or array being requested.

    Returns
    -------
    object
        Requested public export, imported lazily from its owning module.

    Raises
    ------
    AttributeError
        If name is not a public lazy export.
    """
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_EXPORTS[name])
    value = getattr(module, name)
    globals()[name] = value
    return value
