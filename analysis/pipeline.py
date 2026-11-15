"""File-oriented workflows used by the ``analysis`` CLI commands.

The lower-level modules operate on in-memory models and :class:`LatentDataset`
objects.  This module connects those operations to checkpoint, representation,
latent, figure, and result files.  The same functions can be imported from Python,
which keeps the command-line interface thin and avoids duplicating behavior.
"""

from pathlib import Path

from analysis.data import LatentDataset


def _output_path(latent_path, method, output):
    """Resolve an analysis figure path without allowing latent-data overwrite."""
    if output is not None:
        path = Path(output).expanduser()
    else:
        ## default: next to the latent file, named after it (the run name) plus the method
        latent = Path(latent_path).expanduser()
        path = latent.with_name(f"{latent.stem}_{method}.png")
    if path.with_suffix(".npz").resolve() == Path(latent_path).expanduser().resolve():
        raise ValueError("Analysis numeric output would overwrite the input latent archive; choose another --out")
    return path


def create_projection(latent_path, method, *, output=None, n_sample=None, seed=42, split="all", color_by="none", perplexity=5.0, n_neighbors=15, min_dist=0.1, title=None, device="auto",
                      w=50.0, axes="variance", density=True, max_iter=None, verbose=True):
    """Project selected latent rows and save visual and numeric outputs.

    Parameters
    ----------
    latent_path
        Input latent NPZ archive.
    method
        ``"pca"``, ``"tsne"``, ``"umap"``, or ``"flodr"``.
    output
        Optional figure path.  When omitted, ``<run name>_<method>.png`` is
        written in the same directory as the latent file.
    n_sample
        Optional maximum number of rows sampled after split filtering.
    seed
        Sampling seed and, for t-SNE/UMAP/FloDR, projection seed.
    split
        Dataset split to analyze, or ``"all"``.
    color_by
        Plot coloring mode: ``"none"``, ``"split"``, or ``"log-variance"``.
    perplexity
        t-SNE perplexity; ignored by other methods.
    n_neighbors, min_dist
        UMAP settings; ignored by other methods.
    title
        Optional figure title.
    w, axes, density, max_iter, verbose
        FloDR settings (distance-order weight, ``"variance"`` or ``"heat"`` initialization,
        residual-density fit, number of training steps, progress bar); ignored by other
        methods.
    device
        ``"auto"`` uses the GPU (cuML) for PCA, t-SNE and UMAP when available and falls back
        to scikit-learn / ``umap-learn`` on the CPU; ``"cuda"`` or ``"cuda:N"`` requires the
        GPU; ``"cpu"`` forces the CPU.  FloDR always needs a GPU.

    Returns
    -------
    analysis.projections.ProjectionResult
        Coordinates and paths to the saved figure and NPZ sidecar.

    Raises
    ------
    ValueError
        If ``method`` is not supported or the numeric NPZ path would overwrite the input
        latent archive.
    """
    from analysis.projections import DimensionalityReducer

    data = LatentDataset.load(latent_path).select(n_sample=n_sample, seed=seed, split=split)
    reducer = DimensionalityReducer(data)
    path = _output_path(latent_path, method, output)
    options = {
        "color_by": color_by, "title": title,
        "highlight_smiles": highlight_smiles, "highlight_labels": highlight_labels,
    }
    if method == "pca":
        result = reducer.run_pca(path, **options)
    elif method == "tsne":
        result = reducer.run_tsne(path, perplexity=perplexity, seed=seed, **options)
    elif method == "umap":
        result = reducer.run_umap(path, n_neighbors=n_neighbors, min_dist=min_dist, seed=seed, **options)
    elif method == "flodr":
        result = reducer.run_flodr(
            path, w=w, axes=axes, density=density, max_iter=max_iter, seed=seed, verbose=verbose, **options,
        )
    else:
        raise ValueError("Projection method must be pca, tsne, umap, or flodr")
    print(f"Selected latent rows: {len(data.embeddings)}")
    return result


def create_decay(latent_path, model_path, *, output=None, n_sample=None, seed=42, split="all", device="auto", **options):
    """Run interpolation decay using the checkpoint that produced the latents.

    Parameters
    ----------
    latent_path, model_path
        Latent NPZ and composed-model checkpoint.  Their fingerprints must match.
    output
        Optional figure path; defaults to ``<run name>_decay.png`` beside the latent file.
    n_sample, seed, split
        Row selection controls.  ``seed`` also controls random endpoint pairs.
    device
        Device on which decoder inference runs: ``"auto"`` (default; CUDA, then MPS, then
        CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
    **options
        Arguments forwarded to :meth:`analysis.decay.LatentDistance.compute`, such
        as ``n_pairs``, ``n_steps``, ``similarity``, and ``batch_size``.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Saved decay figure and detailed numeric sidecar.
    """
    from analysis.decay import LatentDistance
    from autoencoder.inference import load_autoencoder_checkpoint

    data = LatentDataset.load(latent_path).select(n_sample=n_sample, seed=seed, split=split)
    model, checkpoint = load_autoencoder_checkpoint(model_path, device=device)
    distance = LatentDistance(data, model, checkpoint.get("tokenizer", {}))
    result = distance.compute(seed=seed, **options)
    paths = result.save(_output_path(latent_path, "decay", output), data)
    print(f"Selected latent rows: {len(data.embeddings)} | pairs: {len(result.pair_row_indices)}")
    return paths


def export_latents(model_path, data_path, output, *, device="auto", batch_size=4096):
    """Generate an analysis-ready latent archive without retraining.

    Parameters
    ----------
    model_path
        Composed-model checkpoint saved by the new training pipeline.
    data_path
        Token-index representation NPZ whose tokenizer dimensions and ordered
        vocabulary must match the checkpoint.
    output
        Destination latent NPZ.  It must differ from both input paths.
    device
        Device used for encoder inference: ``"auto"`` (default; CUDA, then MPS, then
        CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
    batch_size
        Maximum number of representations encoded in one forward pass.

    Returns
    -------
    pathlib.Path
        Path to the saved latent archive.

    Notes
    -----
    This workflow loads fixed trained weights, evaluates the encoder over the full
    representation archive, and saves posterior statistics plus row provenance.  It
    never creates an optimizer or calls the trainer, so model weights are unchanged.
    """
    from autoencoder.inference import load_autoencoder_checkpoint
    from autoencoder.pipeline import encode_latent_statistics, save_latent_outputs
    from preprocessing import get_batch_adapter, load_autoencoder_dataset

    output = Path(output).expanduser()
    if output.resolve() in {Path(model_path).expanduser().resolve(), Path(data_path).expanduser().resolve()}:
        raise ValueError("Latent output must differ from the checkpoint and representation input paths")
    model, checkpoint = load_autoencoder_checkpoint(model_path, device=device)
    experiment = checkpoint.get("configs", {}).get("experiment", {})
    settings = experiment.get("data", {})
    dataset = load_autoencoder_dataset(
        data_path, seed=experiment.get("seed", 42),
        data_format=settings.get("format", "token_indices_npz"),
        representation_key=settings.get("representation_key", "token_indices"),
        split_source=settings.get("split_source", "file_or_create"),
        train_ratio=settings.get("train_ratio", 0.8), valid_ratio=settings.get("valid_ratio", 0.1),
    )
    tokenizer = checkpoint.get("tokenizer", {})
    if (
        tokenizer.get("size_s") != dataset.size_s or tokenizer.get("size_v") != dataset.size_v
        or tokenizer.get("symbol_to_index") != dataset.symbol_to_index
    ):
        raise ValueError("Representation vocabulary or sequence length does not match the checkpoint tokenizer")
    statistics = encode_latent_statistics(
        model, dataset.data, dataset.size_v, next(model.parameters()).device, batch_size,
        batch_adapter=get_batch_adapter(settings.get("batch_adapter", "token_index_batch_to_flat_one_hot")),
    )
    save_latent_outputs(
        output, statistics["embeddings"], metadata=dataset.metadata,
        path_source_data=data_path,
        run_name=checkpoint.get("metadata", {}).get("run_name", Path(model_path).stem),
        statistics={key: value for key, value in statistics.items() if key != "embeddings"},
        split_indices={"train": dataset.indices_train, "valid": dataset.indices_valid, "test": dataset.indices_test},
        tokenizer=tokenizer, fingerprint=checkpoint["model"]["fingerprint"],
        path_checkpoint=model_path, architecture=model.architecture_name,
    )
    return output


def evaluate_model(model_path, data_path, *, split="test", device="auto", batch_size=256, output=None):
    """Score a trained checkpoint's reconstructions on one split of a representation file.

    Parameters
    ----------
    model_path
        Composed-model checkpoint saved by the training pipeline.
    data_path
        Token-index representation NPZ whose tokenizer dimensions and ordered vocabulary
        must match the checkpoint. Its saved split indices (or the checkpoint's seeded split
        settings when none are saved) select the rows.
    split
        ``"train"``, ``"valid"``, ``"test"`` (default) or ``"all"``.
    device
        ``"auto"`` (default; CUDA, then MPS, then CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
    batch_size
        Maximum number of representations scored in one forward pass.
    output
        Optional JSON path where the metrics are saved.

    Returns
    -------
    dict[str, float]
        ``token_accuracy`` (percent, PAD/EOS excluded) plus the same sequence and molecule
        metrics that training logs as ``Recon/{split}_*`` (molecule metrics need an EOS token
        in the vocabulary and RDKit), and ``num_rows``.

    Notes
    -----
    Scoring uses the deterministic posterior mean, like the training reports. The model is
    never trained or modified.
    """
    import json

    import torch
    from torch.utils.data import DataLoader

    from autoencoder.inference import load_autoencoder_checkpoint
    from autoencoder.trainer import AutoencoderTrainer, AutoencoderTrainingConfig
    from preprocessing import get_batch_adapter, load_autoencoder_dataset

    if split not in ("train", "valid", "test", "all"):
        raise ValueError("split must be train, valid, test, or all")
    model, checkpoint = load_autoencoder_checkpoint(model_path, device=device)
    experiment = checkpoint.get("configs", {}).get("experiment", {})
    settings = experiment.get("data", {})
    dataset = load_autoencoder_dataset(
        data_path, seed=experiment.get("seed", 42),
        data_format=settings.get("format", "token_indices_npz"),
        representation_key=settings.get("representation_key", "token_indices"),
        split_source=settings.get("split_source", "file_or_create"),
        train_ratio=settings.get("train_ratio", 0.8), valid_ratio=settings.get("valid_ratio", 0.1),
    )
    tokenizer = checkpoint.get("tokenizer", {})
    if (
        tokenizer.get("size_s") != dataset.size_s or tokenizer.get("size_v") != dataset.size_v
        or tokenizer.get("symbol_to_index") != dataset.symbol_to_index
    ):
        raise ValueError("Representation vocabulary or sequence length does not match the checkpoint tokenizer")
    rows = {"train": dataset.data_train, "valid": dataset.data_valid, "test": dataset.data_test, "all": dataset.data}[split]
    if len(rows) == 0:
        raise ValueError(f"The {split} split is empty")
    config = AutoencoderTrainingConfig(
        size_s=dataset.size_s, size_v=dataset.size_v, num_epochs=0, lr_enc=0.0, lr_dec=0.0,
        kld_alpha=0.0, device=next(model.parameters()).device,
        eos_index=dataset.tokenizer["eos_index"], symbols=dataset.unique_symbols,
    )
    adapter = get_batch_adapter(settings.get("batch_adapter", "token_index_batch_to_flat_one_hot"))
    trainer = AutoencoderTrainer(model, config, batch_adapter=adapter)
    quality = trainer.evaluate_quality(DataLoader(rows, batch_size=batch_size))
    metrics = {"token_accuracy": float(quality), **{k: float(v) for k, v in trainer.last_metrics.items()}}
    metrics["num_rows"] = int(len(rows))
    print(f"Split: {split} | rows: {len(rows)}")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4g}")
    if output is not None:
        output = Path(output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"split": split, "model": str(model_path), "data": str(data_path), **metrics}, indent=2), encoding="utf-8")
        print(f"Metrics: {output}")
    return metrics
