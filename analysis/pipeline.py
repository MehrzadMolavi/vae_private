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


def evaluate_model(model_path, data_path, *, split="test", device="auto", batch_size=256, output=None, worst=None):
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
        Optional JSON path where the metrics (and the ``worst`` list) are saved.
    worst
        Optional number ``N`` of structures to list: the ``N`` rows of the split with the
        highest percentage of wrongly predicted tokens. Their names, SMILES and error counts
        are printed and added to the JSON under ``"worst"``.

    Returns
    -------
    dict[str, float]
        ``token_accuracy`` (percent, PAD/EOS excluded) plus the same sequence and molecule
        metrics that training logs as ``Recon/{split}_*`` (molecule metrics need an EOS token
        in the vocabulary and RDKit), and ``num_rows``.

    Notes
    -----
    Scoring uses the deterministic posterior mean, like the training reports. The model is
    never trained or modified. A row's token error follows the training token metric: PAD
    and the EOS target are not counted, and a position is wrong when its predicted token
    differs from the target or an EOS was predicted earlier in the sequence. Ties are broken
    by row order.
    """
    import json

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from autoencoder.inference import load_autoencoder_checkpoint
    from autoencoder.trainer import AutoencoderTrainer, AutoencoderTrainingConfig
    from preprocessing import get_batch_adapter, load_autoencoder_dataset

    if split not in ("train", "valid", "test", "all"):
        raise ValueError("split must be train, valid, test, or all")
    if worst is not None and (isinstance(worst, bool) or not isinstance(worst, int) or worst < 1):
        raise ValueError("worst must be a positive integer")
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
    worst_rows = None
    if worst is not None:
        row_ids = {
            "train": dataset.indices_train, "valid": dataset.indices_valid,
            "test": dataset.indices_test, "all": np.arange(len(dataset.data)),
        }[split]
        worst_rows = _worst_reconstructions(trainer, adapter, config, rows, row_ids, dataset.metadata, batch_size, worst)
        print(f"\nWorst {len(worst_rows)} structures by wrongly predicted tokens:")
        for entry in worst_rows:
            print(
                f"  {entry['rank']:>3}. row {entry['row_index']} | {entry['token_error_percent']:.1f}% "
                f"({entry['wrong_tokens']}/{entry['real_tokens']}) | {entry.get('name', '')} | {entry.get('smiles', '')}"
            )
    if output is not None:
        output = Path(output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"split": split, "model": str(model_path), "data": str(data_path), **metrics, **({"worst": worst_rows} if worst_rows is not None else {})}, indent=2), encoding="utf-8")
        print(f"Metrics: {output}")
    return metrics


def _worst_reconstructions(trainer, adapter, config, rows, row_ids, metadata, batch_size, count):
    """Rank rows by the percentage of wrongly predicted tokens, highest first.

    Uses the posterior-mean decoding and the training token rule: PAD positions and the EOS
    target are ignored, and a position is wrong when the prediction differs from the target or
    an EOS was predicted earlier. Rows without any scored token are skipped.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    model = trainer.model
    errors, wrong_counts, real_counts = [], [], []
    with torch.no_grad():
        for batch in DataLoader(rows, batch_size=batch_size):
            model_input, target, target_tokens = adapter(batch, config)
            encoded = model.encode(model_input)
            logits = model.decode(encoded.embedding, target_tokens=target_tokens)
            mask = target.ne(0).any(dim=-1)
            true_idx = target.argmax(dim=-1)
            pred_idx = logits.argmax(dim=-1)
            matches = pred_idx == true_idx
            if config.eos_index is not None:
                mask &= true_idx != config.eos_index
                matches &= (pred_idx == config.eos_index).cumsum(dim=1) == 0
            real = mask.sum(dim=1)
            wrong = (mask & ~matches).sum(dim=1)
            errors.append(torch.where(real > 0, 100.0 * wrong / real.clamp(min=1), torch.full_like(real, -1, dtype=torch.float)).cpu())
            wrong_counts.append(wrong.cpu())
            real_counts.append(real.cpu())
    errors = torch.cat(errors).numpy()
    wrong_counts = torch.cat(wrong_counts).numpy()
    real_counts = torch.cat(real_counts).numpy()
    order = np.argsort(-errors, kind="stable")
    order = order[errors[order] >= 0][:count]
    result = []
    for rank, position in enumerate(order, start=1):
        row = int(np.asarray(row_ids)[position])
        entry = {
            "rank": rank, "row_index": row, "token_error_percent": float(errors[position]),
            "wrong_tokens": int(wrong_counts[position]), "real_tokens": int(real_counts[position]),
        }
        for key in ("names", "smiles", "selfies", "molecule_ids"):
            if key in metadata:
                entry[key.rstrip("s") if key != "molecule_ids" else "molecule_id"] = str(metadata[key][row])
        result.append(entry)
    return result
