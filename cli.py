"""The single command-line entry point for C2MCI workflows."""

from __future__ import annotations

import argparse
import yaml
import os

def _add_device_argument(parser, projection=False):
    """Add the ``-dv/--device`` option shared by projections, ``decay`` and ``export``.

    The values are the ones accepted by ``config.resolve_device``: ``auto`` (the default,
    CUDA, then MPS, then CPU), ``cpu``, ``cuda`` or ``cuda:N`` (and ``mps`` where the
    command runs on torch).  For the projections (PCA, t-SNE, UMAP, FloDR) ``auto`` means
    cuML on a CUDA GPU when available, else scikit-learn / umap-learn on the CPU.
    """
    help_text = "Device: auto (default), cpu, cuda or cuda:N"
    if projection:
        help_text += ". auto uses the GPU (cuML) if available, else the CPU (scikit-learn / "
        help_text += "umap-learn); cuda requires the GPU. FloDR always needs a GPU"
    else:
        help_text += ", mps. auto picks CUDA, then MPS, then CPU"
    parser.add_argument("-dv", "--device", default="auto", help=help_text)


def build_parser():
    """Build the single project command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with three sub-commands: ``data`` (generate the NHC representation NPZ from a
        YAML), ``train`` (train from a YAML, write slurm files with ``-j`` or list models with
        ``-l``) and ``analysis`` (``pca``, ``tsne``, ``umap``, ``flodr``, ``decay``, ``evaluate`` and
        ``export`` on saved latents).
    """
    parser = argparse.ArgumentParser(description="C2MCI workflows", formatter_class=argparse.RawTextHelpFormatter)
    ## the main command
    commands = parser.add_subparsers(dest="command", required=True)
    ## the first sub_command, data generation
    generate = commands.add_parser("data", help="Generate a token-index NPZ dataset")
    generate.add_argument("config", help="Path to the data generation configuration file")
    generate.add_argument("--skip-roundtrip-check", action="store_true")
    generate.set_defaults(handler=_generate)
    ## the second sub_command, training
    train = commands.add_parser("train", help="Train from a saved representation file", formatter_class=argparse.RawTextHelpFormatter)
    train.add_argument("config", help="Path to the training configuration file")
    train.add_argument("-j", "--job", help="Make slurm files for a single job.", action="store_true")
    train.add_argument("-l", "--list-models", help="List the registered autoencoder architectures", action="store_true")
    train.add_argument("--sweep", action="store_true",
                       help="Generate one config per parameter combination instead of training.\n"
                            "Requires -s and/or -c; add -j to also write a slurm script for each.")
    train.add_argument("-s", "--set", action="append", default=[], metavar="KEY=V1,V2",
                       help="(--sweep) Sweep a dotted YAML KEY over comma-separated values; repeat for more keys.\n"
                            "All combinations of all -s options are generated.")
    train.add_argument("-c", "--case", action="append", default=[], metavar="K=V,K=V",
                       help="(--sweep) One explicit combination of overrides; repeat for more cases.\n"
                            "Combined with every -s combination when both are given.")
    train.add_argument("-f", "--fixed", action="append", default=[], metavar="KEY=V",
                       help="(--sweep) Override applied to every generated config.")
    train.add_argument("-o", "--output-dir", default="configs",
                       help="(--sweep) Directory for the generated YAML files. Default: configs")
    train.add_argument("-n", "--dry-run", action="store_true",
                       help="(--sweep) Validate and list the configs without writing")
    train.set_defaults(handler=_train)
    ## the third sub_command, analysis
    analysis = commands.add_parser("analysis", help="Analyze saved latent spaces without retraining")
    analyses = analysis.add_subparsers(dest="analysis", required=True)
    common = argparse.ArgumentParser(add_help=False)
    ## common arguments for all analysis subcommands
    common.add_argument("latent_space", help="Saved latent NPZ archive")
    common.add_argument("-o", "--out", help="Figure output; numeric results are saved beside it as .npz")
    common.add_argument("-n", "--n-sample", type=int, help="Maximum number of rows sampled without replacement")
    common.add_argument("-se", "--seed", type=int, default=42)
    common.add_argument("-sp", "--split", choices=["all", "train", "valid", "test"], default="all")
    ## sub_sub_commands for each analysis method and their unique arguments
    for method, description in (("pca", "PCA projection"), ("tsne", "t-SNE projection"), ("umap", "UMAP projection"), ('flodr', "FloDR projection")):
        command = analyses.add_parser(method, parents=[common], help=description)
        command.add_argument("-cl", "--color-by", choices=["none", "split", "log-variance"], default="none")
        _add_device_argument(command, projection=True)
        if method == "tsne":
            command.add_argument("--perplexity", type=float, default=5.0)
        if method == "flodr":
            command.add_argument("--w", type=float, default=50.0, help="Weight of the distance-order term (>= 0)")
            command.add_argument("--axes", choices=["variance", "heat"], default="variance", help="Initialization geometry")
            command.add_argument("--density", action=argparse.BooleanOptionalAction, default=True, help="Fit the residual density")
            command.add_argument("--max-iter", type=int, help="Training steps (default: FloDR's own)")
            command.add_argument("--quiet", action="store_true", help="Hide the training progress bar")
        if method == "umap":
            command.add_argument("--n-neighbors", type=int, default=15)
            command.add_argument("--min-dist", type=float, default=0.1)
        command.set_defaults(handler=_analysis_projection, analysis_method=method)
    decay = analyses.add_parser("decay", parents=[common], help="Similarity along decoded latent interpolations")
    decay.add_argument("model", help="Matching composed-model checkpoint")
    decay.add_argument("-s", "--similarity", choices=["selfies-jaccard", "morgan"], default="selfies-jaccard")
    decay.add_argument("-np", "--n-pairs", type=int, default=50)
    decay.add_argument("-ns", "--n-steps", type=int, default=11)
    decay.add_argument("-bs", "--batch-size", type=int, default=256)
    _add_device_argument(decay)
    decay.add_argument("-fpr", "--fp-radius", type=int, default=2)
    decay.add_argument("-fpb", "--fp-bits", type=int, default=2048)
    decay.set_defaults(handler=_analysis_decay)
    evaluate = analyses.add_parser("evaluate", help="Score a trained checkpoint on the test (or another) split")
    evaluate.add_argument("model", help="Composed-model checkpoint")
    evaluate.add_argument("data", help="Token-index representation NPZ archive")
    evaluate.add_argument("-sp", "--split", choices=["train", "valid", "test", "all"], default="test")
    evaluate.add_argument("-o", "--out", help="Optional JSON file for the metrics")
    evaluate.add_argument("-w", "--worst", type=int, metavar="N", help="Also list the N structures with the highest percentage of wrongly predicted tokens")
    evaluate.add_argument("-bs", "--batch-size", type=int, default=256)
    _add_device_argument(evaluate)
    evaluate.set_defaults(handler=_analysis_evaluate)
    export = analyses.add_parser("export", help="Export richer latents from an existing checkpoint")
    export.add_argument("model", help="Composed-model checkpoint")
    export.add_argument("data", help="Token-index representation NPZ archive")
    export.add_argument("out", help="Destination latent NPZ archive")
    export.add_argument("-bs", "--batch-size", type=int, default=4096)
    _add_device_argument(export)
    export.set_defaults(handler=_analysis_export)

    return parser


def main(argv=None):
    """Parse the command line and run the selected workflow.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments excluding the executable name. None reads sys.argv[1:].
        Default: ``None``.

    Returns
    -------
    int
        Zero after successful completion. Argument errors and missing optional dependencies
        exit with status 2 through argparse; other exceptions from the workflow propagate.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except ModuleNotFoundError as exc:
        parser.exit(2, f"Missing dependency {exc.name!r}; see README.md for installation extras.\n")
    return 0


def _list_models(args):
    """Print the registered autoencoder architecture names, one per line.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; not used, accepted so it can be called like a handler.

    Returns
    -------
    None
        Architecture names are printed to standard output.
    """
    from autoencoder.models import available_autoencoder_models

    print("\n".join(available_autoencoder_models()))


def _write_slurm_file(path_config, name, directory="."):
    """Write ``{name}_train.sh`` from ``templates/default_slurm.sh`` for one training config.

    Parameters
    ----------
    path_config : str or pathlib.Path
        Training YAML the job runs with ``c2mci train``.
    name : str
        Job name; also the script's file stem.
    directory : str or pathlib.Path, optional
        Directory in which the script is written.
        Default: ``'.'``.

    Returns
    -------
    pathlib.Path
        Path of the written script.
    """
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "default_slurm.sh")
    with open(template_path, "r") as f:
        template = f.read()
    out = os.path.join(directory, f"{name}_train.sh")
    print(f"WRITE SLURM FILE: {out}")
    with open(out, "w") as slurm_out:
        slurm_out.write(template.format(train_config=path_config, name=name))
    return out


def _sweep(args):
    """Run ``train --sweep``: generate many training configs from one base YAML.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``train`` arguments with ``config`` (base YAML), ``set`` (grid axes), ``case``
        (explicit combinations), ``fixed`` (overrides applied to all), ``output_dir``, ``job``
        and ``dry_run``. At least one of ``set`` and ``case`` is required.

    Returns
    -------
    None
        One YAML per variant is written to ``output_dir`` (and, with ``--job``, one slurm
        script per YAML in the working directory); the names are printed.
    """
    from sweep import generate_configs

    if not (args.set or args.case):
        raise SystemExit("sweep error: --sweep requires at least one -s/--set or -c/--case")
    try:
        results = generate_configs(
            args.config, output_dir=args.output_dir, grid=args.set, cases=args.case,
            fixed=args.fixed, dry_run=args.dry_run,
        )
    except ValueError as exc:
        raise SystemExit(f"sweep error: {exc}")
    for name, path, overrides in results:
        print(f"{'Would generate' if args.dry_run else 'Generated'}: {path}  {overrides}")
        if args.job and not args.dry_run:
            _write_slurm_file(path, name)
    print(f"{len(results)} config(s)")


def _train(args):
    """Run the ``train`` command: train, write slurm files, list models, or sweep configs.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``config`` (training YAML), ``job`` (write a slurm script
        instead of training), ``list_models`` (print the registered architectures) and
        ``sweep`` with its options (see :func:`_sweep`).

    Returns
    -------
    None
        With ``--sweep`` one config (and, with ``--job``, one slurm script) is written per
        parameter combination and nothing is trained. With ``--list-models`` the
        architecture names are printed and nothing else happens. With ``--job`` ``{run_name}_train.sh`` is written to the working directory from
        ``templates/default_slurm.sh``. Otherwise the dataset at ``data.path`` is loaded,
        the model is trained, the checkpoint is saved to ``paths.path_model_save`` and the
        latents to ``paths.path_latent_output`` (skipped when it is null).
    """
    from autoencoder.pipeline import train_autoencoder
    from config import load_config
    from preprocessing import get_batch_adapter, load_autoencoder_dataset
    if args.sweep:
        return _sweep(args)
    if args.set or args.case or args.fixed or args.dry_run:
        raise SystemExit("error: -s/--set, -c/--case, -f/--fixed and -n/--dry-run require --sweep")
    if args.list_models:
        return _list_models(args)

    settings = load_config(args.config)
    ## make the slurm files instead of running the training is requested
    if args.job:
        _write_slurm_file(args.config, settings.run_name)
        return
    ## run the training
    data = settings.data
    path_data = data.path
    dataset = load_autoencoder_dataset(
        path_data,
        seed=settings.seed,
        data_format=data.format,
        representation_key=data.representation_key,
        split_source=data.split_source,
        train_ratio=data.train_ratio,
        valid_ratio=data.valid_ratio,
    )
    save_latents = settings.path_latent_output is not None
    result = train_autoencoder(
        settings,
        dataset,
        batch_adapter=get_batch_adapter(data.batch_adapter),
        path_latent_output=settings.path_latent_output,
        save_latents=save_latents,
        path_source_data=path_data,
    )
    print(f"Checkpoint: {result.path_model_save}")
    if result.path_latent_output is not None:
        print(f"Latents: {result.path_latent_output}")


def _generate(args):
    """Run the ``data`` command: generate the NHC representation archive.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``config`` (data-generation YAML) and ``skip_roundtrip_check``
        (disable the SELFIES round-trip validation).

    Returns
    -------
    None
        The representation archive is written to ``paths.path_output`` and the output path
        and molecule counts are printed.
    """
    from datasets.db_nhc.pipeline import generate_nhc_ligand_representations

    result = generate_nhc_ligand_representations(
        args.config,
        validate_roundtrip=False if args.skip_roundtrip_check else None,
    )
    print(f"Representations: {result.path_output}")
    print(f"Generated: {result.num_molecules} | SELFIES: {result.num_selfies}")


def _analysis_projection(args):
    """Run ``analysis pca|tsne|umap|flodr`` and print the output locations.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``latent_space``, ``analysis_method``, ``out`` (None writes
        ``<latent stem>_<method>.png`` beside the latent file), ``n_sample``, ``seed``,
        ``split``, ``color_by``, ``device`` and the method-specific ``perplexity``, ``n_neighbors``,
        ``min_dist`` and FloDR's ``w``, ``axes``, ``density``, ``max_iter`` and ``quiet``.

    Returns
    -------
    None
        The figure and its companion numeric NPZ are written; their paths are printed.
    """
    from analysis.pipeline import create_projection

    result = create_projection(
        args.latent_space, args.analysis_method, output=args.out, n_sample=args.n_sample,
        seed=args.seed, split=args.split, color_by=args.color_by,
        perplexity=getattr(args, "perplexity", 5.0),
        n_neighbors=getattr(args, "n_neighbors", 15), min_dist=getattr(args, "min_dist", 0.1),
        device=args.device, w=getattr(args, "w", 50.0), axes=getattr(args, "axes", "variance"),
        density=getattr(args, "density", True), max_iter=getattr(args, "max_iter", None),
        verbose=not getattr(args, "quiet", False),
    )
    print(f"Figure: {result.figure_path}\nNumeric results: {result.data_path}")


def _analysis_decay(args):
    """Run ``analysis decay`` and print the output locations.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``latent_space``, ``model``, ``out`` (None writes
        ``<latent stem>_decay.png`` beside the latent file), the row-selection options
        (``n_sample``, ``seed``, ``split``) and the decay options (``device``, ``n_pairs``,
        ``n_steps``, ``similarity``, ``batch_size``, ``fp_radius``, ``fp_bits``).

    Returns
    -------
    None
        The decay figure and its numeric NPZ are written; their paths are printed.
    """
    from analysis.pipeline import create_decay

    figure, data = create_decay(
        args.latent_space, args.model, output=args.out, n_sample=args.n_sample, seed=args.seed,
        split=args.split, device=args.device, n_pairs=args.n_pairs, n_steps=args.n_steps,
        similarity=args.similarity, batch_size=args.batch_size,
        fp_radius=args.fp_radius, fp_bits=args.fp_bits,
    )
    print(f"Figure: {figure}\nNumeric results: {data}")


def _analysis_evaluate(args):
    """Run ``analysis evaluate`` and print the reconstruction metrics.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``model``, ``data``, ``split``, ``out`` (optional JSON path),
        ``worst`` (optional count of lowest-quality structures to list), ``batch_size`` and ``device``.

    Returns
    -------
    None
        The metrics are printed (and written to ``out`` when given).
    """
    from analysis.pipeline import evaluate_model

    evaluate_model(
        args.model, args.data, split=args.split, device=args.device,
        batch_size=args.batch_size, output=args.out, worst=args.worst,
    )


def _analysis_export(args):
    """Run ``analysis export``: encode a dataset with an existing checkpoint.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``model`` (checkpoint), ``data`` (token-index NPZ), ``out``
        (destination latent NPZ), ``batch_size`` and ``device``.

    Returns
    -------
    None
        The latent archive is written to ``out``.
    """
    from analysis.pipeline import export_latents

    export_latents(args.model, args.data, args.out, device=args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    raise SystemExit(main())
