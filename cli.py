"""The single command-line entry point for C2MCI workflows."""

from __future__ import annotations

import argparse
import yaml


def build_parser():
    """Build the single project command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with the model-listing and NHC workflow commands.
    """
    parser = argparse.ArgumentParser(description="C2MCI workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("list-autoencoder-models", help="List registered architectures")
    models.set_defaults(handler=_list_models)
    nhc = commands.add_parser("nhc", help="NHC data, training, and plots")
    workflows = nhc.add_subparsers(dest="workflow", required=True)

    generate = workflows.add_parser(
        "generate-representations",
        aliases=["representations"],
        help="Generate a token-index NPZ dataset",
    )
    generate.add_argument("--config", required=True)
    generate.add_argument("--output", help="Override the destination NPZ file")
    xyz = generate.add_mutually_exclusive_group()
    xyz.add_argument("--xyz-dir", help="Create the original XYZ category folders")
    xyz.add_argument("--no-xyz-dir", action="store_true")
    generate.add_argument("--cores", type=int)
    generate.add_argument("--skip-roundtrip-check", action="store_true")
    generate.set_defaults(handler=_generate)

    train = workflows.add_parser("train", help="Train from a saved representation file")
    train.add_argument("--config", required=True)
    train.add_argument("--data", help="Override the representation NPZ path")
    train.add_argument("--latent-output", help="Override the latent NPZ path")
    train.add_argument("--no-latent-export", action="store_true")
    train.set_defaults(handler=_train)

    postprocess = workflows.add_parser("postprocess", help="Save PCA and t-SNE plots")
    postprocess.add_argument("--latent-output", required=True)
    postprocess.add_argument("--run-name", required=True)
    postprocess.add_argument("--latent-dim", type=int)
    postprocess.add_argument("--kld-alpha", type=float)
    postprocess.set_defaults(handler=_postprocess)
    return parser


def main(argv=None):
    """Execute a project workflow from command-line arguments.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments excluding the executable name. None reads sys.argv[1:].
        Default: ``None``.

    Returns
    -------
    int
        Zero after successful completion. Argument or configuration errors exit with status
        2.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        parser.exit(2, f"C2MCI error: {exc}\n")
    except ModuleNotFoundError as exc:
        parser.exit(2, f"Missing dependency {exc.name!r}; see README.md for installation extras.\n")
    return 0


def _list_models(args):
    """Print the registered autoencoder architecture names.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed argparse namespace containing the options for this workflow.

    Returns
    -------
    None
        Architecture names are printed to standard output.
    """
    from autoencoder.models import available_autoencoder_models

    print("\n".join(available_autoencoder_models()))


def _train(args):
    """Load representations and run the configured training pipeline.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed argparse namespace containing the options for this workflow.

    Returns
    -------
    None
        Training artifacts are written by the autoencoder pipeline.
    """
    from autoencoder.pipeline import train_autoencoder
    from config import load_config
    from preprocessing import get_batch_adapter, load_autoencoder_dataset

    settings = load_config(args.config)
    data = settings.data
    path_data = args.data if args.data is not None else data.path
    dataset = load_autoencoder_dataset(
        path_data,
        seed=settings.seed,
        data_format=data.format,
        representation_key=data.representation_key,
        split_source=data.split_source,
        train_ratio=data.train_ratio,
        valid_ratio=data.valid_ratio,
    )
    result = train_autoencoder(
        settings,
        dataset,
        batch_adapter=get_batch_adapter(data.batch_adapter),
        path_latent_output=args.latent_output,
        save_latents=not args.no_latent_export,
        path_source_data=path_data,
    )
    print(f"Checkpoint: {result.path_model_save}")
    if result.path_latent_output is not None:
        print(f"Latents: {result.path_latent_output}")


def _generate(args):
    """Generate NHC representations from parsed command-line options.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed argparse namespace containing the options for this workflow.

    Returns
    -------
    None
        The representation archive is written and its location printed.
    """
    from datasets.db_nhc.pipeline import generate_nhc_ligand_representations

    result = generate_nhc_ligand_representations(
        args.config,
        path_output=args.output,
        path_xyz_dir=args.xyz_dir,
        create_xyz_dir=not args.no_xyz_dir,
        cores=args.cores,
        validate_roundtrip=False if args.skip_roundtrip_check else None,
    )
    print(f"Representations: {result.path_output}")
    print(f"Generated: {result.num_molecules} | SELFIES: {result.num_selfies}")


def _postprocess(args):
    """Generate projection plots from parsed command-line options.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed argparse namespace containing the options for this workflow.

    Returns
    -------
    None
        Projection figures are saved and their paths printed.
    """
    from datasets.db_nhc.pipeline import postprocess_nhc_latent_outputs

    paths = postprocess_nhc_latent_outputs(
        args.latent_output,
        args.run_name,
        args.latent_dim,
        args.kld_alpha,
    )
    for path in paths:
        print(f"Plot: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
