"""Command-line interface for C2MCI workflows."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
DB_NHC_DIR = PROJECT_ROOT / "datasets" / "db_nhc"


def main(argv: list[str] | None = None) -> int:
    """Run the C2MCI command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-autoencoder-models":
        return _list_autoencoder_models()
    if args.command == "nhc" and args.nhc_command in {
        "generate-representations",
        "representations",
    }:
        return _generate_nhc_representations(args)
    if args.command == "nhc" and args.nhc_command == "train":
        return _train_autoencoder(args)
    if args.command == "nhc" and args.nhc_command == "postprocess":
        return _postprocess_nhc(args)

    parser.error("No command selected.")
    return 2


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for all CLI commands."""
    parser = argparse.ArgumentParser(
        description="Run C2MCI training and analysis workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "list-autoencoder-models",
        help="List autoencoder architecture names accepted by autoencoder configs.",
    )

    nhc_parser = subparsers.add_parser(
        "nhc",
        help="Run NHC dataset workflows.",
    )
    nhc_subparsers = nhc_parser.add_subparsers(
        dest="nhc_command",
        required=True,
    )

    representations_parser = nhc_subparsers.add_parser(
        "generate-representations",
        aliases=["representations"],
        help="Generate and save NHC ligand token-index representations.",
    )
    representations_parser.add_argument(
        "--config",
        required=True,
        help="Path to a data YAML config file, such as configs/data.yaml.",
    )
    representations_parser.add_argument(
        "--output",
        default=None,
        help="Destination .npz file for generated ligand representations.",
    )
    representations_parser.add_argument(
        "--xyz-dir",
        default=None,
        help="Directory for generated XYZ folders. Defaults to the NHC setting.",
    )
    representations_parser.add_argument(
        "--no-xyz-dir",
        action="store_true",
        help="Disable XYZ directory creation during NHC generation.",
    )
    representations_parser.add_argument(
        "--cores",
        type=int,
        default=None,
        help="Number of workers for molecule generation and SELFIES conversion.",
    )
    representations_parser.add_argument(
        "--skip-roundtrip-check",
        action="store_true",
        help="Skip the SELFIES tokenizer round-trip validation sample.",
    )

    train_parser = nhc_subparsers.add_parser(
        "train",
        help="Train the configured autoencoder from a representation .npz file.",
    )
    train_parser.add_argument(
        "--config",
        required=True,
        help="Path to an autoencoder YAML config file, such as configs/autoencoder.yaml.",
    )
    train_parser.add_argument(
        "--data",
        default=None,
        help="Override data.path from the autoencoder YAML config.",
    )
    train_parser.add_argument(
        "--latent-output",
        default=None,
        help="Optional path for saved latent embeddings.",
    )
    train_parser.add_argument(
        "--no-latent-export",
        action="store_true",
        help="Do not save latent embeddings after training.",
    )

    postprocess_parser = nhc_subparsers.add_parser(
        "postprocess",
        help="Generate standard plots from a saved NHC latent-output .npz file.",
    )
    postprocess_parser.add_argument(
        "--latent-output",
        required=True,
        help="Path to the latent-output .npz file.",
    )
    postprocess_parser.add_argument(
        "--run-name",
        required=True,
        help="Run name used to derive output figure paths.",
    )
    postprocess_parser.add_argument(
        "--latent-dim",
        type=int,
        default=None,
        help="Optional latent dimension label for generated plots.",
    )
    postprocess_parser.add_argument(
        "--kld-alpha",
        type=float,
        default=None,
        help="Optional KL-divergence weight label for generated plots.",
    )

    return parser


def _list_autoencoder_models() -> int:
    try:
        from autoencoder.models import available_autoencoder_models
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        model_names = _model_names_from_source()
    else:
        model_names = available_autoencoder_models()

    for model_name in model_names:
        print(model_name)
    return 0


def _generate_nhc_representations(args: argparse.Namespace) -> int:
    _add_path_db_nhc()
    from pipeline import generate_nhc_ligand_representations

    kwargs = {}
    if args.output is not None:
        kwargs["path_output"] = args.output
    if args.xyz_dir is not None:
        kwargs["path_xyz_dir"] = args.xyz_dir
    if args.no_xyz_dir:
        kwargs["create_xyz_dir"] = False
    if args.cores is not None:
        kwargs["cores"] = args.cores
    if args.skip_roundtrip_check:
        kwargs["validate_roundtrip"] = False

    result = generate_nhc_ligand_representations(
        path_config=args.config,
        **kwargs,
    )

    print("\nRepresentation generation finished.")
    print(f"Run name: {result.run_name}")
    print(f"Representation file: {result.path_output}")
    print(f"Molecules: {result.num_molecules}")
    print(f"SELFIES: {result.num_selfies}")
    print(f"Max sequence length: {result.max_seq_len}")
    print(f"Vocabulary size: {result.vocab_size}")
    return 0


def _train_autoencoder(args: argparse.Namespace) -> int:
    from autoencoder.pipeline import train_autoencoder
    from config import load_config
    from preprocessing import get_batch_adapter, load_autoencoder_dataset

    #
    # Load the settings from the YAML config file, build the dataset, and get the batch adapter
    #
    settings = load_config(args.config)
    path_data = args.data if args.data is not None else settings.data.path
    # this returns as instance of autoencoder.pipeline.AutoencoderDataset
    dataset = load_autoencoder_dataset(
        path_data,
        seed=settings.runtime.seed,
        data_format=settings.data.format,
        representation_key=settings.data.representation_key,
        split_source=settings.data.split.source,
        train_ratio=settings.data.split.train_ratio,
        valid_ratio=settings.data.split.valid_ratio,
    )
    # this returns a callable that converts a batch of dataset samples into a batch of model inputs
    batch_adapter = get_batch_adapter(settings.data.preprocessing.batch_adapter)

    #
    # Train the autoencoder model and save the checkpoint
    #
    # this returns an instance of autoencoder.pipeline.AutoencoderTrainingResult
    result = train_autoencoder(
        settings=settings,
        dataset=dataset,
        batch_adapter=batch_adapter,
        path_latent_output=args.latent_output,
        save_latents=not args.no_latent_export,
        path_source_data=path_data,
    )

    print("\nTraining finished.")
    print(f"Run name: {result.run_name}")
    print(f"Model checkpoint: {result.path_model_save}")
    if result.path_latent_output is not None:
        print(f"Latent outputs: {result.path_latent_output}")
    print(f"Samples: {result.num_samples}")
    print(f"Max sequence length: {result.size_s}")
    print(f"Vocabulary size: {result.size_v}")
    return 0


def _postprocess_nhc(args: argparse.Namespace) -> int:
    _add_path_db_nhc()
    from pipeline import postprocess_nhc_latent_outputs

    postprocess_nhc_latent_outputs(
        path_latent_output=args.latent_output,
        run_name=args.run_name,
        latent_dim=args.latent_dim,
        kld_alpha=args.kld_alpha,
    )
    print("Postprocessing finished.")
    return 0


def _add_path_db_nhc() -> None:
    path_db_nhc = str(DB_NHC_DIR)
    if path_db_nhc not in sys.path:
        sys.path.insert(0, path_db_nhc)


def _model_names_from_source() -> tuple[str, ...]:
    path_models = PROJECT_ROOT / "autoencoder" / "models.py"
    tree = ast.parse(path_models.read_text(encoding="utf-8"))
    model_names: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if not isinstance(statement, ast.Assign):
                continue
            if not _assigns_architecture_name(statement):
                continue
            value = statement.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                model_names.add(value.value)
    return tuple(sorted(model_names))


def _assigns_architecture_name(statement: ast.Assign) -> bool:
    return any(
        isinstance(target, ast.Name) and target.id == "architecture_name"
        for target in statement.targets
    )


if __name__ == "__main__":
    raise SystemExit(main())
