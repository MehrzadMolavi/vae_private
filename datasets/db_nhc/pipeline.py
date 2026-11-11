"""Dataset-specific operations used by the existing root CLI."""

from dataclasses import dataclass
from pathlib import Path
import os
import re
import numpy as np


@dataclass(frozen=True)
class NHCRepresentationResult:
    """Settings for NHCRepresentationResult.

    Parameters
    ----------
    run_name : str
        Label identifying a run in artifact names and metadata.
    path_output : str
        Destination compressed representation NPZ file.
    num_molecules : int
        Number of generated candidate SMILES, before SELFIES filtering.
    num_selfies : int
        Number of molecules retained after successful SELFIES conversion.
    max_seq_len : int
        Maximum sequence length after tokenization.
    vocab_size : int
        Number of real tokens in the vocabulary, excluding the padding channel.
    """

    run_name: str
    path_output: str
    num_molecules: int
    num_selfies: int
    max_seq_len: int
    vocab_size: int


def generate_nhc_ligand_representations(
    path_config,
    path_output=None,
    path_xyz_dir=None,
    create_xyz_dir=True,
    cores=None,
    validate_roundtrip=None,
):
    """Generate, tokenize, split, and save the NHC ligand dataset.

    Parameters
    ----------
    path_config : str or pathlib.Path
        YAML configuration file for the NHC data workflow.
    path_output : str or pathlib.Path or None, optional
        Destination compressed representation NPZ file.
        Default: ``None``.
    path_xyz_dir : str or pathlib.Path or None, optional
        Root for the original category folders, or None to suppress folder creation. The
        generator does not write XYZ coordinates.
        Default: ``None``.
    create_xyz_dir : bool, optional
        Whether to allow creation of the original category folders.
        Default: ``True``.
    cores : int or None, optional
        Positive number of worker processes, overriding the YAML value when supplied.
        Default: ``None``.
    validate_roundtrip : bool or None, optional
        Whether to check that token decoding reproduces up to 100 input SELFIES strings.
        Default: ``None``.

    Returns
    -------
    NHCRepresentationResult
        Archive location and generation/tokenization dimensions.

    Raises
    ------
    ValueError
        If the worker count, output extension, record lengths, sample count, or tokenizer
        round-trip is invalid.
    OSError
        If the input configuration or output destination cannot be accessed.

    Notes
    -----
    The existing bidentate-only enumeration is used. Failed SELFIES conversions are
    discarded with their names. Canonical molecule identities remove duplicates before
    splitting; the first original SMILES and SELFIES are preserved for each molecule.
    All three generated splits are nonempty. XYZ options create category folders only, not
    coordinate files.
    """
    from config import load_data_config
    from .data import generate_nhc_smiles, smiles_to_selfies_list
    from .tokenizer import build_vocabulary, encode_selfies_to_indices, decode_indices
    from autoencoder.tokens import tokenizer_metadata
    from rdkit import Chem, rdBase

    cfg = load_data_config(path_config)
    workers = cores if cores is not None else cfg.num_cores
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("cores must be a positive integer")
    output = Path(path_output or cfg.path_output).expanduser()
    if output.suffix != ".npz":
        raise ValueError("Representation output must end in .npz")
    xyz = path_xyz_dir if path_xyz_dir is not None else cfg.path_xyz_dir
    smiles, names = generate_nhc_smiles(xyz_dir=xyz if create_xyz_dir else None, cores=workers)
    if len(smiles) != len(names):
        raise ValueError("Molecular records have inconsistent lengths")
    num_generated = len(smiles)
    name_lookup = {}
    for smi, name in zip(smiles, names):
        name_lookup.setdefault(smi, name)  # Keep the first name for repeated inputs.
    valid_smiles, selfies = smiles_to_selfies_list(smiles, cores=workers)
    if len(valid_smiles) != len(selfies):
        raise ValueError("Molecular records have inconsistent lengths")
    num_converted = len(selfies)
    unique = {}
    invalid = 0
    with rdBase.BlockLogs():  # Conversion already rejected invalid bonding; report any remaining failures once.
        for smi, selfie in zip(valid_smiles, selfies):
            molecule = Chem.MolFromSmiles(smi)
            if molecule is None:
                invalid += 1
                continue
            # Canonical SMILES is only a comparison key; keep the original SELFIES tokens.
            identity = Chem.MolToSmiles(molecule)
            unique.setdefault(identity, (smi, selfie, name_lookup[smi]))
    valid_smiles = [record[0] for record in unique.values()]
    selfies = [record[1] for record in unique.values()]
    valid_names = [record[2] for record in unique.values()]
    print(
        f"Kept {len(selfies)} unique molecules; "
        f"removed {num_converted - invalid - len(selfies)} duplicates; rejected {invalid} RDKit-invalid candidates"
    )
    if len(selfies) < 3:
        raise ValueError("At least three unique molecules are needed for train, validation, and test")
    symbols, symbol_to_index, index_to_symbol = build_vocabulary(selfies)
    tokens, size_s = encode_selfies_to_indices(selfies, symbol_to_index)
    check = cfg.validate_roundtrip if validate_roundtrip is None else validate_roundtrip
    if check and any(
        decode_indices(tokens[i], index_to_symbol) != selfies[i]
        for i in range(min(100, len(selfies)))
    ):
        raise ValueError("Tokenizer round-trip failed")
    order = np.random.default_rng(cfg.seed).permutation(len(selfies))
    n_train = min(max(1, int(len(order) * cfg.train_ratio)), len(order) - 2)
    n_valid = min(max(1, int(len(order) * cfg.valid_ratio)), len(order) - n_train - 1)
    train, valid, test = np.split(order, [n_train, n_train + n_valid])
    tokenizer = tokenizer_metadata(symbols, size_s)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        token_indices=tokens.numpy(),
        unique_symbols=np.asarray(symbols, dtype=str),
        max_seq_len=size_s,
        vocab_size=len(symbols),
        padding_index=len(symbols),
        eos_index=tokenizer["eos_index"],
        tokenizer_version=tokenizer["tokenizer_version"],
        molecule_ids=np.asarray(list(unique), dtype=str),
        smiles=np.asarray(valid_smiles, dtype=str),
        selfies=np.asarray(selfies, dtype=str),
        names=np.asarray(valid_names, dtype=str),
        train_indices=train,
        valid_indices=valid,
        test_indices=test,
    )
    return NHCRepresentationResult(
        cfg.run_name, str(output), num_generated, len(selfies), size_s, len(symbols)
    )


def postprocess_nhc_latent_outputs(path_latent_output, run_name, latent_dim=None, kld_alpha=None):
    """Save geometry plots without a GUI; chemistry analyses remain notebook utilities.

    Parameters
    ----------
    path_latent_output : str or pathlib.Path
        Destination or source latent NPZ file, depending on the operation.
    run_name : str
        Label identifying a run in artifact names and metadata.
    latent_dim : int or None, optional
        Latent dimension to include in the derived run name or figure label.
        Default: ``None``.
    kld_alpha : float or None, optional
        Nonnegative weight multiplying the Gaussian KL-divergence term.
        Default: ``None``.

    Returns
    -------
    list[pathlib.Path]
        Saved PCA and t-SNE paths. Projections with insufficient samples are skipped.

    Raises
    ------
    ValueError
        If the run label, embedding dimensions, finite values, or latent-dimension label is
        invalid.
    KeyError
        If the NPZ archive has no embeddings array.

    Notes
    -----
    These are geometry plots, not chemical-property predictions. A noninteractive Matplotlib
    backend is selected and figures are closed after saving. Projection seeds are fixed at
    42.
    """
    from analysis.data import LatentDataset
    from analysis.projections import DimensionalityReducer

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_name) or run_name in {".", ".."}:
        raise ValueError("run_name must be a filename-safe label")
    data = LatentDataset.load(path_latent_output)
    embeddings = data.embeddings
    if latent_dim is not None and latent_dim != embeddings.shape[1]:
        raise ValueError("latent_dim does not match the saved matrix")
    paths = []
    reducer = DimensionalityReducer(data)
    for method in ("pca", "tsne"):
        if len(embeddings) < (2 if method == "pca" else 3):
            continue
        path = Path("practice") / method / f"{method}_{run_name}.png"
        title = f"{method.upper()} | latent dimension {embeddings.shape[1]}"
        if kld_alpha is not None:
            title += f" | KL weight {kld_alpha:g}"
        result = reducer.run_pca(path, title=title) if method == "pca" else reducer.run_tsne(path, perplexity=30, seed=42, title=title)
        paths.append(result.figure_path)
    return paths
