"""Dataset-specific operations used by the root CLI ``data`` command."""

from dataclasses import dataclass
from pathlib import Path
import os
import re
import numpy as np


@dataclass(frozen=True)
class NHCRepresentationResult:
    """Summary of a generated NHC representation archive.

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
    validate_roundtrip=None,
):
    """Generate, tokenize, split, and save the NHC ligand dataset.

    Parameters
    ----------
    path_config : str or pathlib.Path
        YAML configuration file for the NHC data workflow (see ``configs/data.yaml``). The
        output path (``paths.path_output``), optional xyz folder root
        (``paths.path_xyz_dir``), worker count (``runtime.num_cores``), seed and split
        ratios all come from this file.
    validate_roundtrip : bool or None, optional
        Overrides ``validation.roundtrip`` from the YAML: whether to check that token
        decoding reproduces up to 100 input SELFIES strings. None uses the YAML value.
        Default: ``None``.

    Returns
    -------
    NHCRepresentationResult
        Archive location and generation/tokenization dimensions.

    Raises
    ------
    ValueError
        If the worker count, output extension, record lengths, sample count, or tokenizer
        round-trip is invalid. When ``runtime.num_cores`` is null, the worker count falls
        back to ``SLURM_CPUS_PER_TASK`` or 4.
    OSError
        If the input configuration or output destination cannot be accessed.

    Notes
    -----
    The ligand templates chosen by ``ligands.templates`` (default: bidentate only) are
    enumerated from the fragment library. Failed SELFIES conversions are
    discarded with their names. Canonical molecule identities remove duplicates before
    splitting; the first original SMILES and SELFIES are preserved for each molecule.
    All three generated splits are nonempty. ``paths.path_xyz_dir`` (null by default) only
    creates category folders, not coordinate files.
    """
    from config import load_data_config
    from .data import generate_nhc_smiles, smiles_to_selfies_list
    from ligands import load_ligand_library
    from .tokenizer import build_vocabulary, encode_selfies_to_indices, decode_indices
    from autoencoder.tokens import tokenizer_metadata
    from rdkit import Chem, rdBase

    cfg = load_data_config(path_config)
    workers = cfg.num_cores
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("cores must be a positive integer")
    output = Path(cfg.path_output).expanduser()
    if output.suffix != ".npz":
        raise ValueError("Representation output must end in .npz")
    xyz = cfg.path_xyz_dir
    library = load_ligand_library(cfg.path_ligands)
    smiles, names = generate_nhc_smiles(
        xyz_dir=xyz, cores=workers, library=library, templates=cfg.ligand_templates
    )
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
