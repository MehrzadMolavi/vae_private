"""Builds the NHC ligand dataset and prepares it for the VAE.

This file does the data steps that come before training:
    1. Build candidate NHC (N-heterocyclic carbene) ligands as SMILES strings from the fragments
       and templates of ``ligands.yaml`` (loaded by the top-level ``ligands.py``).
    2. Convert the SMILES strings to SELFIES and drop those that fail.
    3. Turn encoded molecules into padded tensors.
    4. Split the data into train, validation and test sets.

It also holds a few known experimental absorption maxima (``NHC_WATER``, ``NHC_DCM``) used to label molecules in plots.

Uses:
    * top-level ``ligands.py``: loads the fragment library and templates from ``configs/ligands.yaml``.
    * ``modules.py``: ``reverse_marked_smiles``, which rewrites right-hand
      wingtips so they can be appended.

Used by:
    * ``vae.py``: the main pipeline. Calls ``generate_nhc_smiles``,
      ``smiles_to_selfies_list`` and ``train_val_test_split``, and reads
      ``NHC_WATER``.
    * ``sweep.py``: uses ``NHC_WATER`` and ``split_indices``.
    * ``tokenizer.py``: ``encode_selfies_to_indices`` produces the same output
      as ``build_index_tensor``, without the one-hot step.
"""

from itertools import product
from joblib import Parallel, delayed
from torch.utils.data import Dataset, Subset
import os
import re
import numpy as np
import torch
import selfies as sf
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolfiles
if __package__:
    from ligands import load_ligand_library
    from .modules import reverse_marked_smiles
else:  # Existing direct imports from NHC notebooks.
    from ligands import load_ligand_library
    from modules import reverse_marked_smiles

# --- Known experimental absorption data (SMILES -> lambda_max in nm) ---
# "[C]" in these SMILES is the carbene carbon.
# "[C]" in these SMILES is the carbene carbon.

NHC_WATER = {
    "c1ccc(cc1)CN1[C]N(c2ccccc12)Cc1ccccc1CN1[C]N(c2ccccc12)Cc1ccccc1": 784,
    "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1": 779,
    "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)c1cccc2cccc(c12)N1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1": 744,
}

NHC_DCM = {
    "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1": 777,
    "c1ccc(cc1)CN1[C]N(c2cc3ccccc3cc12)Cc1ccc(cc1)CN1[C]N(c2cc3ccccc3cc12)Cc1ccccc1": 724,
}


def _short(name: str, maxlen: int = 10) -> str:
    """Makes a short, file-name-safe label from a fragment name.

    Parameters
    ----------
    name : str
        Human-readable fragment name, e.g. ``"o-phenylene"``.
    maxlen : int
        Maximum length of the result. Defaults to 10.

    Returns
    -------
    str
        ``name`` with all non-alphanumeric characters removed, up to ``maxlen`` characters.
    """
    return re.sub(r"[^a-zA-Z0-9]", "", name)[:maxlen]


def _embed_and_save_xyz(name: str, smi: str, xyz_path: str) -> bool:
    """Builds 3-D coordinates for a molecule and saves them as an XYZ file.

    Coordinates come from RDKit's ETKDGv3 embedding, then a UFF force-field
    clean-up. Hydrogens are added first.

    Parameters
    ----------
    name : str
        Molecule name. Not used inside the function.
    smi : str
        SMILES string of the molecule.
    xyz_path : str
        Output file path. Missing parent folders are created.

    Returns
    -------
    bool
        True if the file was written. False if the SMILES is invalid or the 3-D embedding failed.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    # Fixed seed so the same SMILES always gives the same coordinates.
    # Fixed seed so the same SMILES always gives the same coordinates.
    params.randomSeed = 0xF00D
    # Start from random coordinates: the default start often fails to embed
    # large, flexible molecules like these ligands.
    # Start from random coordinates: the default start often fails to embed
    # large, flexible molecules like these ligands.
    params.useRandomCoords = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return False
    AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    os.makedirs(os.path.dirname(xyz_path), exist_ok=True)
    rdmolfiles.MolToXYZFile(mol, xyz_path)
    return True


def _add(
    smi: str,
    name: str,
    smiles_list: list[str],
    names_list: list[str],
    seen: set[str],
    xyz_subdir: str | None,
):
    """Adds a molecule to the output lists if it is new and valid.

    Skips the molecule if it is already in ``seen``, if RDKit cannot parse
    it, or if sanitisation fails. Otherwise it appends to ``smiles_list`` and
    ``names_list`` in place.

    Parameters
    ----------
    smi : str
        SMILES string of the molecule.
    name : str
        Name of the molecule. Also used as the XYZ file name.
    smiles_list : list[str]
        Output list of SMILES. Changed in place.
    names_list : list[str]
        Output list of names. Changed in place.
    seen : set[str]
        SMILES already added. Changed in place.
    xyz_subdir : str | None
        Folder for the XYZ file. If None, no XYZ
        file is written.

    Raises
    ------
    TypeError
        When ``xyz_subdir`` is not None, because
        ``_embed_and_save_xyz`` is called with 2 arguments but needs 3.

    Notes:
    ------
        Nothing in the current code calls this function.
    """
    if smi in seen:
        return
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return
    seen.add(smi)
    smiles_list.append(smi)
    names_list.append(name)
    if xyz_subdir is not None:
        xyz_path = os.path.join(xyz_subdir, f"{name}.xyz")
        # NOTE: the `name` argument is missing here, so this call raises TypeError.
        # NOTE: the `name` argument is missing here, so this call raises TypeError.
        ok = _embed_and_save_xyz(smi, xyz_path)
        if not ok:
            print(f"  [XYZ skip] embedding failed: {name}")


def _subdir(category: str, xyz_dir: str | None):
    """Creates a subfolder under ``xyz_dir`` for a ligand category.

    Parameters
    ----------
    category : str
        Name of the ligand category, i.e. bidentate, monodentate, etc.
    xyz_dir : str | None
        Root folder for XYZ files. If None, no subfolder is created.

    Returns
    -------
    str | None
        Path to the created subfolder, or None if ``xyz_dir`` is None.
    """
    if xyz_dir is None:
        return None
    path = os.path.join(xyz_dir, category)
    os.makedirs(path, exist_ok=True)
    return path


# Ligands are built from templates (see ``ligands.yaml``): an ordered list of fragment roles
# whose fragments are concatenated for every combination. ``generate_nhc_smiles`` runs one
# worker per fragment of the first role, in parallel over CPU cores, and joins the results.
# The workers still create the empty xyz category folder under ``xyz_dir``, but no xyz
# files are written.


def _template_worker(template: dict, fragments: dict, first: int, xyz_dir: str | None):
    """Builds every ligand of one template for one fixed fragment in the first slot.

    Parameters
    ----------
    template : dict
        Template from the library: ``name`` (name prefix), ``folder`` (xyz category folder),
        ``slots`` (ordered fragment roles) and ``symmetry_tag`` (append sym/asym to the
        prefix according to whether the two backbone slots hold the same backbone).
    fragments : dict
        Fragment roles from the library, each with ``tag``, ``mirror`` and ``items``
        (a list of ``(SMILES, name)``).
    first : int
        Index of the fixed fragment in the first slot's role.
    xyz_dir : str | None
        Root folder for XYZ files. If not None, the template's folder is created.

    Returns
    -------
    tuple[list[str], list[str]]
        The SMILES strings and their names, in the order of the nested loops over the slots.

    Notes
    -----
    A fragment of a role with ``mirror`` set is rewritten with ``reverse_marked_smiles``
    (it starts at the atom bonded to ``[*]``) before it is appended. A name is the template
    prefix followed by ``_<tag><index>_<short name>`` for every slot.
    """
    _subdir(template["folder"], xyz_dir)
    slots = template["slots"]
    items = [fragments[role]["items"] for role in slots]
    ranges = [[first]] + [range(len(i)) for i in items[1:]]
    backbone_slots = [n for n, role in enumerate(slots) if role == "backbone"]
    local_smiles, local_names = [], []
    for combo in product(*ranges):
        pieces, parts = [], []
        for role, fragment_list, index in zip(slots, items, combo):
            smi, fragment_name = fragment_list[index]
            if fragments[role]["mirror"]:
                smi = reverse_marked_smiles(smi)
            pieces.append(smi)
            parts.append(f"_{fragments[role]['tag']}{index}_{_short(fragment_name)}")
        prefix = template["name"]
        if template["symmetry_tag"]:
            same = combo[backbone_slots[0]] == combo[backbone_slots[1]]
            prefix += "_B" + ("sym" if same else "asym")
        local_smiles.append("".join(pieces))
        local_names.append(prefix + "".join(parts))
    return local_smiles, local_names


def generate_nhc_smiles(xyz_dir: str = None, cores: int = 24, library: dict | None = None, templates=None):
    """The main function to build the NHC ligand dataset as SMILES strings.

    This function uses joblib to run one worker per first fragment in parallel.
    Each worker builds every molecule of one template for one fixed first fragment.
    The SMILES are not checked with RDKit here, and duplicates are not
    removed. Invalid molecules are dropped later by ``smiles_to_selfies_list``.

    Parameters
    ----------
    xyz_dir : str | None
        Root folder for XYZ files. Each worker creates
        its template's category subfolder here, but no XYZ files are written now.
        Defaults to None (no folders).
    cores : int
        Number of parallel worker processes. Defaults to 24.
    library : dict | None
        Ligand library from ``ligands.load_ligand_library``. None uses the built-in
        ``ligands.yaml``.
    templates : list[str] | None
        Keys of the templates to build, in order. None builds ``["bidentate"]``.

    Returns
    -------
    tuple[list[str], list[str]]
        The SMILES strings and their names, in
        the same order.

    Raises
    ------
    ValueError
        If a requested template is not defined in the library.
    """
    if library is None:
        library = load_ligand_library()
    templates = ["bidentate"] if templates is None else list(templates)
    unknown = [t for t in templates if t not in library["templates"]]
    if unknown:
        raise ValueError(f"Unknown ligand template(s) {unknown}; available: {sorted(library['templates'])}")

    all_smiles, all_names = [], []
    for key in templates:
        template = library["templates"][key]
        count = len(library["fragments"][template["slots"][0]]["items"])
        # "loky" runs workers as separate processes, not threads, so the
        # CPU-heavy RDKit work is not held back by Python's GIL.
        results = Parallel(n_jobs=cores, backend="loky")(
            delayed(_template_worker)(template, library["fragments"], first, xyz_dir)
            for first in range(count)
        )
        for smiles, names in results:
            all_smiles.extend(smiles)
            all_names.extend(names)

    print(f"Generated {len(all_smiles)} molecules (with {cores} cores using joblib parallel).")
    return all_smiles, all_names


import selfies as sf


def _smile_to_selfies_worker(chunk: list[str]):
    """Worker function to converts a list of SMILES to SELFIES and drops the ones that fail.

    Parameters
    ----------
    chunk : list[str]
        SMILES strings.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(valid_smiles, selfies_out)``. Both lists have the same length. Item ``i`` of one matches item ``i`` of the other.
    """
    valid_smiles = []
    selfies_out = []

    for smi in chunk:
        try:
            # Reject invalid bonding instead of changing the input molecule.
            selfies_out.append(sf.encoder(smi, strict=True))
            valid_smiles.append(smi)
        except sf.EncoderError:
            # Expected conversion failures are counted once in the parent process.
            pass

    return valid_smiles, selfies_out


def smiles_to_selfies_list(smiles_list: list[str], cores: int = 24):
    """Converts SMILES to SELFIES in parallel and drops the ones that fail.

    Parameters
    ----------
    smiles_list : list[str]
        SMILES strings.
    cores : int
        Number of parallel worker processes. Defaults to 24.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(valid_smiles, selfies_list)``. Only molecules that converted are kept, in their original order.
    """
    if not smiles_list:
        return [], []

    def _chunk_list(lst, n_chunks):
        """
        Split a list into approximately equal-sized chunks.

        Parameters
        ----------
        lst : list
            The list of items to be divided into chunks.
        n_chunks : int
            The desired number of chunks. The actual number of chunks may be
            slightly greater than this value due to integer division.

        Returns
        -------
        list of list
            A list containing the chunks of the input list. Each chunk contains
            approximately ``len(lst) // n_chunks`` items. The final chunk may
            contain fewer items.
        """
        # max(1, ...) avoids a chunk size of 0 when there are fewer items
        # than chunks. Integer division can give a few more than n_chunks chunks.
        k = max(1, len(lst) // n_chunks)
        return [lst[i : i + k] for i in range(0, len(lst), k)]

    chunks = _chunk_list(smiles_list, cores)

    results = Parallel(n_jobs=cores, backend="loky")(
        delayed(_smile_to_selfies_worker)(chunk) for chunk in chunks
    )

    valid_smiles = []
    selfies_list = []

    for vsmiles, selfies in results:
        valid_smiles.extend(vsmiles)
        selfies_list.extend(selfies)

    print(f"SELFIES conversion: {len(selfies_list)} accepted; {len(smiles_list) - len(selfies_list)} rejected")
    return valid_smiles, selfies_list


def build_padded_tensor(nhc_one_hot: list[np.ndarray], device: torch.device | str | None = None):
    """Stacks per-molecule one-hot matrices into one zero-padded tensor.

    Parameters
    ----------
    nhc_one_hot : list[np.ndarray]
        One matrix per molecule, shape (V, T_i), where V is the vocabulary size and T_i the molecule's
        token count. This is the output of ``tokenizer.encode_selfies``.
    device : torch.device | str | None
        Device to move the tensor to. Defaults to None (stay on CPU).

    Returns
    -------
    tuple[torch.Tensor, int]
        ``(tensor, max_seq_len)``.

        * tensor: float32, shape (N, T, V), where T = ``max_seq_len``, the length of the longest molecule.
        N is the number of molecules in the batch. V is the vocabulary size.
        Each molecule's one-hot matrix is transposed and padded with zeros.
        Indexes after a molecule's last token are all zeros.
    """
    max_seq_len = max(mat.shape[1] for mat in nhc_one_hot)

    padded = np.zeros((len(nhc_one_hot), max_seq_len, nhc_one_hot[0].shape[0]), dtype=np.float32)

    for i, mat in enumerate(nhc_one_hot):
        seq_len = mat.shape[1]
        # Transpose (V, T_i) -> (T_i, V): the model expects position before vocabulary.
        # Transpose (V, T_i) -> (T_i, V): the model expects position before vocabulary.
        padded[i, :seq_len, :] = mat.T

    tensor = torch.from_numpy(padded)

    if device is not None:
        tensor = tensor.to(device)

    return tensor, max_seq_len


def build_index_tensor(nhc_one_hot: list[np.ndarray]):
    """Turns per-molecule one-hot matrices into one padded tensor of token indices.

    Parameters
    ----------
    nhc_one_hot : list[np.ndarray]
        One matrix per molecule, shape
        (V, T_i), as in ``build_padded_tensor``.

    Returns
    -------
    tuple[torch.Tensor, int]
        ``(idx, max_seq_len)``.

        * idx: int16, shape (N, T). Each value is a token index. Padding
          positions hold the value V (one past the last real token).
        * max_seq_len: Length of the longest molecule, T.

    Why
    ---
        Storing indices instead of one-hot vectors uses far less memory.
        ``train.to_one_hot`` expands each batch to one-hot on the GPU, and it
        turns the padding value V into an all-zero row.
    """
    vocab_size = nhc_one_hot[0].shape[0]
    max_seq_len = max(mat.shape[1] for mat in nhc_one_hot)
    # int16 keeps the tensor small; it holds token indices up to 32767.
    idx = np.full((len(nhc_one_hot), max_seq_len), vocab_size, dtype=np.int16)
    # int16 keeps the tensor small; it holds token indices up to 32767.
    idx = np.full((len(nhc_one_hot), max_seq_len), vocab_size, dtype=np.int16)
    for i, mat in enumerate(nhc_one_hot):
        idx[i, : mat.shape[1]] = mat.argmax(axis=0)
    return torch.from_numpy(idx), max_seq_len

def split_indices(n, train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int | None = None):
    """Randomly splits the numbers 0..n-1 into train, validation and test indices.

    ``train_val_test_split`` uses this function, so with the same ``seed``
    both give the same molecules in each set. Use this function when you need
    to map a subset (e.g. the validation molecules) back to positions in the
    full ``nhc_smiles`` or ``all_latent_mu`` arrays.

    Parameters
    ----------
    n : int
        Number of molecules.
    train_ratio : float
        Share of molecules for training. Defaults to 0.8.
    val_ratio : float
        Share of molecules for validation. Defaults to 0.1.
        The rest goes to the test set.
    seed : int | None
        Random seed. With a seed, the split is the same on every run. Without one, it depends on the global torch RNG.

    Returns
    -------
    tuple[list[int], list[int], list[int]]
        ``(train_idx, val_idx,
        test_idx)``. The train and validation sets each get at least one index.
    """
    if seed is not None:
        # Independent generator so the split is identical regardless of global RNG state.
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=generator)
    else:
        perm = torch.randperm(n)

    train_split = max(1, int(n * train_ratio))
    val_split = train_split + max(1, int(n * val_ratio))

    return (
        perm[:train_split].tolist(),
        perm[train_split:val_split].tolist(),
        perm[val_split:].tolist(),
    )

def train_val_test_split(data: torch.Tensor, train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int | None = None):
    """Randomly splits a data tensor into train, validation and test parts.

    Parameters
    ----------
    data : torch.Tensor
        Dataset with molecules along the first axis,
        e.g. the (N, T) index tensor.
    train_ratio : float
        Share of molecules for training. Defaults to 0.8.
    val_ratio : float
        Share of molecules for validation. Defaults to 0.1.
    seed : int | None
        Random seed, passed to ``split_indices``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(train, valid, test)``. Each keeps the shape of ``data`` except the first axis.
    """
    # TODO: explain why the CUDA cache is emptied here.
    torch.cuda.empty_cache()
    train_idx, val_idx, test_idx = split_indices(data.size(0), train_ratio, val_ratio, seed)
    return data[train_idx], data[val_idx], data[test_idx]


class NHCDataset(Dataset):
    """Minimal PyTorch Dataset that wraps a list of encoded molecules.

    The current pipeline (``vae.py``) does not use it. It passes tensors to
    ``DataLoader`` directly.

    Attributes
    ----------
    data : Sequence
        The wrapped molecules.
    """

    def __init__(self, one_hot_list):
        """Stores the molecules.

        Parameters
        ----------
        one_hot_list : Sequence
            Encoded molecules, e.g. a list of one-hot
            matrices or a tensor.
        """
        self.data = one_hot_list

    def __len__(self):
        """Returns the number of molecules.

        Returns
        -------
        int
            Number of molecules.
        """
        return len(self.data)

    def __getitem__(self, idx):
        """Returns one molecule.

        Parameters
        ----------
        idx : int
            Position of the molecule.

        Returns
        -------
        Any
            The item at ``idx`` in ``data``, unchanged.
        """
        return self.data[idx]


def train_val_split_indices(n, split_ratio=0.5):
    """Randomly splits the numbers 0..n-1 into train and validation indices.

    This is an older two-way split. The current code uses ``split_indices``.
    There is no seed argument, so the split depends on the global torch RNG.

    Parameters
    ----------
    n : int
        Number of molecules.
    split_ratio : float
        Share of molecules for training. Defaults to 0.5.

    Returns
    -------
    tuple[list[int], list[int]]
        ``(train_idx, val_idx)``.
    """
    perm = torch.randperm(n).tolist()

    split = int(n * split_ratio)

    train_idx = perm[:split]
    val_idx = perm[split:]

    return train_idx, val_idx
