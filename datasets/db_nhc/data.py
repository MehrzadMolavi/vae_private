import os
import re
import numpy as np
import torch
import selfies as sf
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolfiles
from torch.utils.data import DataLoader, TensorDataset, dataloader
import ligands
from ligands import linkers, wingtips, backbones
from modules import reverse_smiles


# --- Known experimental absorption data (SMILES -> lambda_max in nm) ---

NHC_WATER = {
    "c1ccc(cc1)CN1[C]N(c2ccccc12)Cc1ccccc1CN1[C]N(c2ccccc12)Cc1ccccc1": 784,
    "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1": 779,
    "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)c1cccc2cccc(c12)N1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1": 744,
}

NHC_DCM = {
    "c1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccc(cc1)CN1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)Cc1ccccc1": 777,
    "c1ccc(cc1)CN1[C]N(c2cc3ccccc3cc12)Cc1ccc(cc1)CN1[C]N(c2cc3ccccc3cc12)Cc1ccccc1": 724,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _short(name: str, maxlen: int = 10) -> str:
    """Alphanumeric-only, truncated label suitable for file names."""
    return re.sub(r"[^a-zA-Z0-9]", "", name)[:maxlen]


def _embed_and_save_xyz(smi: str, xyz_path: str) -> bool:
    """
    Generate 3-D coordinates with ETKDGv3 + UFF and save as an XYZ file.
    Returns True on success, False if the molecule could not be embedded.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    params.useRandomCoords = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        return False
    AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    os.makedirs(os.path.dirname(xyz_path), exist_ok=True)
    rdmolfiles.MolToXYZFile(mol, xyz_path)
    return True


def _add(smi, name, smiles_list, names_list, seen, xyz_subdir):
    """Deduplicate, validate, and optionally save XYZ."""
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
        ok = _embed_and_save_xyz(smi, xyz_path)
        if not ok:
            print(f"  [XYZ skip] embedding failed: {name}")
    return smiles_list


def generate_nhc_smiles(xyz_dir: str = None):
    """
    Combinatorially generate NHC SMILES for all fragment combinations.

    Fragment types:
    W  = wingtip
    B  = backbone
    L  = linker

    Molecule categories:
    1. monodentate  : W1 + B + W2
    2. bidentate    : W1 + B1 + L + B2 + W2
    4. comb_WLW     : W1 + L + W2
    5. comb_WBL     : W + B + L
    6. comb_WBLB    : W + B1 + L + B2
    7. comb_BLB     : B1 + L + B2

    Parameters:
    xyz_dir : str or None
        Root directory for XYZ files.  Each category gets its own subdirectory.
        Pass None to skip 3-D embedding entirely.

    Returns:
    nhc_smiles : list[str]
    nhc_names  : list[str]
    """
    all_smiles, all_names = [], []
    seen = set()

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    # 1. Monodentate: W1 + B + W2
    #    Symmetric  : j == l  (same wingtip on both sides)
    #    Asymmetric : j != l
    # ------------------------------------------------------------------
    sd = subdir("monodentate")
    for j, wt1 in enumerate(wingtips):
        for k, bb in enumerate(backbones):
            for l, wt2 in enumerate(wingtips):
                smi = wt1[0] + bb[0] + reverse_smiles(wt2[0])
                tag = "sym" if j == l else "asym"
                name = (
                    f"mono_{tag}"
                    f"_W{j}_{_short(wt1[1])}"
                    f"_B{k}_{_short(bb[1])}"
                    f"_W{l}_{_short(wt2[1])}"
                )
                _add(smi, name, all_smiles, all_names, seen, sd)

    # ------------------------------------------------------------------
    # 2. Bidentate: W1 + B1 + L + B2 + W2
    #    All (W1, B1, L, B2, W2) combinations — covers symmetric and
    #    asymmetric wingtips and backbones simultaneously.
    # ------------------------------------------------------------------
    sd = subdir("bidentate")
    for j, wt1 in enumerate(wingtips):
        for k1, bb1 in enumerate(backbones):
            for i, lk in enumerate(linkers):
                for k2, bb2 in enumerate(backbones):
                    for l, wt2 in enumerate(wingtips):
                        smi = (
                            wt1[0]
                            + bb1[0]
                            + lk[0]
                            + bb2[0]
                            + reverse_smiles(wt2[0])
                        )
                        w_tag = "sym" if j == l else "asym"
                        b_tag = "sym" if k1 == k2 else "asym"
                        name = (
                            f"bi_W{w_tag}_B{b_tag}"
                            f"_W{j}_{_short(wt1[1])}"
                            f"_B{k1}_{_short(bb1[1])}"
                            f"_L{i}_{_short(lk[1])}"
                            f"_B{k2}_{_short(bb2[1])}"
                            f"_W{l}_{_short(wt2[1])}"
                        )
                        _add(smi, name, all_smiles, all_names, seen, sd)

    # ------------------------------------------------------------------
    # 3. Combination: W1 + W2
    # ------------------------------------------------------------------
    sd = subdir("comb_WW")
    for j, wt1 in enumerate(wingtips):
        for l, wt2 in enumerate(wingtips):
            smi = wt1[0] + reverse_smiles(wt2[0])
            name = (
                f"WW"
                f"_W{j}_{_short(wt1[1])}"
                f"_W{l}_{_short(wt2[1])}"
            )
            _add(smi, name, all_smiles, all_names, seen, sd)

    # ------------------------------------------------------------------
    # 4. Combination: W1 + L + W2
    # ------------------------------------------------------------------
    sd = subdir("comb_WLW")
    for j, wt1 in enumerate(wingtips):
        for i, lk in enumerate(linkers):
            for l, wt2 in enumerate(wingtips):
                smi = wt1[0] + lk[0] + reverse_smiles(wt2[0])
                name = (
                    f"WLW"
                    f"_W{j}_{_short(wt1[1])}"
                    f"_L{i}_{_short(lk[1])}"
                    f"_W{l}_{_short(wt2[1])}"
                )
                _add(smi, name, all_smiles, all_names, seen, sd)

    # ------------------------------------------------------------------
    # 5. Combination: W + B + L
    # ------------------------------------------------------------------
    sd = subdir("comb_WBL")
    for j, wt in enumerate(wingtips):
        for k, bb in enumerate(backbones):
            for i, lk in enumerate(linkers):
                smi = wt[0] + bb[0] + lk[0]
                name = (
                    f"WBL"
                    f"_W{j}_{_short(wt[1])}"
                    f"_B{k}_{_short(bb[1])}"
                    f"_L{i}_{_short(lk[1])}"
                )
                _add(smi, name, all_smiles, all_names, seen, sd)

    # ------------------------------------------------------------------
    # 6. Combination: W + B1 + L + B2
    # ------------------------------------------------------------------
    sd = subdir("comb_WBLB")
    for j, wt in enumerate(wingtips):
        for k1, bb1 in enumerate(backbones):
            for i, lk in enumerate(linkers):
                for k2, bb2 in enumerate(backbones):
                    smi = wt[0] + bb1[0] + lk[0] + bb2[0]
                    name = (
                        f"WBLB"
                        f"_W{j}_{_short(wt[1])}"
                        f"_B{k1}_{_short(bb1[1])}"
                        f"_L{i}_{_short(lk[1])}"
                        f"_B{k2}_{_short(bb2[1])}"
                    )
                    _add(smi, name, all_smiles, all_names, seen, sd)

    # ------------------------------------------------------------------
    # 7. Combination: B1 + L + B2
    # ------------------------------------------------------------------
    sd = subdir("comb_BLB")
    for k1, bb1 in enumerate(backbones):
        for i, lk in enumerate(linkers):
            for k2, bb2 in enumerate(backbones):
                smi = bb1[0] + lk[0] + bb2[0]
                name = (
                    f"BLB"
                    f"_B{k1}_{_short(bb1[1])}"
                    f"_L{i}_{_short(lk[1])}"
                    f"_B{k2}_{_short(bb2[1])}"
                )
                _add(smi, name, all_smiles, all_names, seen, sd)

    print(f"Generated {len(all_smiles)} unique valid molecules across all categories.")
    return all_smiles, all_names


def smiles_to_selfies_list(smiles_list):
    """Convert a list of SMILES to SELFIES, dropping entries that fail encoding."""
    valid_smiles, selfies_list = [], []
    for smi in smiles_list:
        try:
            selfie = sf.encoder(smi, strict=True)
            selfies_list.append(selfie)
            valid_smiles.append(smi)
        except Exception as e:
            print(f"Skipping: {smi[:50]}... ({e})")
    return valid_smiles, selfies_list


def build_padded_tensor(nhc_one_hot, device=None):
    """
    Pad per-molecule one-hot matrices and stack into a float tensor.

    Parameters
    ----------
    nhc_one_hot : list of (vocab_size, seq_len_i) int arrays

    Returns
    -------
    tensor      : (N, max_seq_len, vocab_size) float tensor
    max_seq_len : int
    """
    max_seq_len = max(m.shape[1] for m in nhc_one_hot)
    padded = []
    for mat in nhc_one_hot:
        pad_width = max_seq_len - mat.shape[1]
        mat_padded = np.pad(mat, ((0, 0), (0, pad_width)), mode="constant")
        padded.append(mat_padded.T)  # (max_seq_len, vocab_size)
    tensor = torch.tensor(np.array(padded), dtype=torch.float)
    if device is not None:
        tensor = tensor.to(device)
    return tensor, max_seq_len


def train_val_split(data, split_ratio=0.5, seed=None):
    """Randomly shuffle and split into train / validation tensors.

    Pass ``seed`` for a reproducible split.
    """
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    data = data[torch.randperm(data.size(0), generator=g)]
    split = max(1, int(len(data) * split_ratio))
    return data[:split], data[split:]


def train_val_split_loader(data, split_ratio=0.5, batch_size=256, seed=None):
    """Split into train / validation DataLoaders.

    When ``seed`` is given:
      * the random permutation used for the split is seeded
      * the train DataLoader's shuffle is seeded via a torch.Generator
    so the same call always returns the same loaders.
    """
    g_split = torch.Generator()
    if seed is not None:
        g_split.manual_seed(seed)
    data = data[torch.randperm(data.size(0), generator=g_split)]
    split = max(1, int(len(data) * split_ratio))
    train_data, val_data = data[:split], data[split:]

    g_loader = torch.Generator()
    if seed is not None:
        g_loader.manual_seed(seed)

    train_loader = DataLoader(
        TensorDataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        generator=g_loader,
    )
    val_loader = DataLoader(
        TensorDataset(val_data),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader
