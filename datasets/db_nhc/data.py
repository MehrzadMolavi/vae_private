from joblib import Parallel, delayed
from torch.utils.data import Dataset, Subset
import os
import re
import numpy as np
import torch
import selfies as sf
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolfiles
from config import DEVICE

import ligands
from ligands import linkers, wingtips, right_wingtips, backbones
from modules import reverse_marked_smiles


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


def _embed_and_save_xyz(name: str, smi: str, xyz_path: str) -> bool:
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

def _monodentate_worker(j, wingtips, right_wingtips, backbones, xyz_dir):
    local_smiles = []
    local_names = []
    seen = set()

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("monodentate")

    wt1 = wingtips[j]

    for k, bb in enumerate(backbones):
        for l, wt2 in enumerate(right_wingtips):
            smi = wt1[0] + bb[0] + reverse_marked_smiles(wt2[0])

            name = (
                f"mono"
                f"_W{j}_{_short(wt1[1])}"
                f"_B{k}_{_short(bb[1])}"
                f"_RW{l}_{_short(wt2[1])}"
            )
            ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
 #           print(f'xyz generated for {name}')
            if smi in seen:
                continue
            seen.add(smi)

            local_smiles.append(smi)
            local_names.append(name)

    return local_smiles, local_names

def _bidentate_worker(j, wingtips, right_wingtips, backbones, linkers, xyz_dir):
    local_smiles = []
    local_names = []

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("bidentate")

    wt1 = wingtips[j]

    for k1, bb1 in enumerate(backbones):
        for i, lk in enumerate(linkers):
            for k2, bb2 in enumerate(backbones):
                for l, wt2 in enumerate(right_wingtips):

                    smi = (
                        wt1[0] + bb1[0] + lk[0] + bb2[0] + reverse_marked_smiles(wt2[0])
                    )

                    b_tag = "sym" if k1 == k2 else "asym"

                    name = (
                        f"bi_B{b_tag}"
                        f"_W{j}_{_short(wt1[1])}"
                        f"_B{k1}_{_short(bb1[1])}"
                        f"_L{i}_{_short(lk[1])}"
                        f"_B{k2}_{_short(bb2[1])}"
                        f"_RW{l}_{_short(wt2[1])}"
                    )
                    ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
                    local_smiles.append(smi)
                    local_names.append(name)

    return local_smiles, local_names

def _ww_worker(j, wingtips, right_wingtips, xyz_dir):
    local_smiles = []
    local_names = []

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("comb_WW")

    wt1 = wingtips[j]

    for l, wt2 in enumerate(right_wingtips):
        smi = wt1[0] + reverse_marked_smiles(wt2[0])

        name = f"WW_W{j}_{_short(wt1[1])}_RW{l}_{_short(wt2[1])}"
        ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
        local_smiles.append(smi)
        local_names.append(name)

    return local_smiles, local_names

def _wlw_worker(j, wingtips, right_wingtips, linkers, xyz_dir):
    local_smiles = []
    local_names = []

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("comb_WLW")

    wt1 = wingtips[j]

    for i, lk in enumerate(linkers):
        for l, wt2 in enumerate(right_wingtips):
            smi = wt1[0] + lk[0] + reverse_marked_smiles(wt2[0])

            name = (
                f"WLW_W{j}_{_short(wt1[1])}_L{i}_{_short(lk[1])}_RW{l}_{_short(wt2[1])}"
            )
            ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
            local_smiles.append(smi)
            local_names.append(name)

    return local_smiles, local_names

def _wbl_worker(j, wingtips, backbones, linkers, xyz_dir):
    local_smiles = []
    local_names = []

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("comb_WBL")

    wt = wingtips[j]

    for k, bb in enumerate(backbones):
        for i, lk in enumerate(linkers):

            smi = wt[0] + bb[0] + lk[0]

            name = (
                f"WBL"
                f"_W{j}_{_short(wt[1])}"
                f"_B{k}_{_short(bb[1])}"
                f"_L{i}_{_short(lk[1])}"
            )
            ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
            local_smiles.append(smi)
            local_names.append(name)

    return local_smiles, local_names

def _wblb_worker(j, wingtips, backbones, linkers, xyz_dir):
    local_smiles = []
    local_names = []

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("comb_WBLB")

    wt = wingtips[j]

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
                ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
                local_smiles.append(smi)
                local_names.append(name)

    return local_smiles, local_names

def _blb_worker(k1, backbones, linkers, xyz_dir):
    local_smiles = []
    local_names = []

    def subdir(category):
        if xyz_dir is None:
            return None
        path = os.path.join(xyz_dir, category)
        os.makedirs(path, exist_ok=True)
        return path

    sd = subdir("comb_BLB")

    bb1 = backbones[k1]

    for i, lk in enumerate(linkers):
        for k2, bb2 in enumerate(backbones):

            smi = bb1[0] + lk[0] + bb2[0]

            name = (
                f"BLB"
                f"_B{k1}_{_short(bb1[1])}"
                f"_L{i}_{_short(lk[1])}"
                f"_B{k2}_{_short(bb2[1])}"
            )
            ##_embed_and_save_xyz(name, smi, os.path.join(sd, f"{name}.xyz"))
            local_smiles.append(smi)
            local_names.append(name)

    return local_smiles, local_names

def generate_nhc_smiles(xyz_dir: str = None, cores=24):

    all_smiles, all_names = [], []

    # -------------------------
    # 1. Monodentate
    # -------------------------
    # results = Parallel(n_jobs=cores, backend="loky")(
    #     delayed(_monodentate_worker)(j, wingtips, right_wingtips, backbones, xyz_dir)
    #     for j in range(len(wingtips))
    # )

    # for s, n in results:
    #     all_smiles.extend(s)
    #     all_names.extend(n)

    # -------------------------
    # 2. Bidentate
    # -------------------------
    results = Parallel(n_jobs=cores, backend="loky")(
        delayed(_bidentate_worker)(
            j, wingtips, right_wingtips, backbones, linkers, xyz_dir
        )
        for j in range(len(wingtips))
    )

    for s, n in results:
        all_smiles.extend(s)
        all_names.extend(n)

    # -------------------------
    # 3. WW
    # -------------------------
    # results = Parallel(n_jobs=cores, backend="loky")(
    #     delayed(_ww_worker)(j, wingtips, right_wingtips, xyz_dir)
    #     for j in range(len(wingtips))
    # )

    # for s, n in results:
    #     all_smiles.extend(s)
    #     all_names.extend(n)

    # -------------------------
    # 4. WLW
    # -------------------------
    # results = Parallel(n_jobs=cores, backend="loky")(
    #     delayed(_wlw_worker)(j, wingtips, right_wingtips, linkers, xyz_dir)
    #     for j in range(len(wingtips))
    # )

    # for s, n in results:
    #     all_smiles.extend(s)
    #     all_names.extend(n)

    # -------------------------
    # 5. WBL
    # -------------------------
    # results = Parallel(n_jobs=cores, backend="loky")(
    #     delayed(_wbl_worker)(j, wingtips, backbones, linkers, xyz_dir)
    #     for j in range(len(wingtips))
    # )

    # for s, n in results:
    #     all_smiles.extend(s)
    #     all_names.extend(n)

    # -------------------------
    # 6. WBLB
    # -------------------------
    # results = Parallel(n_jobs=cores, backend="loky")(
    #     delayed(_wblb_worker)(j, wingtips, backbones, linkers, xyz_dir)
    #     for j in range(len(wingtips))
    # )

    # for s, n in results:
    #     all_smiles.extend(s)
    #     all_names.extend(n)

    # -------------------------
    # 7. BLB
    # -------------------------
    # results = Parallel(n_jobs=cores, backend="loky")(
    #     delayed(_blb_worker)(k1, backbones, linkers, xyz_dir)
    #     for k1 in range(len(backbones))
    # )

    # for s, n in results:
    #     all_smiles.extend(s)
    #     all_names.extend(n)

    print(f"Generated {len(all_smiles)} molecules (joblib parallel).")
    return all_smiles, all_names

import selfies as sf

def _smiles_chunk_to_selfies(chunk):
    valid_smiles = []
    selfies_out = []

    for smi in chunk:
        try:
            selfies_out.append(sf.encoder(smi, strict=True))
            valid_smiles.append(smi)
        except Exception:
            # avoid printing inside workers (slow + messy)
            pass

    return valid_smiles, selfies_out

def smiles_to_selfies_list(smiles_list, cores=24):
    if not smiles_list:
        return [], []

    def _chunk_list(lst, n_chunks):
        k = max(1, len(lst) // n_chunks)
        return [lst[i:i + k] for i in range(0, len(lst), k)]

    chunks = _chunk_list(smiles_list, cores)

    results = Parallel(n_jobs=cores, backend="loky")(
        delayed(_smiles_chunk_to_selfies)(chunk)
        for chunk in chunks
    )

    valid_smiles = []
    selfies_list = []

    for vsmiles, selfies in results:
        valid_smiles.extend(vsmiles)
        selfies_list.extend(selfies)

    return valid_smiles, selfies_list

def build_padded_tensor(nhc_one_hot, device=None):

    max_seq_len = max(mat.shape[1] for mat in nhc_one_hot)

    padded = np.zeros(
        (len(nhc_one_hot), max_seq_len, nhc_one_hot[0].shape[0]),
        dtype=np.float32
    )

    for i, mat in enumerate(nhc_one_hot):
        seq_len = mat.shape[1]
        padded[i, :seq_len, :] = mat.T

    tensor = torch.from_numpy(padded)

    if device is not None:
        tensor = tensor.to(device)

    return tensor, max_seq_len


def build_index_tensor(nhc_one_hot):
    vocab_size = nhc_one_hot[0].shape[0]
    max_seq_len = max(mat.shape[1] for mat in nhc_one_hot)
    idx = np.full((len(nhc_one_hot), max_seq_len), vocab_size, dtype=np.int16)  # vocab_size = padding
    for i, mat in enumerate(nhc_one_hot):
        idx[i, :mat.shape[1]] = mat.argmax(axis=0)   # one-hot column -> token number
    return torch.from_numpy(idx), max_seq_len

def split_indices(n, train_ratio=0.8, val_ratio=0.1, seed=None):
    """Return (train_idx, val_idx, test_idx) as index lists for `n` molecules.

    Uses the same deterministic permutation as ``train_val_test_split`` so the
    indices returned here point to exactly the same train/val/test molecules.
    Handy when you need to map a subset (e.g. the validation molecules) back to
    positions in the full `nhc_smiles` / `all_latent_mu` arrays.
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


def train_val_test_split(data, train_ratio=0.8, val_ratio=0.1, seed=None):
    torch.cuda.empty_cache()
    train_idx, val_idx, test_idx = split_indices(
        data.size(0), train_ratio, val_ratio, seed
    )
    return data[train_idx], data[val_idx], data[test_idx]

class NHCDataset(Dataset):
    def __init__(self, one_hot_list):
        self.data = one_hot_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def train_val_split_indices(n, split_ratio=0.5):
    perm = torch.randperm(n).tolist()

    split = int(n * split_ratio)

    train_idx = perm[:split]
    val_idx = perm[split:]

    return train_idx, val_idx
