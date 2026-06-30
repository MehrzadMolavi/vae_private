#!/usr/bin/env python
# coding: utf-8

# # VAE Training
# 
# Covers: data generation → tokenisation → model training → checkpoint saving → latent space visualisation.
# 
# Run `bo.ipynb` separately once a checkpoint exists.

# ## 1. Imports

# In[7]:


import numpy as np
import torch
import random
from config import (
    DEVICE,
    NUM_CORES,
    XYZ_DIR,
    RUN_NAME,
    BATCH_SIZE,
    TENSORBOARD_LOG_DIR,
    TSNE_SAVE_PATH,
    UMAP_SAVE_PATH,
    PCA_SAVE_PATH,
    TRAIN_CURVE_SAVE_PATH,
    COLOR_UMAP_BY_CLUSTER,
    UMAP_N_CLUSTERS,
)
from torch.utils.data import DataLoader, Subset
from data import (
    NHC_WATER,
    generate_nhc_smiles,
    smiles_to_selfies_list,
    build_padded_tensor,
    train_val_split_indices, NHCDataset
)
from tokenizer import build_vocabulary, encode_selfies, decode_one_hot
from train import build_vae, train, evaluate_test_quality, save_checkpoint
from evaluate import plot_pca_latent, plot_tsne_latent, plot_umap_latent, plot_training_curve

print("Device:", DEVICE)
print("Run name:", RUN_NAME)


# ## 2. Generate molecules

# In[8]:


nhc_smiles, nhc_names = generate_nhc_smiles(xyz_dir=XYZ_DIR, cores=NUM_CORES)
print(f"Unique valid molecules : {len(nhc_smiles)}")

nhc_smiles, nhc_selfies = smiles_to_selfies_list(nhc_smiles, cores=NUM_CORES)
print(f"SELFIES-encodable      : {len(nhc_selfies)}")


# ## 3. Tokenise

# In[9]:


# -------------------------
# 1. Vocabulary + encoding
# -------------------------
unique_symbols, symbol_to_index, index_to_symbol = build_vocabulary(nhc_selfies)
vocab_size = len(unique_symbols)

print(f"Vocabulary size: {vocab_size} tokens")

nhc_one_hot = encode_selfies(nhc_selfies, symbol_to_index)

# sanity check
for i, (mat, selfie) in enumerate(zip(nhc_one_hot, nhc_selfies)):
    assert decode_one_hot(mat, index_to_symbol) == selfie, f"Round-trip failed at {i}"

print("One-hot round-trip: OK")


# -------------------------
# 2. GLOBAL FIXED SEQ LEN
# -------------------------
GLOBAL_MAX_SEQ_LEN = max(x.shape[1] for x in nhc_one_hot)


# -------------------------
# 3. Dataset wrapper
# -------------------------
class NHCDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


dataset = NHCDataset(nhc_one_hot)


# -------------------------
# 4. FIXED collate function
# -------------------------
def collate_pad(batch):
    vocab_size = batch[0].shape[0]

    out = np.zeros(
        (len(batch), GLOBAL_MAX_SEQ_LEN, vocab_size),
        dtype=np.float32
    )

    for i, mat in enumerate(batch):
        seq_len = mat.shape[1]
        out[i, :seq_len, :] = mat.T

    return torch.from_numpy(out)


# -------------------------
# 5. Train / Val / Test split (indices only)
# -------------------------
def train_val_test_split_indices(n, train_ratio=0.8, val_ratio=0.1):
    perm = torch.randperm(n).tolist()
    train_split = max(1, int(n * train_ratio))
    val_split = train_split + max(1, int(n * val_ratio))
    return perm[:train_split], perm[train_split:val_split], perm[val_split:]


train_idx, val_idx, test_idx = train_val_test_split_indices(len(dataset), 0.8, 0.1)


print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")


# -------------------------
# 6. DataLoaders
# -------------------------
train_loader = DataLoader(
    Subset(dataset, train_idx),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_pad,
    num_workers=NUM_CORES,
    pin_memory=True
)

val_loader = DataLoader(
    Subset(dataset, val_idx),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_pad,
    num_workers=NUM_CORES,
    pin_memory=True
)

test_loader = DataLoader(
    Subset(dataset, test_idx),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_pad,
    num_workers=NUM_CORES,
    pin_memory=True
)


# -------------------------
# 7. Model dimension (FIXED)
# -------------------------
batch = next(iter(train_loader))

print("batch shape:", batch.shape)

seq_len = batch.shape[1]
vocab_size = batch.shape[2]

in_dim = seq_len * vocab_size

print("flatten shape:", batch.flatten(1).shape)
print("expected in_dim:", in_dim)


# -------------------------
# 8. Build model
# -------------------------
encoder, decoder = build_vae(
    in_dim=in_dim,
    vocab_size=vocab_size,
    device=DEVICE
)


# -------------------------
# 9. Train
# -------------------------
encoder, decoder, history = train(
    encoder,
    decoder,
    train_loader,
    val_loader,
    max_seq_len=GLOBAL_MAX_SEQ_LEN,
    device=DEVICE,
)

# ## 5a. Test evaluation
#
# One-time check on the held-out test set, which the model never saw during
# training or early stopping.

test_quality = evaluate_test_quality(
    encoder, decoder, test_loader, max_seq_len=GLOBAL_MAX_SEQ_LEN, device=DEVICE
)
print(f"Test reconstruction quality: {test_quality:.1f}%")

# ## 5b. Training curve
# 
# Plots ELBO loss and reconstruction quality, saved as `TRAIN_CURVE_SAVE_PATH`.
# 

# In[14]:


plot_training_curve(
    history,
    save_path=TRAIN_CURVE_SAVE_PATH,
)
print("Saved training curves with prefix:", TRAIN_CURVE_SAVE_PATH)


# ## 6. Save checkpoint

# In[12]:


save_checkpoint(encoder, decoder, unique_symbols, symbol_to_index, max_seq_len)


# ## 7. Latent space — PCA

# In[13]:


from bo import encode_all_molecules

all_latent_mu = encode_all_molecules(encoder, data, device=DEVICE)
print(f"Latent matrix: {all_latent_mu.shape}")

plot_pca_latent(all_latent_mu, save_path=PCA_SAVE_PATH)


# ## 8. Latent space — t-SNE with known λmax

# In[14]:


plot_tsne_latent(
    all_latent_mu,
    nhc_smiles,
    NHC_WATER,
    title="NHC VAE — latent space (t-SNE)",
    save_path=TSNE_SAVE_PATH,
)


# ## 8b. Latent space — UMAP with known λmax

# In[14]:


plot_umap_latent(
    all_latent_mu,
    nhc_smiles,
    NHC_WATER,
    title="NHC VAE — latent space (UMAP)",
    save_path=UMAP_SAVE_PATH,
    color_by_cluster=COLOR_UMAP_BY_CLUSTER,
    n_clusters=UMAP_N_CLUSTERS,
)


# ## 9. Visualise reconstructed molecules

# In[ ]:


import selfies as sf
from rdkit.Chem import MolFromSmiles
from rdkit.Chem.Draw import MolsToGridImage

encoder.eval()
decoder.eval()
idx_to_symbol = {v: k for k, v in symbol_to_index.items()}

orig_mols, recon_mols, legends = [], [], []

with torch.no_grad():
    for i in range(data.size(0)):
        # original
        orig_mol = MolFromSmiles(nhc_smiles[i])

        # reconstructed: encode -> sample z -> decode token by token
        inp_flat = data[i].unsqueeze(0).flatten(start_dim=1)
        z, mu, log_var = encoder(inp_flat)
        z_in = z.unsqueeze(0)
        hidden = decoder.init_hidden(batch_size=1)
        tokens = []
        for _ in range(max_seq_len):
            out_t, hidden = decoder(z_in, hidden)
            tokens.append(out_t[0, 0].argmax().item())

        recon_selfies = "".join(
            idx_to_symbol.get(t, "")
            for t in tokens
            if idx_to_symbol.get(t, "") not in ("[nop]", "")
        )
        try:
            recon_smi = sf.decoder(recon_selfies) if recon_selfies else None
            recon_mol = MolFromSmiles(recon_smi) if recon_smi else None
        except Exception:
            recon_mol = None

        orig_mols.append(orig_mol)
        recon_mols.append(recon_mol)
        match = "✓" if (recon_mol and orig_mol and recon_smi == nhc_smiles[i]) else "✗"
        legends.append(
            f"mol {i}  {match}\nOrig:  {nhc_smiles[i][:30]}\nRecon: {recon_smi[:30] if recon_smi else 'FAILED'}"
        )

# Interleave originals and reconstructions side by side
all_mols, all_legends = [], []
for o, r, leg in zip(orig_mols, recon_mols, legends):
    all_mols.append(o)
    all_legends.append(f"ORIGINAL\n{leg.split(chr(10))[1].replace('Orig:  ', '')}")
    all_mols.append(r if r else MolFromSmiles("C"))  # placeholder if decode failed
    all_legends.append(f"RECONSTRUCTED\n{leg.split(chr(10))[2].replace('Recon: ', '')}")

img = MolsToGridImage(
    all_mols,
    molsPerRow=4,
    subImgSize=(350, 280),
    legends=all_legends,
)
img

