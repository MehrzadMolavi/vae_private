#!/usr/bin/env python
# coding: utf-8

# # VAE Training
# 
# Covers: data generation → tokenisation → model training → checkpoint saving → latent space visualisation.
# 
# Run `bo.ipynb` separately once a checkpoint exists.

# ## 1. Imports

# In[1]:


import numpy as np
import torch
import random
from config import (
    DEVICE,
    SEED,
    XYZ_DIR,
    RUN_NAME,
    TENSORBOARD_LOG_DIR,
    TSNE_SAVE_PATH,
    UMAP_SAVE_PATH,
    PCA_SAVE_PATH,
    TRAIN_CURVE_SAVE_PATH,
    COLOR_UMAP_BY_CLUSTER,
)
from data import (
    NHC_WATER,
    generate_nhc_smiles,
    smiles_to_selfies_list,
    build_padded_tensor,
    train_val_test_split
)
from train import build_vae, train, save_checkpoint, set_seed
from evaluate import (
    plot_pca_latent,
    plot_tsne_latent,
    plot_umap_latent,
    plot_training_curve,
)

set_seed(SEED)

print("Device:", DEVICE)
print("Run name:", RUN_NAME)
print("Seed:", SEED)


# ## 2. Generate molecules

# In[2]:


import os
cores = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
nhc_smiles, nhc_names = generate_nhc_smiles(xyz_dir=XYZ_DIR, cores=cores)
print(f"Unique valid molecules : {len(nhc_smiles)}")

nhc_smiles, nhc_selfies = smiles_to_selfies_list(nhc_smiles, cores=cores)
print(f"SELFIES-encodable      : {len(nhc_selfies)}")


# ## 3. Tokenise

# In[3]:


import random
from tokenizer import build_vocabulary, encode_selfies_to_indices, decode_indices

unique_symbols, symbol_to_index, index_to_symbol = build_vocabulary(nhc_selfies)
vocab_size = len(unique_symbols)
print(f"Vocabulary size: {vocab_size} tokens", flush=True)

data, max_seq_len = encode_selfies_to_indices(nhc_selfies, symbol_to_index)

for i in random.sample(range(len(nhc_selfies)), min(1000, len(nhc_selfies))):
    assert decode_indices(data[i], index_to_symbol) == nhc_selfies[i], f"Round-trip failed at {i}"
print("Index round-trip (1000 samples): OK", flush=True)
print(f"Tensor shape: {data.shape}  (N, max_seq_len={max_seq_len}, vocab={vocab_size})", flush=True)
data_train, data_valid, data_test = train_val_test_split(
    data, train_ratio=0.8, val_ratio=0.1, seed=SEED
)
print(
    f"Train: {len(data_train)}  |  Valid: {len(data_valid)}  |  Test: {len(data_test)}"
)


# ## 5a. Monitor training in TensorBoard
# 
# Run the cell below **before** training. It launches TensorBoard inside the
# notebook so you can watch `Loss/train` and `Recon/train` · `Recon/valid`
# update live while the next cell trains.
# 
# On the GPU cluster you can instead run in a terminal:
# `tensorboard --logdir runs --port 6006` and open the forwarded port.
# 

# ## 5. Train VAE

# In[ ]:


from torch.utils.data import DataLoader

train_loader = DataLoader(data_train, batch_size=4, shuffle=True)
val_loader = DataLoader(data_valid, batch_size=4)

in_dim = max_seq_len * vocab_size
encoder, decoder = build_vae(in_dim=in_dim, vocab_size=vocab_size, device=DEVICE)
encoder, decoder, history = train(
    encoder,
    decoder,
    train_loader,
    val_loader,
    max_seq_len,
    vocab_size,
    device=DEVICE,
)


# ## 5b. Training curve
# 
# Plots ELBO loss and reconstruction quality, saved as `TRAIN_CURVE_SAVE_PATH`.
# 

# In[ ]:


plot_training_curve(
    history,
    save_path=TRAIN_CURVE_SAVE_PATH,
)
print("Saved training curves with prefix:", TRAIN_CURVE_SAVE_PATH)


# ## 6. Save checkpoint

# In[ ]:


save_checkpoint(encoder, decoder, unique_symbols, symbol_to_index, max_seq_len)


# ## 7. Latent space — PCA

# In[ ]:


from evaluate import encode_all_molecules

all_latent_mu = encode_all_molecules(encoder, data, device=DEVICE)
print(f"Latent matrix: {all_latent_mu.shape}")

labels = [f"mol {i}" for i in range(len(nhc_selfies))]
plot_pca_latent(all_latent_mu, labels=labels, save_path=PCA_SAVE_PATH)


# ## 8. Latent space — t-SNE with known λmax

# In[ ]:


plot_tsne_latent(
    all_latent_mu,
    nhc_smiles,
    NHC_WATER,
    save_path=TSNE_SAVE_PATH,
)


# ## 9. Visualise reconstructed molecules

# In[ ]:


# import selfies as sf
# from rdkit.Chem import MolFromSmiles
# from rdkit.Chem.Draw import MolsToGridImage

# encoder.eval()
# decoder.eval()
# idx_to_symbol = {v: k for k, v in symbol_to_index.items()}

# orig_mols, recon_mols, legends = [], [], []

# with torch.no_grad():
#     for i in range(data.size(0)):
#         # original
#         orig_mol = MolFromSmiles(nhc_smiles[i])

#         # reconstructed: encode -> sample z -> decode token by token
#         inp_flat = data[i].unsqueeze(0).flatten(start_dim=1)
#         z, mu, log_var = encoder(inp_flat)
#         z_in = z.unsqueeze(0)
#         hidden = decoder.init_hidden(batch_size=1)
#         tokens = []
#         for _ in range(max_seq_len):
#             out_t, hidden = decoder(z_in, hidden)
#             tokens.append(out_t[0, 0].argmax().item())

#         recon_selfies = "".join(
#             idx_to_symbol.get(t, "")
#             for t in tokens
#             if idx_to_symbol.get(t, "") not in ("[nop]", "")
#         )
#         try:
#             recon_smi = sf.decoder(recon_selfies) if recon_selfies else None
#             recon_mol = MolFromSmiles(recon_smi) if recon_smi else None
#         except Exception:
#             recon_mol = None

#         orig_mols.append(orig_mol)
#         recon_mols.append(recon_mol)
#         match = "✓" if (recon_mol and orig_mol and recon_smi == nhc_smiles[i]) else "✗"
#         legends.append(
#             f"mol {i}  {match}\nOrig:  {nhc_smiles[i][:30]}\nRecon: {recon_smi[:30] if recon_smi else 'FAILED'}"
#         )

# # Interleave originals and reconstructions side by side
# all_mols, all_legends = [], []
# for o, r, leg in zip(orig_mols, recon_mols, legends):
#     all_mols.append(o)
#     all_legends.append(f"ORIGINAL\n{leg.split(chr(10))[1].replace('Orig:  ', '')}")
#     all_mols.append(r if r else MolFromSmiles("C"))  # placeholder if decode failed
#     all_legends.append(f"RECONSTRUCTED\n{leg.split(chr(10))[2].replace('Recon: ', '')}")

# img = MolsToGridImage(
#     all_mols,
#     molsPerRow=4,
#     subImgSize=(350, 280),
#     legends=all_legends,
# )
# img


# ## 10. Visualising the Neighour of Each point in the Latent Space

# In[ ]:


import pandas as pd
from rdkit.Chem import PandasTools
from IPython.display import HTML

from evaluate import knn_latent_space

# 1. get the k nearest neighbours in latent space
dist, idx = knn_latent_space(all_latent_mu, molecule_index=3, k=5)

# 2. collect query + neighbours into one list
query_idx = 7
rows = [
    {
        "rank": "query",
        "index": query_idx,
        "distance": 0.0,
        "SMILES": nhc_smiles[query_idx],
    }
]

for rank, (d, i) in enumerate(zip(dist, idx), start=1):
    rows.append(
        {
            "rank": rank,
            "index": int(i),
            "distance": float(d),
            "SMILES": nhc_smiles[int(i)],
        }
    )

df = pd.DataFrame(rows)

# 3. add a column holding RDKit Mol objects -> rendered as 2D depictions
PandasTools.AddMoleculeColumnToFrame(df, smilesCol="SMILES", molCol="Structure")

# 4. show the table with images
df["distance"] = df["distance"].map(lambda x: f"{x:.3f}")
HTML(df.to_html(escape=False))


# In[ ]:


import torch, os, socket

print("Host:", socket.gethostname())
print("CUDA available:", torch.cuda.is_available())
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("Slurm job ID:", os.environ.get("SLURM_JOB_ID"))

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"Free {free/1e9:.2f} GB / Total {total/1e9:.2f} GB")

