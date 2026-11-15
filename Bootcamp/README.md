# C2MCI bootcamp

Open either notebook and run its cells from top to bottom. Both locate the
repository from the project root or the `Bootcamp/` directory and import its
Python modules directly; neither invokes the CLI.

1. [01_evaluation_pca.ipynb](01_evaluation_pca.ipynb): inspect an existing latent
   archive, select rows, unpack PCA mathematically, use the shared projection
   API, inspect the figure and numeric sidecar, and trace points to molecules.
2. [02_training.ipynb](02_training.ipynb): inspect saved
   representations and split assignments, prepare a small subset, inspect the
   MLP/GRU VAE and tensor shapes, examine the loss and gradients, train with the
   shared trainer, evaluate, save/reload a checkpoint, and export latents for PCA.

Use the Python environment where the project is installed. If setting up a new
environment, run these commands from the repository root:

```bash
pip install -e ".[plots]" jupyterlab ipykernel
python -m jupyter lab
```

Select that environment as the notebook kernel in Jupyter or VS Code. There
are no automatic package installations or data-generation jobs in the notebooks.
`chem` is only needed if you generate the representation archive separately.

The evaluation notebook defaults to the first alphabetically sorted
`practice/latent/*.npz` file and prints the chosen path. Set `LATENT_PATH` in
its parameters cell to select a particular experiment or the training notebook's
output; latents written by `c2mci train` go to `./latents/<run_name>.npz` by default,
not to `practice/latent/`. It selects at most 2,000 rows. The training notebook defaults to
`practice/representations/nhc_ligand_representations.npz`, samples at most
256/64/64 rows from the existing train/valid/test splits, uses a smaller instance
of the same architecture, and runs three epochs on CPU. Its parameter cell
lets you restore the YAML architecture or change those limits.

These archives are local inputs and are not included in a fresh clone. Missing
inputs produce a message identifying the required file. Generate representations
with `c2mci data configs/data.yaml` (see the root README), or obtain your own local
copy, and point the notebook's source path at it. Evaluation additionally
needs saved latents from training or an inference export of a matching checkpoint.

`data.py` contains just one helper: `read_rows(path, key, rows)`. For example,
`read_rows(path, "smiles", [0, 5, 10])` returns three molecular strings.
It uses ordinary NumPy indexing. Because the practice archives are large, the
helper temporarily unpacks one array to disk instead of loading it all into RAM.
The temporary file is removed automatically. Allow a few gigabytes of free disk
space for the largest string array. You can use the helper without studying its
file-handling details; the notebooks focus on the data and model objects.
Training preserves source split membership and stores a mapping from subset
row IDs back to original archive row IDs.

Each execution writes a separate directory under `practice/bootcamp/`, including
checkpoints, compact input archives, latents, plots, histories, and TensorBoard
events. Re-running from the setup cell creates a fresh directory. Low scores
after three epochs are expected; this is an architecture and workflow exercise,
not a trained chemistry model or a performance benchmark.

Commit notebook source with outputs cleared (VS Code: **Clear All Outputs**, then
save; JupyterLab: **Edit > Clear Outputs of All Cells**, then save). The committed
notebooks have no execution outputs. Git does not automatically remove outputs
embedded in a saved `.ipynb` file.

The repository ignores `practice/`, `runs/`, and `latest_Images/`. This covers all
bootcamp artifacts, but does not exclude arbitrary results saved elsewhere or
files that were already tracked. At creation time, the older
`datasets/db_nhc/nhc_vae_model.pt` and `datasets/db_nhc/nearest_neighbours.csv`
were tracked. Keep new experiments in the ignored directories. To stop sharing
an existing tracked result, explicitly remove it from Git's index in a separate
change; adding an ignore rule alone does not remove it from the repository or
its history. A push transfers committed history, so inspect staged changes before
committing.
