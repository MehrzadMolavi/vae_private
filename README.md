# Data-Driven Design of Gold Nanoclusters

For detailed flowchart images of the training CLI and YAML configuration,
see [workflow/README.md](workflow/README.md).

## Symbols

* ``size_b``: batch size
* ``size_s``: max sequence length
* ``size_v``: vocabulary size
* ``size_x``: input size, usually ``size_s * size_v`` (is this correct?)
* ``size_z``: latent size
* ``size_output``: output size, usually ``size_v`` (is this correct?)


## Sample Configurations

The `configs/` directory contains sample YAML files users can copy into a run
directory and edit. The CLI expects a config file for each run instead of
silently relying on one fixed project default.

- `configs/data.yaml`: sample data-generation config. It uses `dataset: nhc`.
- `configs/autoencoder.yaml`: sample autoencoder training config.
- `configs/bopt.yaml`: sample Bayesian optimization config placeholder.

- `preprocessing.py`: loads representation `.npz` files and converts
  token-index batches into model-ready tensors.
- `autoencoder/pipeline.py`: receives prepared settings, data and batch adapter;
  then builds the configured autoencoder, trains it, saves a checkpoint and
  exports embeddings and posterior statistics.
- `analysis/`: loads saved latents, runs PCA/t-SNE/UMAP and decoded-interpolation
  decay, and writes figures plus numeric results.
- `datasets/db_nhc/pipeline.py`: generates NHC representation `.npz` files and
  keeps NHC-specific postprocessing separate from the autoencoder package.

## Command-line usage

Use the top-level CLI to run dataset workflows from a config file without
editing Python scripts:

```bash
python -m pip install -e ".[chem,analysis]"

cli nhc generate-representations --config configs/data.yaml
cli nhc train \
  --config configs/autoencoder.yaml \
  --data practice/representations/nhc_ligand_representations.npz
```

Useful options:

```bash
cli nhc train \
  --config configs/autoencoder.yaml \
  --data practice/representations/nhc_ligand_representations.npz \
  --latent-output practice/latent/example_latents.npz
```

This trains the configured autoencoder on `data.path`, saves the checkpoint
from `paths.path_model_save`, and exports latent embeddings under
`practice/latent/` unless `--no-latent-export` is passed. Pass `--data` to
override `data.path` for a single run.

New latent archives contain stable embeddings, VAE `mu` and `log_var`, source
row IDs, available SMILES/SELFIES/names, split labels, and a fingerprint linking
them to the saved model. These describe the final trained weights. Inference
preserves the random-number state and metadata order.

The representation command saves a compressed `.npz` file under
`practice/representations/` by default. It contains SMILES, SELFIES, ligand
names, padded token-index representations, vocabulary symbols and the
deterministic train/validation/test split indices.

Saved split arrays must contain unique integer indices and must not overlap.
Invalid split archives are rejected when loading; valid archives can be reused.
Training loss and token accuracy exclude all-zero padding rows, and validation
accuracy weights each batch by its real token count. This is token accuracy,
not whole-molecule exact-match accuracy. Validation runs at the normal reporting
interval and at the final epoch, including for runs shorter than ten epochs.

Other available commands:

```bash
cli list-autoencoder-models

cli nhc postprocess \
  --latent-output practice/latent/latent_<run_name>.npz \
  --run-name <run_name>
```

## Latent-space analysis

For guided Python walkthroughs without the CLI, see [Bootcamp/README.md](Bootcamp/README.md):
one notebook explains saved-latent PCA and another inspects and trains the VAE on
a laptop-sized subset using the existing project APIs.

Run individual analyses through the top-level `analysis` command. These commands
use saved files and do not retrain the autoencoder:

```bash
python -m cli analysis pca --latent practice/latent/example_latents.npz --out practice/analysis/pca.png
python -m cli analysis tsne --latent practice/latent/example_latents.npz --n-sample 500 --perplexity 30 --seed 42
python -m cli analysis umap --latent practice/latent/example_latents.npz --n-neighbors 15 --min-dist 0.1
python -m cli analysis decay --latent practice/latent/example_latents.npz --model practice/autoencoder_model.pt --n-pairs 50 --n-steps 11
```

Projection commands also support `--color-by split` or `--color-by log-variance`.
All four analyses support `--split all|train|valid|test`, `--n-sample`, `--seed`,
and `--out`. Figures are saved without a GUI; numeric coordinates or per-pair
decay measurements are written beside the figure as an NPZ file.

Decay defaults to `--similarity selfies-jaccard`, matching the old CLI's
SELFIES token-set comparison. Use `--similarity morgan` for Morgan fingerprint
Tanimoto similarity. A model fingerprint mismatch is rejected before decoding.

Existing checkpoints from this implementation can produce the richer latent
archive without retraining:

```bash
python -m cli analysis export --model practice/autoencoder_model.pt --data practice/representations/nhc_ligand_representations.npz --out practice/latent/analysis_latents.npz
```

See [analysis/README.md](analysis/README.md) for the artifact schema, metric
definitions, options, and Python API. The existing `nhc postprocess` command
delegates to the shared analysis package for PCA and t-SNE.

Suggested direction: keep `cli.py` as the thin dispatcher, keep reusable
autoencoder training in `autoencoder/pipeline.py`, and leave dataset-specific
generation/postprocessing in modules such as `datasets/db_nhc/pipeline.py`. As
BO becomes more structured, it can get its own command group, for example
`cli bopt train --config configs/bopt.yaml`.

## Cluster submission

The root [gpu.sh](gpu.sh) launches this implementation through
`python -m cli nhc train`. It requests one GPU and eight CPUs and selects
the `vae_py313` pyenv environment. It checks CUDA, the YAML configuration,
and the representation archive before training. Submit from the project root:

```bash
sbatch gpu.sh
sbatch gpu.sh configs/my_experiment.yaml --data practice/representations/my_data.npz
```

The first argument is the training YAML; later arguments are passed to
`nhc train`, including `--data`, `--latent-output`, and `--no-latent-export`.
Paths inside YAML files are relative to the project working directory.
Account, partition, memory, and time limits can be supplied as `sbatch` options
according to your cluster's requirements.

Generate the representation archive once in a CPU allocation using the same
Python environment, then reuse it for subsequent GPU jobs:

```bash
python -m cli nhc generate-representations --config configs/data.yaml --cores "$SLURM_CPUS_PER_TASK"
```

The training job reads the saved NPZ archive; it does not regenerate molecules.
Keep that archive on persistent storage visible to the compute nodes. Check
that `data.path` in the training YAML matches the generation output, or supply
`--data`. Re-running the generation command overwrites its configured output.

Set `C2MCI_PYENV_ENV` to select another pyenv environment. To use an environment
already activated through conda, modules, or a virtualenv:

```bash
C2MCI_PYENV_ENV='' sbatch gpu.sh
```

Set `C2MCI_ROOT` to the absolute project path if submitting from outside this
checkout. Install the dependencies from [pyproject.toml](pyproject.toml) in
your cluster environment; `python -m pip install -e ".[chem,plots]"` includes
generation and plotting dependencies. The source CLI can also run directly
with `python -m cli` without installing a console entry point.

Each job uses `paths.path_model_save` from its YAML and may overwrite a previous
checkpoint. Use a distinct checkpoint path for each experiment. TensorBoard
and default latent-output paths depend on the configured run name, so jobs
with the same run name share those destinations.
