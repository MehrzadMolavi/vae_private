# Data-Driven Design of Gold Nanoclusters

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
  exports embeddings.
- `datasets/db_nhc/pipeline.py`: generates NHC representation `.npz` files and
  keeps NHC-specific postprocessing separate from the autoencoder package.
- `datasets/db_nhc/postprocessing_config.py`: keeps visualization, sweep,
  UMAP, Tanimoto and dataset-generation defaults out of the autoencoder
  training config.

## Command-line usage

Use the top-level CLI to run dataset workflows from a config file without
editing Python scripts:

```bash
python -m pip install -e .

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

The representation command saves a compressed `.npz` file under
`practice/representations/` by default. It contains SMILES, SELFIES, ligand
names, padded token-index representations, vocabulary symbols and the
deterministic train/validation/test split indices.

Other available commands:

```bash
cli list-autoencoder-models

cli nhc postprocess \
  --latent-output practice/latent/latent_<run_name>.npz \
  --run-name <run_name>
```

Suggested direction: keep `cli.py` as the thin dispatcher, keep reusable
autoencoder training in `autoencoder/pipeline.py`, and leave dataset-specific
generation/postprocessing in modules such as `datasets/db_nhc/pipeline.py`. As
BO becomes more structured, it can get its own command group, for example
`cli bopt train --config configs/bopt.yaml`.
