# Data-Driven Design of Gold Nanoclusters

For detailed flowcharts of the training CLI and the YAML configuration, see
[workflow/train.md](workflow/train.md) and [workflow/config.md](workflow/config.md).

## Installation

Install the package in editable mode from the repository root. This registers
the `c2mci` command (the same entry point is also available as `cli`):

```bash
pip install -e .
```

Some workflows need optional dependencies (extras), which can be combined:

| Extra | Needed for |
| --- | --- |
| `chem` | `c2mci data` (SELFIES, RDKit, joblib) |
| `analysis` | `c2mci analysis ...` (matplotlib, scikit-learn, UMAP, SELFIES, RDKit) |
| `plots` | plotting only (matplotlib, scikit-learn) |
| `test` | running the test suite (pytest) |

```bash
pip install -e ".[chem,analysis]"
```

FloDR projections (`c2mci analysis flodr`) additionally require the `flodr`
package, which is not part of the extras. Check the installation with
`c2mci --help`.

PCA, t-SNE and UMAP run on the GPU with RAPIDS `cuml` by default. When `cuml` or a
CUDA device is missing they fall back to the CPU (scikit-learn for PCA and t-SNE,
`umap-learn` for UMAP). `-dv/--device` selects the behaviour, as for `decay` and `export`: `auto` (default),
`cuda` (fail if no GPU) or `cpu` (force the CPU). FloDR is GPU-only. `cuml` is not
part of the extras; install the build matching your CUDA version.

## Symbols

* ``size_b``: batch size
* ``size_s``: max sequence length
* ``size_v``: vocabulary size
* ``size_x``: input size, usually ``size_s * size_v`` (is this correct?)
* ``size_z``: latent size
* ``size_output``: output size, usually ``size_v`` (is this correct?)


## Sample Configurations

The `configs/` directory contains sample YAML files that you can copy into a run
directory and edit. Every command takes its config file as a required argument
instead of silently relying on one fixed project default.

- `configs/data.yaml`: sample data-generation config (`dataset: nhc`).
- `configs/autoencoder.yaml`: sample autoencoder training config.
- `configs/bopt.yaml`: sample Bayesian optimization config placeholder.

Paths inside the YAML files are relative to the directory you run `c2mci` from.

## Code layout

- `cli.py`: the `c2mci` command-line entry point.
- `config.py`: loads the YAML files into settings objects.
- `preprocessing.py`: loads representation `.npz` files and converts
  token-index batches into model-ready tensors.
- `autoencoder/pipeline.py`: receives prepared settings, data and batch adapter;
  then builds the configured autoencoder, trains it, saves a checkpoint and
  exports embeddings and posterior statistics.
- `analysis/`: loads saved latents, runs PCA/t-SNE/UMAP/FloDR and decoded-interpolation
  decay, and writes figures plus numeric results.
- `datasets/db_nhc/pipeline.py`: generates NHC representation `.npz` files and
  keeps NHC-specific code separate from the autoencoder package.

## Command-line usage

The workflow has three steps: generate a representation file, train on it,
analyze the saved latents.

```bash
c2mci data configs/data.yaml            # 1. generate the representation .npz
c2mci train configs/autoencoder.yaml    # 2. train, save the model and the latents
c2mci analysis pca latents/<run_name>.npz   # 3. analyze the saved latents
```

### Generate the data

```bash
c2mci data configs/data.yaml
c2mci data configs/data.yaml --skip-roundtrip-check
```

Which ligands are enumerated is configured in the `ligands` section: `ligands.path`
points to a ligand library YAML (default: the built-in `configs/ligands.yaml`)
and `ligands.templates` lists the templates to generate (default `[bidentate]`;
available: `monodentate`, `bidentate`, `WW`, `WLW`, `WBL`, `WBLB`, `BLB`).
The library has a `fragments` section (roles `wingtip`, `right_wingtip`, `backbone`,
`linker`, each with a `tag`, optional `mirror: true` for fragments written with a
`[*]` attachment marker, and `items` as `[SMILES, name]` pairs) and a `templates`
section (each with `name`, `folder`, an ordered `slots` list of roles and an optional
`symmetry_tag`). Copy the built-in file to add fragments or define new templates.

The output path (`paths.path_output`), worker count (`runtime.num_cores`), seed,
split ratios and the optional xyz folder root (`paths.path_xyz_dir`, `null` by
default, meaning no xyz folders) are all set in the YAML. The command saves a
compressed `.npz` file containing SMILES, SELFIES, ligand names, padded
token-index representations, vocabulary symbols and the deterministic
train/validation/test split indices. `--skip-roundtrip-check` disables the
SELFIES round-trip validation. Re-running the command overwrites the configured
output.

### Train

```bash
c2mci train configs/autoencoder.yaml
```

This loads the representation file from `data.path`, trains the configured
autoencoder, and writes:

| Output | YAML field | `def` default |
| --- | --- | --- |
| Model checkpoint | `paths.path_model_save` | `./models/<run_name>.pt` |
| Latent archive | `paths.path_latent_output` | `./latents/<run_name>.npz` |
| TensorBoard logs | (derived) | `./tensorboard/<run_name>` |

Set `paths.path_latent_output: null` to skip the latent export. The run name is
built from the architecture and training settings (for example
`mlp_encoder_gru_decoder_vae_ld16_ep100_bs256_kld1_lr0.0001`), so runs with the
same settings share these destinations. There are no command-line overrides for
the data or output paths; edit the YAML (or copy it per experiment) instead.

Other options of `c2mci train`:

```bash
c2mci train configs/autoencoder.yaml --job          # write <run_name>_train.sh (slurm) instead of training
c2mci train configs/autoencoder.yaml --list-models  # list the registered architectures
```

New latent archives contain stable embeddings, VAE `mu` and `log_var`, source
row IDs, available SMILES/SELFIES/names, split labels, and a fingerprint linking
them to the saved model. These describe the final trained weights. Inference
preserves the random-number state and metadata order.

Saved split arrays must contain unique integer indices and must not overlap.
Invalid split archives are rejected when loading; valid archives can be reused.
Training loss and token accuracy exclude all-zero padding rows, and validation
accuracy weights each batch by its real token count. This is token accuracy,
not whole-molecule exact-match accuracy. Validation runs at the normal reporting
interval and at the final epoch, including for runs shorter than ten epochs.

### Sweep parameters

`c2mci train --sweep` writes one training YAML per parameter combination from a base
config, instead of training. Keys are dotted YAML paths, so any setting can be swept.
Each file is named after its run name and gets `paths.path_model_save` /
`paths.path_latent_output` set to `./models/<name>.pt` / `./latents/<name>.npz`. Every
config is validated before anything is written. With `--sweep`, at least one `-s` or
`-c` is required.

```bash
# every combination (cartesian product) of the -s options
c2mci train configs/autoencoder.yaml --sweep -s training.kld_alpha=0,1 -s autoencoder.params.size_z=16,64

# only specific combinations (-c, repeatable); -j also writes a slurm script per config
c2mci train configs/autoencoder.yaml --sweep -j \
    -c training.kld_alpha=0 \
    -c training.kld_alpha=1 \
    -c training.kld_alpha=1,training.kld_warmup_epochs=5,training.kld_cycle_epochs=10
```

Other sweep options: `-f KEY=V` (applied to every config), `-o DIR` (output directory,
default `configs`) and `-n` (dry run: validate and list). These flags are rejected
without `--sweep`. List values keep their brackets, for example
`-s "autoencoder.params.layers=[256,128],[64]"`. When the run name does not tell two
variants apart (for example a seed sweep), the differing values are appended to the name.

## Latent-space analysis

For guided Python walkthroughs without the CLI, see [Bootcamp/README.md](Bootcamp/README.md):
one notebook explains saved-latent PCA and another inspects and trains the VAE on
a laptop-sized subset using the existing project APIs.

Run individual analyses through the `analysis` command. The latent archive is a
positional argument. These commands use saved files and do not retrain the
autoencoder:

```bash
c2mci analysis pca latents/<run_name>.npz
c2mci analysis tsne latents/<run_name>.npz --n-sample 500 --perplexity 30 --seed 42
c2mci analysis umap latents/<run_name>.npz --n-neighbors 15 --min-dist 0.1
c2mci analysis flodr latents/<run_name>.npz
c2mci analysis decay latents/<run_name>.npz --model models/<run_name>.pt --n-pairs 50 --n-steps 11
```

Without `--out` the figure is written next to the latent file as
`<run_name>_<method>.png`. Projection commands also support `--color-by split`
or `--color-by log-variance`. All analyses support `--split all|train|valid|test`,
`--n-sample`, `--seed` and `--out`. Figures are saved without a GUI; numeric
coordinates or per-pair decay measurements are written beside the figure as an
NPZ file.

Decay defaults to `--similarity selfies-jaccard`, a SELFIES token-set comparison.
Use `--similarity morgan` for Morgan fingerprint Tanimoto similarity. A model
fingerprint mismatch is rejected before decoding.

Existing checkpoints can produce the richer latent archive without retraining:

```bash
c2mci analysis export --model models/<run_name>.pt --data data/nhc_ligand_representations.npz --out latents/analysis_latents.npz
c2mci analysis evaluate --model models/<run_name>.pt --data data/nhc_ligand_representations.npz   # test-set metrics
```

See [analysis/README.md](analysis/README.md) for the artifact schema, metric
definitions, options, and Python API.

Suggested direction: keep `cli.py` as the thin dispatcher, keep reusable
autoencoder training in `autoencoder/pipeline.py`, and leave dataset-specific
generation in modules such as `datasets/db_nhc/pipeline.py`. As BO becomes more
structured, it can get its own command group, for example
`c2mci bopt train configs/bopt.yaml`.

## Cluster submission

Generate a slurm script from a training YAML, then submit it:

```bash
c2mci train configs/autoencoder.yaml --job
sbatch <run_name>_train.sh
```

The script is created in the current directory from
[templates/default_slurm.sh](templates/default_slurm.sh). It requests one GPU and
two CPUs, activates the `vae_py313` pyenv environment, writes its log to
`outputs/<run_name>_train_<jobid>.out` (create the `outputs/` directory first), and
runs `c2mci train <config>`. Edit the template to change the environment or
resources; account, partition, memory and time limits can also be passed as
`sbatch` options.

Generate the representation archive once (for example in a CPU allocation, with
`runtime.num_cores` set in the data YAML) and reuse it for subsequent GPU jobs:

```bash
c2mci data configs/data.yaml
```

The training job reads the saved NPZ archive; it does not regenerate molecules.
Keep that archive on persistent storage visible to the compute nodes, and check
that `data.path` in the training YAML matches the generation output
(`paths.path_output`). Install the package (`pip install -e ".[chem,analysis]"`)
in your cluster environment first.

Each job uses `paths.path_model_save` from its YAML and may overwrite a previous
checkpoint. Use a distinct checkpoint path for each experiment. TensorBoard
and default latent-output paths depend on the configured run name, so jobs
with the same run name share those destinations.
