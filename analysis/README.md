# Latent-space analysis

This package implements PCA, t-SNE, UMAP, and decoded-interpolation decay for
the project's composed autoencoders. It imports no code from the old
implementation. Plotting and chemistry dependencies are imported only when
the selected analysis needs them.

Install the analysis dependencies in the same environment used for the CLI:

```bash
python -m pip install -e ".[analysis]"
```

All paths below are relative to the current working directory. Running from
the project root matches the sample YAML files and cluster script.

## Training artifacts

`nhc train --latent-output latents.npz` writes a compressed NPZ file for the
same final model saved at `paths.path_model_save`. Available fields are:

| Field | Shape | Meaning |
| --- | --- | --- |
| `embeddings` | `(N, L)` | Stable downstream embeddings; the mean for the current VAE |
| `mu`, `log_var` | `(N, L)` | Gaussian posterior parameters, when the encoder supplies them |
| `row_indices` | `(N,)` | Original representation row IDs |
| `smiles`, `selfies`, `names` | `(N,)` | Available molecule metadata in exactly the same order |
| `split` | `(N,)` | `train`, `valid`, `test`, or `unassigned` |
| `train_indices`, `valid_indices`, `test_indices` | variable | Source archive's split indices |
| `unique_symbols`, `size_s`, `size_v` | vocabulary/scalars | Tokenizer vocabulary and dimensions |
| `model_fingerprint` | scalar | SHA-256 of model architecture, constructor configuration, and weights |
| `path_checkpoint`, `path_source_data`, `run_name`, `architecture` | scalars | Artifact provenance |

The checkpoint also stores the fingerprint and training history. Models are
restored through their registered architecture and saved constructor settings,
so analysis does not depend on the current training YAML's model sizes.

Older checkpoints from the new implementation can be upgraded by exporting
statistics from their representation archive. This performs inference only:

```bash
python -m cli analysis export --model model.pt --data representations.npz --out latents.npz
```

Use `--device cpu` (the default) or a CUDA device, and `--batch-size` to bound
inference memory. The representation vocabulary and sequence length must match
the checkpoint. The source representation archive must contain SMILES or
SELFIES for chemical decay; geometry plots also work without molecule strings.
Exporting preserves model mode and CPU/CUDA random-number state.

Read archives with `np.load(path, allow_pickle=False)`. Existing NPZ files
containing only an `embeddings` matrix still work for geometry plots. For decay,
use `analysis export` to obtain the statistics, molecule metadata, and verified
model pairing.

## Projections

```bash
python -m cli analysis pca --latent latents.npz --out plots/pca.png --color-by split
python -m cli analysis tsne --latent latents.npz --out plots/tsne.png --perplexity 30 --n-sample 500 --seed 42
python -m cli analysis umap --latent latents.npz --out plots/umap.png --n-neighbors 15 --min-dist 0.1
```

`tsne` also accepts the alias `t-sne`. The available figure extensions are PNG,
PDF, and SVG. Every figure has a companion NPZ with `coordinates`, the method
and effective parameters, source row IDs, and available molecule metadata.
Without `--out`, results go to `practice/analysis/<method>_<latent-file-stem>`.

Common selection options:

- `--n-sample`: reproducible maximum sample size, sampled without replacement.
- `--seed`: seed for selection and stochastic projection algorithms; default 42.
- `--split all|train|valid|test`: filter saved split labels before sampling.
- `--color-by none|split|log-variance`: uncolored points, split categories, or
  mean posterior log variance. The last two require their saved metadata.

PCA supports a one-dimensional latent space by setting its second plot axis to
zero. t-SNE and UMAP need at least three selected rows. Perplexity and neighbor
count are capped by the selected sample count. UMAP uses random initialization
to support small datasets without a spectral-initialization size failure.

## Similarity decay

```bash
python -m cli analysis decay --latent latents.npz --model model.pt --out plots/decay.png --n-pairs 50 --n-steps 11 --seed 42
python -m cli analysis decay --latent latents.npz --model model.pt --similarity morgan --fp-radius 2 --fp-bits 2048
```

Each sampled pair has distinct source row IDs. Pairs can repeat across draws, as in
the original analysis. At each evenly spaced fraction from zero to one, the
matching model decodes a straight-line interpolation between the latent means.
The decoded molecule is compared with the **original start molecule**. The
zero-fraction similarity may therefore be below one if reconstruction is imperfect.

The metrics have distinct meanings:

- `selfies-jaccard` (default): intersection-over-union of SELFIES token sets.
  This preserves the old CLI's computation; counts and token order are ignored.
- `morgan`: Tanimoto similarity between RDKit Morgan bit fingerprints of the
  original and decoded molecules. Radius and bit count are configurable.

Decay restores the model and vocabulary from the checkpoint and rejects a
fingerprint mismatch. It uses CPU by default; pass `--device cuda` to decode
on a GPU. `--batch-size` controls how many interpolation points are decoded
together. Projections and decay use the same sampling and split options.

The numeric companion NPZ includes `fractions`, the full `(pairs, steps)`
`similarities` matrix, `mean_similarity`, `std_similarity`, `valid_counts`,
`pair_row_indices`, `decoded_selfies`, and `latent_distances`. Invalid decodes
are NaN and excluded from averages; counts make those exclusions visible.
Steps with no valid decodes remain NaN, and a run with no valid decodes fails.
The shaded band is one standard deviation across valid pairs, not a confidence
interval. The existing model's decoding and sequence-length behavior is used.

## Python API

```python
from analysis.data import LatentDataset
from analysis.projections import DimensionalityReducer
from analysis.decay import LatentDistance
from autoencoder.inference import load_autoencoder_checkpoint

data = LatentDataset.load("latents.npz").select(n_sample=500, seed=42)
projection = DimensionalityReducer(data).run_pca("plots/pca.png")
model, checkpoint = load_autoencoder_checkpoint("model.pt", device="cpu")
decay = LatentDistance(data, model, checkpoint["tokenizer"]).compute(n_pairs=20)
decay.save("plots/decay.png", data)
```

`analysis/pipeline.py` contains the corresponding file-to-file application
workflows. `data.py` validates and selects aligned rows, `projections.py`
computes geometry, `decay.py` computes similarity, and `plotting.py` saves
headless figures.
