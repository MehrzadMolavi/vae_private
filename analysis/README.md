# Latent-space analysis

This package implements PCA, t-SNE, UMAP, FloDR, and decoded-interpolation decay
for the project's composed autoencoders. Plotting and chemistry dependencies are
imported only when the selected analysis needs them.

Install the package with the analysis dependencies, which provides the `c2mci`
command used below (FloDR also needs the separate `flodr` package):

```bash
pip install -e ".[analysis]"
```

All paths below are relative to the current working directory. Running from
the project root matches the sample YAML files and cluster script.

## Training artifacts

`c2mci train` writes (to `paths.path_latent_output`) a compressed NPZ file for the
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

Existing checkpoints can be upgraded by exporting statistics from their
representation archive. This performs inference only:

```bash
c2mci analysis export model.pt representations.npz latents.npz
```

### Scoring a pre-trained model

`analysis evaluate` reports reconstruction metrics of a saved checkpoint on the test split
(or `--split train|valid|all`) without retraining. They are the same metrics training logs
(token accuracy, sequence accuracy, and molecule accuracy/decode rate when the vocabulary
has an EOS token):

```bash
c2mci analysis evaluate model.pt representations.npz              # test split
c2mci analysis evaluate model.pt representations.npz -sp valid -o metrics.json
c2mci analysis evaluate model.pt representations.npz --worst 20 -o worst.json   # 20 worst structures
```

`--worst N` (`-w`) also lists the `N` structures of the split with the highest percentage of wrongly
predicted tokens (PAD and the EOS target are not counted; a position is also wrong if an EOS was
predicted earlier). Each entry has its rank, row index in the representation file, name, SMILES,
SELFIES and wrong/real token counts; with `-o` they are saved under `worst` in the JSON file.

The representation file must match the checkpoint's vocabulary and sequence length; rows
come from its saved split indices, so use the same file the model was trained on to score
the original test set.

Use `--device` (`-dv`; `auto` by default, which picks CUDA, then MPS, then CPU; or `cpu`, `cuda`, `cuda:N`), and `--batch-size` to bound
inference memory. The representation vocabulary and sequence length must match
the checkpoint. The source representation archive must contain SMILES or
SELFIES for chemical decay; geometry plots also work without molecule strings.
Exporting preserves model mode and CPU/CUDA random-number state.

Read archives with `np.load(path, allow_pickle=False)`. Existing NPZ files
containing only an `embeddings` matrix still work for geometry plots. For decay,
use `analysis export` to obtain the statistics, molecule metadata, and verified
model pairing.

## Projections

The latent archive is a positional argument of every analysis command:

```bash
c2mci analysis pca latents.npz --out plots/pca.png --color-by split
c2mci analysis tsne latents.npz --out plots/tsne.png --perplexity 30 --n-sample 500 --seed 42
c2mci analysis umap latents.npz --out plots/umap.png --n-neighbors 15 --min-dist 0.1
c2mci analysis flodr latents.npz --out plots/flodr.png
c2mci analysis flodr latents.npz --w 20 --axes heat --max-iter 2000 --no-density --quiet
c2mci analysis pca latents.npz --device cpu   # force scikit-learn instead of cuML
```

FloDR options: `--w` (distance-order weight, default 50), `--axes variance|heat`, `--density/--no-density`
(residual density fit, default on), `--max-iter` (training steps, default FloDR's own) and `--quiet`
(hide the progress bar). They are saved in the numeric `.npz`.

`--device` (`-dv`) works the same way for projections, `decay` and `export`, and is `auto`
by default. For PCA, t-SNE and UMAP, `auto` uses the GPU through `cuml` when it and a CUDA
device are available, and otherwise falls back to scikit-learn (PCA, t-SNE) and `umap-learn`
(UMAP). `cuda` (or `cuda:N`) raises an error when no GPU is found and `cpu` forces the CPU.
FloDR is only available on the GPU, so it fails with a clear error under `--device cpu` or
when no GPU is present. The device that ran is saved as `device` in the numeric `.npz` next
to each figure.

The available figure extensions are PNG,
PDF, and SVG. Every figure has a companion NPZ with `coordinates`, the method
and effective parameters, source row IDs, and available molecule metadata.
Without `--out`, results go next to the latent file as `<latent-file-stem>_<method>.png` (the stem is the run name) with a matching `.npz`.

Common selection options (short forms in parentheses):

- `--out` (`-o`): figure path; defaults as described above.
- `--n-sample` (`-n`): reproducible maximum sample size, sampled without replacement.
- `--seed` (`-se`): seed for selection and stochastic projection algorithms; default 42.
- `--split` (`-sp`) `all|train|valid|test`: filter saved split labels before sampling.
- `--color-by` (`-cl`) `none|split|log-variance` (projections only): uncolored points, split categories, or
  mean posterior log variance. The last two require their saved metadata.

PCA supports a one-dimensional latent space by setting its second plot axis to
zero. t-SNE and UMAP need at least three selected rows. Perplexity and neighbor
count are capped by the selected sample count. UMAP uses random initialization
to support small datasets without a spectral-initialization size failure.

## Similarity decay

```bash
c2mci analysis decay latents.npz model.pt --out plots/decay.png --n-pairs 50 --n-steps 11 --seed 42
c2mci analysis decay latents.npz model.pt --similarity morgan --fp-radius 2 --fp-bits 2048
```

Each sampled pair has distinct source row IDs. Pairs can repeat across draws. At each evenly spaced fraction from zero to one, the
matching model decodes a straight-line interpolation between the latent means.
The decoded molecule is compared with the **original start molecule**. The
zero-fraction similarity may therefore be below one if reconstruction is imperfect.

The metrics have distinct meanings:

- `selfies-jaccard` (default): intersection-over-union of SELFIES token sets;
  counts and token order are ignored.
- `morgan`: Tanimoto similarity between RDKit Morgan bit fingerprints of the
  original and decoded molecules. Radius and bit count are configurable.

Decay restores the model and vocabulary from the checkpoint and rejects a
fingerprint mismatch. It uses `--device auto` by default (CUDA, then MPS, then CPU); pass
`--device cpu` or `--device cuda` to choose explicitly. `--batch-size` (`-bs`) controls how many interpolation points are decoded
together. Projections and decay use the same sampling and split options.

The numeric companion NPZ includes `fractions`, the full `(pairs, steps)`
`similarities` matrix, `mean_similarity`, `std_similarity`, `valid_counts`,
`pair_row_indices`, `decoded_selfies`, and `latent_distances`. Invalid decodes
are NaN and excluded from averages; counts make those exclusions visible.
Steps with no valid decodes remain NaN, and a run with no valid decodes fails.
The shaded band is one standard deviation across valid pairs, not a confidence
interval. The model's own decoding and sequence-length behavior is used.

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
workflows used by the `c2mci analysis` commands. `data.py` validates and selects aligned rows, `projections.py`
computes geometry, `decay.py` computes similarity, and `plotting.py` saves
headless figures.
