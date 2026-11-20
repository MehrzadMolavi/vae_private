# Autoencoder

This package contains reusable code for building, training, evaluating and
saving autoencoder models. Dataset-specific work should stay outside this
package.

## What Belongs Here

- `base.py`: common output objects and abstract base classes.
- `encoders.py`: reusable encoder modules.
- `decoders.py`: reusable decoder modules.
- `models.py`: composed autoencoder architectures.
- `trainer.py`: reusable training loop.
- `metrics.py`: loss functions such as VAE ELBO and reconstruction metrics.
- `pipeline.py`: train from prepared settings, save checkpoints, and export embeddings.
- `inference.py`: restore composed checkpoints and fingerprint their architecture and weights.

Training now exports the available posterior means and log-variances alongside
stable embeddings, row-aligned molecule metadata, split labels, and model
provenance. See [analysis/README.md](../analysis/README.md) for the `c2mci analysis`
commands and inference-only export of existing checkpoints.

To train from the command line, install the package (`pip install -e .`) and run
`c2mci train configs/autoencoder.yaml`; see the [main README](../README.md).

## Expected Data

The source-level training pipeline currently assumes batches are token-index tensors:

```text
batch shape: (size_b, size_s)
```

where:

- `size_b`: batch size
- `size_s`: max sequence length
- `size_v`: vocabulary size

Padding positions should use index `size_v`, one past the last real token. The
project-level `preprocessing.py` module converts this to one-hot tensors shaped
`(size_b, size_s, size_v)`, then flattens them to `(size_b, size_s * size_v)`
for the current MLP encoder. The generic trainer does not import preprocessing;
pipelines pass the batch adapter explicitly.

New NHC archives convert the original SMILES to SELFIES, then filter duplicates by
canonical molecule identity before splitting. Each molecule keeps its first original
SELFIES representation. Canonical IDs are saved as `molecule_ids`; they do not change
SELFIES token ordering. Each sequence ends with `<EOS>`. EOS has
a decoder channel and contributes to the loss; PAD stays
masked. Decoding stops at EOS, and a missing EOS makes a new-format prediction invalid.
Regenerate representation archives and retrain after this format change.

Loading rejects chemical equivalents across splits, using saved `molecule_ids` or
deriving canonical identities from SMILES/SELFIES in older archives. Regenerate older
representation files to remove chemical duplicates and create clean splits.

Validation uses latent means and restores the weights from the best token-accuracy
epoch. Training history also records sequence/molecule accuracy, valid decode and
termination rates, and separate reconstruction/KL losses. Use `evaluate_quality(...,
sample=True)` for sampled evaluation; additional scores are in `trainer.last_metrics`.

TensorBoard stores these values, also saved in the checkpoint's `metadata.history`:

| Tag | Meaning | Frequency |
| --- | --- | --- |
| `Loss/train` | Total training loss: reconstruction + alpha × KL | Every epoch |
| `Loss/reconstruction_loss` | Reconstruction cross-entropy, including EOS and excluding PAD | Every epoch |
| `Loss/kl_loss` | Raw KL divergence, averaged over samples and latent dimensions | Every epoch |
| `KL/alpha` | Scheduled KL weight | Every epoch |
| `KL/weighted` | KL contribution after multiplying by alpha | Every epoch |
| `Recon/train`, `Recon/valid`, `Recon/test` | Token accuracy (%) | Reporting epochs |
| `Recon/{split}_sequence_accuracy` | Exact SELFIES reconstruction (%) | Reporting epochs |
| `Recon/{split}_sequence_correct`, `Recon/{split}_sequence_total` | Exact SELFIES matches and evaluated rows | Reporting epochs |
| `Recon/{split}_molecule_accuracy` | Same decoded molecule (%) using RDKit | Reporting epochs |
| `Recon/{split}_molecule_correct`, `Recon/{split}_molecule_total` | Correct molecules and evaluated rows | Reporting epochs |
| `Recon/{split}_decode_rate`, `Recon/{split}_termination_rate` | Valid molecule and EOS termination rates (%) | Reporting epochs |

Here `{split}` is `train`, `valid` or `test`. The test split (when it is not empty) is
only monitored: it is evaluated at every report but never used to choose the best epoch
or to stop early, which stay validation-based. Training reconstruction checks cover up to five
batches by default; validation covers the full loader. Molecule metrics require EOS
and vocabulary symbols, supplied by the standard pipeline. Sequence metrics compare
the SELFIES representation exactly, including EOS, without requiring RDKit.

For the default preprocessing loader, provide those token indices in a compressed
`.npz` file under one of these keys:

- `token_indices`
- `representations`
- `data`

The file can also include `train_indices`, `valid_indices`, `test_indices`,
`unique_symbols`, `vocab_size`, `smiles`, `selfies` and `names`. If split
indices are missing, the pipeline creates a deterministic 80/10/10 split from
the configured seed.

## Configure A Training Run

Copy and edit the sample
[configs/autoencoder.yaml](../configs/autoencoder.yaml)
for data, preprocessing and training settings:

```yaml
data:
  path: ./data/nhc_ligand_representations.npz
  format: token_indices_npz
  representation_key: token_indices
  split:
    source: file_or_create
    train_ratio: 0.8
    valid_ratio: 0.1
  preprocessing:
    batch_adapter: token_index_batch_to_flat_one_hot

paths:
  path_model_save: def # def = ./models/{run_name}.pt
  path_latent_output: def # def = ./latents/{run_name}.npz, null skips latent export

runtime:
  seed: 42
  device: auto

autoencoder:
  model: mlp_encoder_gru_decoder_vae
  params:
    size_z: 16
    layers: [256, 128, 64]
    activation: relu
    num_layers: 1
    hidden_size: 128

training:
  batch_size: 256
  num_epochs: 100
  lr_enc: 0.0001
  lr_dec: 0.0001
  kld_alpha: 1.0
  kld_warmup_epochs: 0
  kld_cycle_epochs: null
```

### KL warmup

`kld_alpha` is the target KL **weight** in the loss
`reconstruction_loss + kld_alpha * KL`, rather than a target measured divergence.
Set `kld_warmup_epochs` to linearly increase this weight from zero in epoch 1
to the target in the specified epoch, then keep it at the target:

```yaml
training:
  kld_alpha: 0.5
  kld_warmup_epochs: 20
  kld_cycle_epochs: null
```

For cyclic warmup, set `kld_cycle_epochs` to the total cycle length. For example,
with `kld_warmup_epochs: 20` and `kld_cycle_epochs: 50`, epochs 1–20 ramp from
zero to 0.5, epochs 21–50 hold at 0.5, and epoch 51 restarts at zero. Each
cycle repeats for as long as training runs. The cycle length must be at least
the warmup length; setting them equal repeats the ramp without a hold phase.

The default `kld_warmup_epochs: 0` keeps the weight constant and requires
`kld_cycle_epochs: null`. A one-epoch warmup uses the target immediately.
The weight is fixed across batches within each epoch. Early stopping still
applies, so a run may stop before the ramp completes.

Effective weights are recorded per epoch in `history["kld_alpha"]` and
TensorBoard's `KL/alpha`. Checkpoints retain the target, schedule settings,
and weight history. Run names include enabled warmup and cycle durations.
Custom losses receive the effective weight through their config argument;
the original trainer config retains the target.

Load settings in a dataset script:

```python
from config import load_config, resolve_device
from autoencoder.trainer import set_seed

settings = load_config("configs/autoencoder.yaml")
device = resolve_device(settings.device)
set_seed(settings.seed)
```

## Train With The Structured API

Use this when writing new code.

```python
from torch.utils.data import DataLoader

from autoencoder.models import build_autoencoder_model
from autoencoder.pipeline import save_autoencoder_checkpoint
from autoencoder.trainer import (
    AutoencoderTrainer,
    AutoencoderTrainingConfig,
    set_seed,
)
from config import load_config, resolve_device
from preprocessing import token_index_batch_to_flat_one_hot

settings = load_config("configs/autoencoder.yaml")
device = resolve_device(settings.device)
set_seed(settings.seed)

train_loader = DataLoader(
    data_train,
    batch_size=settings.training.batch_size,
    shuffle=True,
)
val_loader = DataLoader(
    data_valid,
    batch_size=settings.training.batch_size,
)

model_params = dict(settings.autoencoder.params)
model_params.update(
    size_x=max_seq_len * vocab_size,
    size_output=vocab_size,
    size_s=max_seq_len,
)
model = build_autoencoder_model(
    settings.autoencoder.model_name,
    **model_params,
).to(device)

train_config = AutoencoderTrainingConfig(
    size_s=max_seq_len,
    size_v=vocab_size,
    num_epochs=settings.training.num_epochs,
    lr_enc=settings.training.lr_enc,
    lr_dec=settings.training.lr_dec,
    kld_alpha=settings.training.kld_alpha,
    kld_warmup_epochs=settings.training.kld_warmup_epochs,
    kld_cycle_epochs=settings.training.kld_cycle_epochs,
    device=device,
    log_dir=settings.tensorboard_log_dir,
    # optional: eos_index=... and symbols=... enable EOS-aware and molecule-level metrics
)

trainer = AutoencoderTrainer(
    model,
    train_config,
    batch_adapter=token_index_batch_to_flat_one_hot,
)
result = trainer.fit(train_loader, val_loader)
model = result.model
history = result.history

save_autoencoder_checkpoint(
    model=model,
    path_checkpoint=settings.path_model_save,
    tokenizer={
        "unique_symbols": unique_symbols,
        "symbol_to_index": symbol_to_index,
        "size_s": max_seq_len,
        "size_v": vocab_size,
    },
    configs={
        "experiment": settings,
        "training": train_config,
    },
    metadata={"run_name": settings.run_name},
)
```

The `autoencoder.model` value is the registered architecture name, and
`autoencoder.params` contains constructor arguments specific to that model.
Current training code adds data-derived arguments such as `size_x`,
`size_output` and `size_s`. Currently supported:

- `mlp_encoder_gru_decoder_vae`
- `mlp_encoder_pos_gru_decoder_vae`: same as above, plus a learned position vector
  added to the GRU decoder input at each time step

## Train From A Representation File

Use this for the standard workflow once a dataset-specific module has generated
representations:

```python
from autoencoder.pipeline import train_autoencoder
from config import load_config
from preprocessing import get_batch_adapter, load_autoencoder_dataset

settings = load_config("configs/autoencoder.yaml")
dataset = load_autoencoder_dataset(
    settings.data.path,
    seed=settings.seed,
    data_format=settings.data.format,
    representation_key=settings.data.representation_key,
    split_source=settings.data.split_source,
    train_ratio=settings.data.train_ratio,
    valid_ratio=settings.data.valid_ratio,
)
batch_adapter = get_batch_adapter(settings.data.batch_adapter)

result = train_autoencoder(
    settings=settings,
    dataset=dataset,
    batch_adapter=batch_adapter,
    path_latent_output=settings.path_latent_output,
    save_latents=settings.path_latent_output is not None,
    path_source_data=settings.data.path,
)
```

`c2mci train configs/autoencoder.yaml` does exactly this: it loads the config,
loads token-index data from the configured `data.path`, resolves the configured
batch adapter, and then calls the autoencoder pipeline with prepared objects.
The checkpoint goes to `settings.path_model_save` and the latents to
`settings.path_latent_output` (both resolved from `def` to
`./models/{run_name}.pt` and `./latents/{run_name}.npz`; a null latent path
skips the export). Dataset-specific generation and plotting remain outside this
package.

## Custom Architectures

To add another autoencoder architecture:

1. Implement an encoder that subclasses `BaseEncoder`.
2. Implement a decoder that subclasses `BaseDecoder`.
3. Compose them in a `BaseAutoencoder` subclass.
4. Implement `checkpoint_config()` on the `BaseAutoencoder` subclass.
5. Override `optimizer_parameter_groups()` only if the model needs separate
   optimizer groups.
6. Return `EncoderOutput` from the encoder and `AutoencoderOutput` from the model.
7. Reuse `AutoencoderTrainer`.

If the dataloader does not already return prepared batches shaped as
`(model_input, batch_x_for_loss, target_tokens)`, pass a `batch_adapter` to
`AutoencoderTrainer`. If the model is not a VAE, pass a custom `loss_fn`.

```python
trainer = AutoencoderTrainer(
    model,
    train_config,
    batch_adapter=my_batch_adapter,
    loss_fn=my_loss_fn,
    metric_fn=my_metric_fn,
)
```

The batch adapter should return:

```python
model_input, batch_x_for_loss, target_tokens = batch_adapter(batch, config)
```

`target_tokens` may be `None`. Decoders that support teacher forcing or infer
sequence length from the target can use it. The current GRU decoder only uses it
to infer sequence length when `size_s` was not configured.

## Downstream Embeddings

For downstream tasks such as Bayesian optimization, use the stable embedding:

```python
encoded = model.encode(input_tensor)
embedding = encoded.embedding
```

For a VAE this embedding is usually `mu`, while `batch_z` is the sampled latent
vector used by the decoder.
