# Data-Driven Design of Gold Nanoclusters

## Symbols

* ``size_b``: batch size
* ``size_s``: max sequence length
* ``size_v``: vocabulary size
* ``size_x``: input size, usually ``size_s * size_v`` (is this correct?)
* ``size_z``: latent size
* ``size_output``: output size, usually ``size_v`` (is this correct?)


## How model.py is used

`datasets/db_nhc/model.py` defines `VAEEncoder` and `VAEDecoder`. Only
`train.py` imports them directly.
All paths below are
in `datasets/db_nhc/`.

- `train.py`: imports both classes. `build_vae` creates them with layer sizes
  from `config.py`. The latent size defaults to `config.LATENT_DIM` but can be
  overridden. `train` trains the models.
- `vae.py`: the main pipeline. Builds the models through `train.build_vae`
  and embeds molecules with `evaluate.encode_all_molecules`.
- `bo.py`: `encode_all_molecules` calls the encoder and keeps `mu` as the
  embedding. `decode_latent_to_selfies` calls the decoder.
- `evaluate.py`: `encode_all_molecules` calls the encoder.
  `compute_tanimoto_decay` decodes latent points through
  `bo.decode_latent_to_selfies`.
