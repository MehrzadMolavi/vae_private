# Detailed flowcharts: `config.py` and YAML

The root [config.py](../config.py) translates YAML dictionaries into Python
settings objects. It exposes two separate loaders:

| Function | Intended YAML | Result | Consumer |
| --- | --- | --- | --- |
| `load_config(path=None)` | [configs/autoencoder.yaml](../configs/autoencoder.yaml) | `ExperimentSettings` | `c2mci train` and Python callers |
| `load_data_config(path)` | [configs/data.yaml](../configs/data.yaml) | `DataWorkflowSettings` | NHC representation generation |

Neither loader starts training or generates molecules. They read the file
afresh on each call, apply defaults, check supported fields and values, and
return settings. The training CLI requires the config argument; the Python API alone
can omit the path and use `PATH_CONFIG_DEFAULT`.

## 1. Training YAML to `ExperimentSettings`

This expands the `load_config()` subroutine in the
[training command flowchart](train.md). Missing sections use defaults;
explicit `null` sections fail mapping validation.

```mermaid
flowchart TD
    subgraph READ["A. Read YAML - load_config, _read_yaml, _mapping"]
        START(["load_config(path=None)"])
        PATH{"path is truthy?"}
        GIVEN["Use supplied path"]
        DEFAULT["Use PATH_CONFIG_DEFAULT:<br/>directory containing config.py<br/>plus configs/autoencoder.yaml"]
        OPEN[/"Path(path).expanduser().open<br/>Read UTF-8 text"/]
        SAFE["yaml.safe_load(stream)<br/>YAML becomes Python dicts, lists,<br/>strings, numbers, booleans and None"]
        ROOT{"Root is a dict<br/>and all keys are strings?"}
        COPY["_mapping returns a shallow dict copy"]
        SECTIONS{"Only these root sections?<br/>data, paths, runtime, autoencoder, training"}
        START --> PATH
        PATH -->|Yes| GIVEN --> OPEN
        PATH -->|No| DEFAULT --> OPEN
        OPEN --> SAFE --> ROOT
        ROOT -->|Yes| COPY --> SECTIONS
    end

    subgraph DATA["B. Normalize nested data settings"]
        DATAMAP["Get data, default empty dict<br/>_mapping: string keys only<br/>Allowed: path, format, representation_key,<br/>split, preprocessing"]
        NESTED["Pop split and preprocessing from local data copy<br/>Each must be a string-keyed dict<br/>Default for an absent subsection is empty dict"]
        NESTKEYS{"split keys only source / train_ratio / valid_ratio?<br/>preprocessing keys only batch_adapter?"}
        FLATTEN["Construct DataSettings<br/>Pass remaining data fields directly<br/>split.source becomes split_source<br/>split.train_ratio becomes train_ratio<br/>split.valid_ratio becomes valid_ratio<br/>preprocessing.batch_adapter becomes batch_adapter"]
        DATADFLT["Apply missing-field defaults<br/>path: dataset.npz<br/>format: token_indices_npz<br/>representation_key: token_indices<br/>split_source: file_or_create<br/>train_ratio: 0.8; valid_ratio: 0.1<br/>batch_adapter: token_index_batch_to_flat_one_hot"]
        RATIOS{"Both ratios are int or float, not bool,<br/>finite and strictly positive,<br/>with train_ratio + valid_ratio less than 1?"}
        SOURCE{"split_source is file,<br/>create, or file_or_create?"}
        SECTIONS -->|Yes| DATAMAP --> NESTED --> NESTKEYS
        NESTKEYS -->|Yes| FLATTEN --> DATADFLT --> RATIOS
        RATIOS -->|Yes| SOURCE
    end

    subgraph AUTOENC["C. Model settings and parameter defaults"]
        MODELMAP["Get autoencoder, default empty dict<br/>Require string-keyed mapping"]
        MODELKEYS{"Only model and params keys?"}
        MODELNAME["model_name = autoencoder.model<br/>Default: mlp_encoder_gru_decoder_vae<br/>params must be a string-keyed mapping;<br/>missing params becomes empty dict"]
        DEFAULTMODEL{"model_name equals<br/>mlp_encoder_gru_decoder_vae?"}
        MERGE["Merge default params with YAML params<br/>size_z=16; layers=256,128,64<br/>activation=relu; num_layers=1; hidden_size=128<br/>YAML values replace matching defaults"]
        CUSTOM["Keep supplied params unchanged<br/>No architecture-specific default merge"]
        SOURCE -->|Yes| MODELMAP --> MODELKEYS
        MODELKEYS -->|Yes| MODELNAME --> DEFAULTMODEL
        DEFAULTMODEL -->|Yes| MERGE
        DEFAULTMODEL -->|No| CUSTOM
    end

    subgraph TRAINING["D. Construct and validate training settings"]
        TRAINMAP["Get training, default empty dict<br/>Require string-keyed mapping<br/>_settings constructs TrainingSettings<br/>Unknown dataclass keyword becomes ValueError"]
        TRAINDFLT["Defaults for omitted fields:<br/>batch_size=256; num_epochs=100<br/>lr_enc=0.0001; lr_dec=0.0001; kld_alpha=1.0<br/>kld_warmup_epochs=0; kld_cycle_epochs=None"]
        INTS{"batch_size and num_epochs<br/>are Python integers at least 1<br/>and are not booleans?"}
        FLOATS["For lr_enc, lr_dec, kld_alpha:<br/>attempt float(value)"]
        NUMERIC{"Conversion succeeds, original value is not bool,<br/>and converted value is finite?<br/>Learning rates strictly greater than 0?<br/>KL weight at least 0?"}
        REBUILD["Rebuild TrainingSettings with normalized floats<br/>Keep integer fields and warmup / cycle values"]
        SCHEDULE["Instantiate KLDWeightSchedule to validate<br/>warmup: integer at least 0, not bool<br/>cycle: None or positive integer, not bool<br/>If cycle supplied: warmup greater than 0<br/>and cycle at least warmup"]
        MERGE --> TRAINMAP
        CUSTOM --> TRAINMAP
        TRAINMAP --> TRAINDFLT --> INTS
        INTS -->|Yes| FLOATS --> NUMERIC
        NUMERIC -->|Yes| REBUILD --> SCHEDULE
    end

    subgraph EXPERIMENT["E. Assemble ExperimentSettings and return"]
        PATHSMAP["Get paths, default empty dict<br/>Only path_model_save and path_latent_output are allowed<br/>Defaults: ./models/RUN_NAME.pt; def"]
        RUNTIMEMAP["Get runtime, default empty dict<br/>Only seed and device are allowed<br/>Defaults: seed=42; device=auto"]
        BUILD["Construct ExperimentSettings using<br/>data=DataSettings<br/>autoencoder=AutoencoderSettings(model_name, params)<br/>training=TrainingSettings<br/>plus paths and runtime fields"]
        SEED{"seed is a Python integer, not bool,<br/>between 0 and 4294967295 inclusive?"}
        RETURN(["Return ExperimentSettings<br/>No dataset loading, device allocation,<br/>model construction or training here"])
        SCHEDULE --> PATHSMAP --> RUNTIMEMAP --> BUILD --> SEED
        SEED -->|Yes| RETURN
    end

    subgraph ERRORS["F. Error propagation"]
        VALUE["Raise ValueError<br/>Include setting / section name when available"]
        IOERR["OSError opening file<br/>or yaml.YAMLError parsing YAML"]
        FAIL(["Propagate exception to caller<br/>Training CLI main catches these classes,<br/>prints C2MCI error and exits with status 2"])
        ROOT -->|No: includes empty YAML, list or scalar| VALUE
        SECTIONS -->|No: unknown root section| VALUE
        NESTKEYS -->|No| VALUE
        RATIOS -->|No| VALUE
        SOURCE -->|No| VALUE
        MODELKEYS -->|No| VALUE
        INTS -->|No| VALUE
        NUMERIC -->|No| VALUE
        SEED -->|No| VALUE
        DATAMAP -.->|Invalid mapping or unknown key| VALUE
        NESTED -.->|Invalid mapping| VALUE
        MODELNAME -.->|Invalid params mapping| VALUE
        TRAINMAP -.->|Invalid mapping / constructor keywords| VALUE
        SCHEDULE -.->|Invalid schedule combination| VALUE
        PATHSMAP -.->|Invalid mapping / unknown key| VALUE
        RUNTIMEMAP -.->|Invalid mapping / unknown key| VALUE
        OPEN -.->|Cannot open| IOERR
        SAFE -.->|Invalid YAML| IOERR
        VALUE --> FAIL
        IOERR --> FAIL
    end

    classDef config fill:#e8f1ff,stroke:#3569a8,color:#142c49;
    classDef result fill:#e9f7ed,stroke:#398451,color:#163c23;
    classDef error fill:#fff0f0,stroke:#b74141,color:#652323;
    class SAFE,FLATTEN,DATADFLT,MERGE,TRAINDFLT,REBUILD,BUILD config;
    class RETURN result;
    class VALUE,IOERR,FAIL error;
```

`_mapping(value, name, allowed)` checks that a value is a `dict` with string
keys, optionally rejects unknown keys, and returns a shallow copy.
`_settings(cls, name, **values)` calls a dataclass constructor and converts
constructor `TypeError` into `ValueError`. A dataclass's type annotations
do not themselves enforce runtime types; only the explicit checks shown
above do that.

## 2. Exact YAML-to-Python field map

The defaults below are the values used by the implementation, including
the actual learning-rate field defaults of `0.0001`.

| YAML field | Python access after loading | Default / behavior |
| --- | --- | --- |
| `data.path` | `settings.data.path` | `./data/nhc_ligand_representations.npz` |
| `data.format` | `settings.data.format` | `token_indices_npz` |
| `data.representation_key` | `settings.data.representation_key` | `token_indices`; loader can fall back to `representations` and `data` if this default key is missing |
| `data.split.source` | `settings.data.split_source` | `file_or_create` |
| `data.split.train_ratio` | `settings.data.train_ratio` | `0.8` |
| `data.split.valid_ratio` | `settings.data.valid_ratio` | `0.1` |
| `data.preprocessing.batch_adapter` | `settings.data.batch_adapter` | `token_index_batch_to_flat_one_hot` |
| `autoencoder.model` | `settings.autoencoder.model_name` | `mlp_encoder_gru_decoder_vae` |
| `autoencoder.params` | `settings.autoencoder.params` | Dict; default architecture gets the merged defaults below |
| `autoencoder.params.size_z` | `settings.autoencoder.latent_dim` | Property reads `params.get("size_z")`; default architecture gets `16` |
| `autoencoder.params.layers` | `settings.autoencoder.params["layers"]` | Default architecture: `[256, 128, 64]` |
| `autoencoder.params.activation` | `settings.autoencoder.params["activation"]` | Default architecture: `relu` |
| `autoencoder.params.num_layers` | `settings.autoencoder.params["num_layers"]` | Default architecture: `1` |
| `autoencoder.params.hidden_size` | `settings.autoencoder.params["hidden_size"]` | Default architecture: `128` |
| `training.batch_size` | `settings.training.batch_size` | `256` |
| `training.num_epochs` | `settings.training.num_epochs` | `100` |
| `training.lr_enc` | `settings.training.lr_enc` | `0.0001`; converted to float |
| `training.lr_dec` | `settings.training.lr_dec` | `0.0001`; converted to float |
| `training.kld_alpha` | `settings.training.kld_alpha` | `1.0`; converted to float |
| `training.kld_warmup_epochs` | `settings.training.kld_warmup_epochs` | `0` |
| `training.kld_cycle_epochs` | `settings.training.kld_cycle_epochs` | YAML `null` becomes Python `None` |
| `paths.path_model_save` | `settings.path_model_save` | `def` (derived `./models/{run_name}.pt`) |
| `paths.path_latent_output` | `settings.path_latent_output` | `def` (derived `latents/{run_name}.npz`); YAML `null` skips latent export |
| `runtime.seed` | `settings.seed` | `42` |
| `runtime.device` | `settings.device` | `auto`; resolved later by the pipeline |

For example, this excerpt from the sample schema:

```yaml
data:
  split:
    source: file_or_create
    train_ratio: 0.8
    valid_ratio: 0.1
  preprocessing:
    batch_adapter: token_index_batch_to_flat_one_hot
autoencoder:
  model: mlp_encoder_gru_decoder_vae
  params:
    size_z: 16
training:
  lr_enc: 0.0001
runtime:
  device: auto
```

produces these accesses:

```python
from config import load_config

settings = load_config("configs/autoencoder.yaml")
settings.data.split_source         # "file_or_create"
settings.data.batch_adapter        # "token_index_batch_to_flat_one_hot"
settings.autoencoder.model_name    # "mlp_encoder_gru_decoder_vae"
settings.autoencoder.latent_dim    # 16
settings.training.lr_enc          # 0.0001
settings.device                   # "auto", still a label
```

The nested YAML `split` and `preprocessing` dictionaries become flat
`DataSettings` fields. The YAML key `model` becomes `model_name`. `paths`
and `runtime` fields become direct `ExperimentSettings` attributes.
`AutoencoderSettings.params` remains a dictionary.

Defaults apply only when a field is absent. Explicit `null` is retained
where it passes the loader's checks; it does not mean “use the default.”
For the default model, parameter merging is shallow: specifying `layers`
replaces the whole list. Choosing a different model name skips this merge.
All settings dataclasses in `config.py` use `frozen=True`, preventing field
reassignment; contained dictionaries/lists are still mutable.

## 3. Run names and derived output locations

These are properties/methods on `ExperimentSettings`, computed when
accessed rather than stored as YAML fields.

```mermaid
flowchart TD
    NAMESTART(["settings.run_name"])
    LATENT["Read settings.autoencoder.latent_dim<br/>params.get size_z"]
    FOR["Call run_name_for(latent_dim)"]
    BASE["Begin with autoencoder.model_name"]
    HASZ{"latent_dim is not None?"}
    ADDZ["Append _ld followed by latent_dim"]
    ADDTRAIN["Append _ep{num_epochs}_bs{batch_size}<br/>_kld{kld_alpha:g}_lr{lr_enc:g}"]
    WARM{"kld_warmup_epochs is truthy?"}
    ADDWARM["Append _warmup{warmup_epochs}"]
    CYCLE{"kld_cycle_epochs is not None?"}
    ADDCYCLE["Append _cycle{cycle_epochs}"]
    NAME["Return derived run name"]
    LOGS["tensorboard_log_dir:<br/>./tensorboard/RUN_NAME"]
    LATENTS["Pipeline default latent destination:<br/>latents/RUN_NAME.npz"]
    NAMESTART --> LATENT --> FOR --> BASE --> HASZ
    HASZ -->|Yes| ADDZ --> ADDTRAIN
    HASZ -->|No| ADDTRAIN
    ADDTRAIN --> WARM
    WARM -->|Yes| ADDWARM --> CYCLE
    WARM -->|No| CYCLE
    CYCLE -->|Yes| ADDCYCLE --> NAME
    CYCLE -->|No| NAME
    NAME -.-> LOGS
    NAME -.-> LATENTS
```

With the current sample YAML, the run name is:

```text
mlp_encoder_gru_decoder_vae_ld16_ep100_bs256_kld1_lr0.0001
```

`run_name_for(other_latent_dim)` substitutes that dimension;
`tensorboard_log_dir_for(other_latent_dim)` uses the corresponding name.
The checkpoint path comes directly from `paths.path_model_save`.

The generated name includes the encoder learning rate but excludes the
decoder learning rate, seed, data path, most architecture parameters and
device. Changing those excluded fields alone does not produce a distinct
default log or latent path. The training schema has no `run_name` field;
the generation schema does.

## 4. KL schedule: validation in `config.py`, evaluation in the trainer

`load_config` constructs a [KLDWeightSchedule](../autoencoder/schedules.py)
to validate the combination of KL settings. The trainer constructs its
own schedule and calls it with one-based epoch numbers.

```mermaid
flowchart TD
    SSTART(["Construct KLDWeightSchedule<br/>target, warmup_epochs, cycle_epochs"])
    TARGET{"target is finite, numeric,<br/>nonnegative and not bool?"}
    WARMVALID{"warmup_epochs is an integer<br/>at least 0, not bool?"}
    CYCLESET{"cycle_epochs is None?"}
    CYCLEVALID{"cycle_epochs is a positive integer, not bool;<br/>warmup_epochs greater than 0;<br/>cycle_epochs at least warmup_epochs?"}
    READY["Valid schedule<br/>config loader finishes this check here"]
    CALL(["Trainer calls schedule(epoch)"])
    EVALID{"epoch is a positive integer,<br/>not bool?"}
    NOWARM{"warmup_epochs at most 1?"}
    TARGETOUT["Return target immediately"]
    POSITION["position = epoch - 1"]
    REPEAT{"cycle_epochs supplied?"}
    MOD["position = position modulo cycle_epochs"]
    RAMP["Return target multiplied by<br/>min of 1 and position / (warmup_epochs - 1)"]
    ERR(["Raise ValueError"])
    SSTART --> TARGET
    TARGET -->|Yes| WARMVALID
    TARGET -->|No| ERR
    WARMVALID -->|Yes| CYCLESET
    WARMVALID -->|No| ERR
    CYCLESET -->|Yes| READY
    CYCLESET -->|No| CYCLEVALID
    CYCLEVALID -->|Yes| READY
    CYCLEVALID -->|No| ERR
    READY -.->|Used later, once per epoch| CALL
    CALL --> EVALID
    EVALID -->|No| ERR
    EVALID -->|Yes| NOWARM
    NOWARM -->|Yes| TARGETOUT
    NOWARM -->|No| POSITION --> REPEAT
    REPEAT -->|Yes| MOD --> RAMP
    REPEAT -->|No| RAMP
```

For `target=1`, `warmup_epochs=4`, `cycle_epochs=null`, the first six
epoch weights are `0, 1/3, 2/3, 1, 1, 1`. Setting `cycle_epochs=6`
restarts that sequence at epoch 7. Warmup 0 disables the ramp; warmup 1
uses the target immediately. The trainer copies its configuration for
each epoch's effective weight, preserving the target in the saved settings.

## 5. The other YAML loader: representation generation

`load_data_config()` shares `_read_yaml`, `_mapping`, `_settings`,
`_validate_split`, and `_positive_int` with the training loader. Its schema
and result type are different; it is not called by `c2mci train`.

```mermaid
flowchart TD
    DSTART(["load_data_config(path)"])
    DREAD[["_read_yaml(path)<br/>Expand ~; UTF-8; safe_load<br/>Require root dict with string keys"]]
    DROOT{"Only dataset, run_name, paths, ligands,<br/>runtime, split, validation sections?"}
    DPATH["Pop paths mapping<br/>Allowed: path_output, path_xyz_dir"]
    DLIG["Pop ligands mapping<br/>Allowed: path, templates"]
    DRUNTIME["Pop runtime mapping<br/>Allowed: seed, num_cores"]
    DSPLIT["Pop split mapping<br/>Allowed: source, train_ratio, valid_ratio"]
    DSOURCE{"Pop split.source<br/>Default create; value equals create?"}
    DVALIDATION["Pop validation mapping<br/>Only roundtrip allowed"]
    DNAME["If run_name absent, set nhc_seed{seed}<br/>seed from runtime, default 42"]
    DSETTINGS["Construct DataWorkflowSettings from<br/>remaining root keys plus flattened mappings<br/>validation.roundtrip becomes validate_roundtrip<br/>Apply dataclass defaults to missing fields"]
    DDATASET{"dataset equals nhc?"}
    DRATIOS{"train_ratio and valid_ratio numeric, not bool,<br/>finite and positive; sum less than 1?"}
    DSEED{"seed is integer, not bool,<br/>between 0 and 4294967295 inclusive?"}
    DCORES{"num_cores is None or<br/>integer at least 1, not bool?"}
    DROUND{"validate_roundtrip is a bool?"}
    DRETURN(["Return DataWorkflowSettings<br/>Generation pipeline consumes this later"])
    DERR(["Propagate OSError / yaml.YAMLError<br/>or raise ValueError for invalid settings"])
    DSTART --> DREAD --> DROOT
    DROOT -->|Yes| DPATH --> DLIG --> DRUNTIME --> DSPLIT --> DSOURCE
    DSOURCE -->|Yes| DVALIDATION --> DNAME --> DSETTINGS --> DDATASET
    DDATASET -->|Yes| DRATIOS
    DRATIOS -->|Yes| DSEED
    DSEED -->|Yes| DCORES
    DCORES -->|Yes| DROUND
    DROUND -->|Yes| DRETURN
    DROOT -->|No| DERR
    DSOURCE -->|No| DERR
    DDATASET -->|No| DERR
    DRATIOS -->|No| DERR
    DSEED -->|No| DERR
    DCORES -->|No| DERR
    DROUND -->|No| DERR
    DREAD -.->|Read / parse / mapping error| DERR
    DPATH -.->|Invalid mapping / unknown key| DERR
    DRUNTIME -.->|Invalid mapping / unknown key| DERR
    DSPLIT -.->|Invalid mapping / unknown key| DERR
    DVALIDATION -.->|Invalid mapping / unknown key| DERR
    DSETTINGS -.->|Unexpected constructor keyword| DERR
```

| Generation YAML field | `DataWorkflowSettings` field | Default |
| --- | --- | --- |
| `dataset` | `dataset` | `nhc` |
| `run_name` | `run_name` | Loader derives `nhc_seed{seed}` when absent; dataclass's own default is `nhc_seed42` |
| `paths.path_output` | `path_output` | `./data/nhc_ligand_representations.npz` |
| `paths.path_xyz_dir` | `path_xyz_dir` | `None` (no xyz folders) |
| `paths.path_latent_output` | `settings.path_latent_output` | `def` (derived `latents/{run_name}.npz`); YAML `null` skips latent export |
| `ligands.path` | `path_ligands` | `None` (built-in `configs/ligands.yaml`) |
| `ligands.templates` | `ligand_templates` | `["bidentate"]` (non-empty list of template keys) |
| `runtime.seed` | `seed` | `42` |
| `runtime.num_cores` | `num_cores` | `None` |
| `split.source` | No stored field; popped and checked | `create` is the only accepted value |
| `split.train_ratio` | `train_ratio` | `0.8` |
| `split.valid_ratio` | `valid_ratio` | `0.1` |
| `validation.roundtrip` | `validate_roundtrip` | `True` |

The sample `configs/data.yaml` explicitly sets `run_name` to
`nhc_representations` and `num_cores` to `16`, replacing those defaults.
`configs/bopt.yaml` is a placeholder; neither of these loaders accepts its
`workflow` and `bopt` sections.

## 6. Device resolution happens after configuration loading

The training pipeline calls `resolve_device(settings.device)` after
loading the dataset and validating the optional latent destination.

```mermaid
flowchart TD
    DEVSTART(["resolve_device(device)"])
    TORCH["Import torch"]
    AUTO{"device equals auto?"}
    CUDA{"torch.cuda.is_available?"}
    CUDAOUT["Choose cuda"]
    MPS{"torch.backends.mps.is_available?"}
    MPSOUT["Choose mps"]
    CPUOUT["Choose cpu"]
    EXPLICIT["Keep explicit label, e.g. cpu or cuda:0"]
    CONVERT["Return torch.device(selected label)<br/>No model tensors allocated here"]
    LATER["Pipeline later moves model / batches to device<br/>Explicit requests can fail here if unavailable"]
    DEVSTART --> TORCH --> AUTO
    AUTO -->|Yes| CUDA
    CUDA -->|Yes| CUDAOUT --> CONVERT
    CUDA -->|No| MPS
    MPS -->|Yes| MPSOUT --> CONVERT
    MPS -->|No| CPUOUT --> CONVERT
    AUTO -->|No| EXPLICIT --> CONVERT
    CONVERT -.-> LATER
```

## 7. Validation boundaries and path behavior

| Checked while loading the training YAML | Checked later |
| --- | --- |
| YAML syntax, root/section mappings, allowed schema keys | Whether the representation file exists and can be read |
| Split source and numeric ratios | NPZ format, representation array dimensions, metadata and saved split indices |
| Positive integer batch size and epoch count | Batch-adapter registry lookup |
| Finite positive learning rates; finite nonnegative KL target | Model registry lookup, constructor arguments, activation names and tensor dimensions |
| Warmup and cycle compatibility | Device label conversion and actual device availability |
| Integer seed in the NumPy-compatible range | Checkpoint write permissions; latent suffix/path conflicts and latent export validation |

Model parameters are accepted as a string-keyed dictionary and forwarded
to the selected model constructor. `load_config()` does not check every
architecture parameter or instantiate the model. Likewise, it stores the
data format, representation key, adapter name, device label and path
values for their consumers to interpret later. A successfully loaded YAML
therefore does not guarantee a successful training run.

Both loaders read relative paths using the **current working directory**,
not the YAML file's directory. Moving a YAML file does not change the base
for its relative paths. `PATH_CONFIG_DEFAULT` is an absolute path computed
from `config.py`'s location, but that only locates the default YAML itself;
it does not rebase the paths written inside it. The loaders do not expand
environment-variable expressions or rewrite stored path strings. The file
readers/writers expand `~` when they consume their paths.

The two YAML files are not automatically combined. The generation output
must match the training `data.path`.
No training settings are read from the generation YAML.

Source references: [config.py](../config.py),
[configs/autoencoder.yaml](../configs/autoencoder.yaml),
[configs/data.yaml](../configs/data.yaml),
[autoencoder/schedules.py](../autoencoder/schedules.py),
[cli.py](../cli.py), and [autoencoder/pipeline.py](../autoencoder/pipeline.py).
