# Detailed flowchart: `cli nhc train`

Image files: [zoomable SVG](train.svg) or [PNG](train.png).

Run from the project root:

```bash
python -m cli nhc train --config configs/autoencoder.yaml
```

The installed `cli` and `c2mci` commands both dispatch to `cli.main`.
The following figure follows a successful run and its principal failure
branches. Numbered groups identify the source files. The configuration
subroutine is expanded in [the configuration flowcharts](config.md).

```mermaid
flowchart TD
    subgraph CLI["1. CLI parsing and dispatch - cli.py"]
        START(["Start: cli nhc train --config FILE"])
        PARSER["main: build_parser; parse_args<br/>Select nhc / train handler"]
        ARGOK{"Required --config present<br/>and arguments recognized?"}
        ARGERR(["argparse prints usage / error<br/>Exit status 2"])
        HANDLER["args.handler = _train<br/>Import pipeline, config and preprocessing"]
        LOADCFG[["settings = load_config(args.config)<br/>See config.md for full YAML flow"]]
        CFGOUT["ExperimentSettings contains<br/>data, autoencoder, training,<br/>path_model_save, seed, device"]
        DATAOVR{"--data supplied?"}
        DATACLI["path_data = args.data"]
        DATAYAML["path_data = settings.data.path"]
        START --> PARSER --> ARGOK
        ARGOK -->|No| ARGERR
        ARGOK -->|Yes| HANDLER --> LOADCFG --> CFGOUT --> DATAOVR
        DATAOVR -->|Yes| DATACLI
        DATAOVR -->|No| DATAYAML
    end

    subgraph INPUT["2. Representation loading - preprocessing.py: load_autoencoder_dataset"]
        FMT{"data.format equals<br/>token_indices_npz?"}
        NPZ[/"Expand ~ in path; open NPZ<br/>np.load with allow_pickle=True"/]
        KEY{"Explicit representation_key<br/>other than auto, null or empty?"}
        HASKEY{"Requested key exists?"}
        DEFAULTKEY{"Requested key is token_indices?"}
        AUTO["Search in order:<br/>token_indices, representations, data"]
        FOUND{"A candidate exists?"}
        READKEY["Read selected representation array"]
        TOKCHECK{"Array is 2D<br/>and has at least one sample?"}
        META["Read optional smiles, selfies, names<br/>Each must be 1D with N entries"]
        DIMS["Read unique_symbols if present<br/>size_s = max_seq_len, else matrix width<br/>size_v: vocab_size, else symbol count,<br/>else padding_index, else max token + 1"]
        SPLITS{"data.split.source?"}
        FILEEXISTS{"All three saved arrays exist?<br/>train_indices, valid_indices, test_indices"}
        EITHEREXISTS{"All three saved arrays exist?"}
        READSPLIT["Read saved split arrays<br/>Require 1D; nonempty arrays must be integer"]
        CREATE["Create local NumPy RNG from settings.seed<br/>Shuffle row IDs 0 through N - 1"]
        COUNTS["n_train = max of 1 and floor(train_ratio * N)<br/>remaining = max of 0 and N - n_train<br/>n_valid = min of remaining and<br/>max of 1 and floor(valid_ratio * N)<br/>Test receives the remaining rows"]
        CHECKSPLIT{"Nonempty train split?<br/>Every ID in range?<br/>No duplicates within or across splits?"}
        VOCAB["If symbols absent, synthesize string IDs<br/>Read scalar-dict symbol_to_index if present;<br/>otherwise enumerate unique_symbols"]
        BUNDLE["Close archive; convert token matrix to torch.long<br/>Select train / valid / test tensors<br/>Return AutoencoderDatasetBundle<br/>with row IDs, dimensions, vocabulary, metadata"]
        DATACLI --> FMT
        DATAYAML --> FMT
        FMT -->|Yes| NPZ --> KEY
        KEY -->|Yes| HASKEY
        HASKEY -->|Yes| READKEY
        HASKEY -->|No| DEFAULTKEY
        DEFAULTKEY -->|Yes: allow fallback| AUTO
        KEY -->|No: discover automatically| AUTO
        AUTO --> FOUND
        FOUND -->|Yes| READKEY
        READKEY --> TOKCHECK
        TOKCHECK -->|Yes| META --> DIMS --> SPLITS
        SPLITS -->|file| FILEEXISTS
        SPLITS -->|file_or_create| EITHEREXISTS
        SPLITS -->|create| CREATE
        FILEEXISTS -->|Yes| READSPLIT
        EITHEREXISTS -->|Yes| READSPLIT
        EITHEREXISTS -->|No: includes partial saved splits| CREATE
        CREATE --> COUNTS --> CHECKSPLIT
        READSPLIT --> CHECKSPLIT
        CHECKSPLIT -->|Yes| VOCAB --> BUNDLE
    end

    subgraph ADAPTER["3. Resolve batch adapter - preprocessing.py: get_batch_adapter"]
        ADAPTNAME{"data.batch_adapter is null,<br/>empty, or the string none<br/>after trimming / lowercasing?"}
        PREPARED["batch_adapter = None<br/>Trainer will expect prepared triples"]
        LOOKUP{"Exact name exists in<br/>BATCH_ADAPTERS?"}
        ADAPTFN["Use registered callable<br/>Default: token_index_batch_to_flat_one_hot"]
        BUNDLE --> ADAPTNAME
        ADAPTNAME -->|Yes| PREPARED
        ADAPTNAME -->|No| LOOKUP
        LOOKUP -->|Yes| ADAPTFN
    end

    subgraph SETUP["4. Pipeline setup - autoencoder/pipeline.py: train_autoencoder"]
        SAVEFLAG{"save_latents =<br/>not --no-latent-export?"}
        LATENTPATH["Resolve --latent-output if supplied;<br/>otherwise practice/latent/latent_RUN_NAME.npz"]
        PATHSAFE{"Latent suffix is .npz and resolved path<br/>differs from checkpoint and source NPZ?"}
        NOLATENT["path_latent_resolved = None<br/>Ignore --latent-output when export disabled"]
        DEVICE[["resolve_device(settings.device)<br/>auto: CUDA, then MPS, then CPU<br/>Explicit label: torch.device(label)"]]
        SEED["set_seed: Python random, NumPy,<br/>PyTorch CPU and available CUDA RNGs<br/>Print device, run name and seed"]
        LOADERS["Create DataLoaders using batch_size<br/>Train: shuffle=True<br/>Validation: no shuffle<br/>No test loader in this pipeline"]
        PARAMS["Copy autoencoder.params<br/>Overwrite dataset-derived dimensions:<br/>size_x = size_s * size_v<br/>size_output = size_v; size_s = dataset.size_s"]
        MODELKNOWN{"model_name exists in<br/>AUTOENCODER_MODEL_REGISTRY?"}
        MODEL["Instantiate selected architecture; move to device<br/>Default: GaussianMLPEncoder + GRUDecoder"]
        TCONFIG["Build AutoencoderTrainingConfig<br/>from settings, dimensions, device and log directory<br/>Additional trainer defaults:<br/>report_every=10; grad_clip_norm=0.5<br/>patience=20 reports; min_quality=60<br/>train_quality_batches=5"]
        TRAINER["Create AutoencoderTrainer<br/>Check BaseAutoencoder; set decoder sequence length<br/>Build KL schedule and default VAE loss<br/>Build Adam with encoder lr_enc / decoder lr_dec"]
        PREPARED --> SAVEFLAG
        ADAPTFN --> SAVEFLAG
        SAVEFLAG -->|Yes| LATENTPATH --> PATHSAFE
        SAVEFLAG -->|No| NOLATENT --> DEVICE
        PATHSAFE -->|Yes| DEVICE
        DEVICE --> SEED --> LOADERS --> PARAMS --> MODELKNOWN
        MODELKNOWN -->|Yes| MODEL --> TCONFIG --> TRAINER
    end

    subgraph EPOCHS["5. Training control - autoencoder/trainer.py: fit"]
        WRITER["Create TensorBoard SummaryWriter<br/>Initialize history arrays<br/>best_valid_quality=0; no-improvement count=0<br/>Start at epoch=1"]
        EPOCH{"epoch at most num_epochs?"}
        KL["Compute effective KL weight for this epoch<br/>Constant, warmup, or repeated ramp-and-hold<br/>See schedule flowchart in config.md"]
        TRAINMODE["_train_epoch: model.train<br/>Copy trainer config with effective KL weight<br/>Reset epoch loss and batch count"]
        BATCH{"Another training batch?"}
        AVG["Average scalar batch losses<br/>epoch_loss / max of 1 and batch count"]
        LOGLOSS["Append epoch, loss and effective KL weight<br/>TensorBoard: Loss/train and KL/alpha"]
        REPORT{"epoch divisible by 10<br/>or epoch is num_epochs?"}
        NEXT["Increment epoch"]
        TRAINER --> WRITER --> EPOCH
        EPOCH -->|Yes| KL --> TRAINMODE --> BATCH
        BATCH -->|No| AVG --> LOGLOSS --> REPORT
        REPORT -->|No| NEXT --> EPOCH
    end

    subgraph FORWARD["6. Each training batch - trainer.py, preprocessing.py, base.py, encoders.py, decoders.py, metrics.py"]
        USEADAPTER{"batch_adapter supplied?"}
        ONEHOT["Default adapter moves tokens to device<br/>One-hot with size_v + 1 channels<br/>Drop padding channel: padding becomes all zeros"]
        SHAPES["model_input: flattened one-hot, B by S*V<br/>batch_x: targets, B by S by V<br/>target_tokens: original token IDs, B by S"]
        UNPACK["Require a prepared three-item tuple/list<br/>model_input and target must be tensors<br/>target_tokens must be tensor or None<br/>Move tensors to device"]
        ENCODE["model forward calls encode(model_input)<br/>MLP hidden layers produce h<br/>Linear heads produce mu and log_var<br/>z = mu + exp(0.5 * log_var) * epsilon<br/>epsilon sampled from standard normal"]
        DECODE["decode uses sampled z, not mu<br/>Resolve S from target_tokens shape or decoder.size_s<br/>Initialize zero GRU hidden state<br/>Repeat each z for S positions; run GRU<br/>Linear projection yields logits B by S by V"]
        OUTPUT["AutoencoderOutput contains<br/>logits, sampled z, embedding=mu,<br/>aux containing mu and log_var"]
        LOSS["Default VAE loss: compute_elbo<br/>Check target / logits shapes match B by S by V<br/>Mask all-zero padding targets<br/>CE = mean categorical cross-entropy over real tokens<br/>KL = -0.5 * mean of 1 + log_var - mu^2 - exp(log_var)<br/>loss = CE + effective_alpha * KL"]
        FINITE{"Loss is finite?"}
        BACKPROP["optimizer.zero_grad<br/>loss.backward<br/>Clip full-model gradient norm to 0.5<br/>optimizer.step"]
        ACCUM["Accumulate loss.item; increment batch count"]
        BATCH -->|Yes| USEADAPTER
        USEADAPTER -->|Yes: default adapter shown| ONEHOT --> SHAPES --> ENCODE
        USEADAPTER -->|No| UNPACK --> ENCODE
        ENCODE --> DECODE --> OUTPUT --> LOSS --> FINITE
        FINITE -->|Yes| BACKPROP --> ACCUM --> BATCH
    end

    subgraph QUALITY["7. Reporting and early stopping - trainer.py: evaluate_quality / fit"]
        EVAL["model.eval; torch.no_grad<br/>Evaluate up to 5 batches from training loader<br/>Then evaluate every validation batch<br/>Use the same adapter and model forward path"]
        ACCURACY["Default quality: token accuracy in percent<br/>Compare target argmax with logits argmax<br/>Exclude padding; weight batch scores by real-token count<br/>No real tokens: return 0<br/>Decoder still receives sampled z during evaluation"]
        LOGQUALITY["Append report_epoch, train_quality, valid_quality<br/>TensorBoard: Recon/train and Recon/valid<br/>Print epoch, loss, KL weight and quality"]
        IMPROVE{"valid_quality strictly exceeds<br/>best_valid_quality?"}
        BEST["Update best score<br/>Reset no-improvement count to 0"]
        STALE["Increment no-improvement count<br/>once per report, not once per epoch"]
        STOP{"Count at least 20 reports<br/>AND best_valid_quality greater than 60%?"}
        EARLY["Print early stopping triggered<br/>Break epoch loop"]
        REPORT -->|Yes| EVAL --> ACCURACY --> LOGQUALITY --> IMPROVE
        IMPROVE -->|Yes| BEST --> STOP
        IMPROVE -->|No| STALE --> STOP
        STOP -->|No| NEXT
        STOP -->|Yes| EARLY
    end

    subgraph ARTIFACTS["8. Save final weights and optionally export latents - autoencoder/pipeline.py"]
        CLOSE["Close TensorBoard writer in finally<br/>Return final model and history<br/>No restoration of best-validation weights"]
        CKPT["save_autoencoder_checkpoint<br/>Create checkpoint parent directory<br/>Serialize architecture, constructor config, state_dict,<br/>model fingerprint, experiment/trainer configs,<br/>tokenizer, run name, source path and history"]
        PT[("Checkpoint at paths.path_model_save<br/>torch.save; existing destination can be overwritten")]
        EXPORT{"save_latents?"}
        INFSET["encode_latent_statistics on ALL dataset rows<br/>Including train, valid, test and any unassigned rows<br/>Preserve model mode and caller RNG state<br/>model.eval; no_grad; unshuffled DataLoader"]
        INFBATCH{"Another inference batch?"}
        INFENC["Apply adapter; call model.encode only<br/>Collect embedding; collect mu / log_var if available<br/>Default embedding is mu, not sampled z<br/>Require finite 2D arrays with consistent keys and shapes<br/>Detach to CPU; append in original row order"]
        INFEND["Restore previous model mode and RNG state<br/>Concatenate batches into NumPy matrices"]
        PAYLOAD["save_latent_outputs validates arrays and metadata<br/>Build v2 payload: embeddings, mu, log_var,<br/>row_indices, split labels / indices, vocabulary / dimensions,<br/>available smiles / selfies / names, model fingerprint,<br/>architecture, checkpoint path, source path and run name"]
        NPZOUT[("Create parent directory; np.savez_compressed<br/>Configured latent NPZ destination")]
        RESULT["Return AutoencoderPipelineResult<br/>settings, model, history, artifact paths,<br/>run_name, num_samples, size_s, size_v"]
        PRINT[/"_train prints Checkpoint: PATH<br/>Print Latents: PATH only when exported"/]
        DONE(["main returns 0<br/>Successful CLI exit"])
        EPOCH -->|No: maximum reached| CLOSE
        EARLY --> CLOSE
        CLOSE --> CKPT --> PT --> EXPORT
        EXPORT -->|No| RESULT
        EXPORT -->|Yes| INFSET --> INFBATCH
        INFBATCH -->|Yes| INFENC --> INFBATCH
        INFBATCH -->|No| INFEND --> PAYLOAD --> NPZOUT --> RESULT
        RESULT --> PRINT --> DONE
    end

    subgraph ERRORS["9. Failure handling - cli.py: main"]
        BAD["Raise ValueError or KeyError<br/>for the failed validation / lookup"]
        CAUGHT(["OSError, ValueError, KeyError or yaml.YAMLError<br/>main prints C2MCI error: MESSAGE<br/>Exit status 2"])
        MISSING(["ModuleNotFoundError<br/>main prints missing dependency and install guidance<br/>Exit status 2"])
        NONFINITE["Raise RuntimeError with epoch and batch<br/>fit finally closes TensorBoard writer"]
        UNHANDLED(["Other exception, e.g. RuntimeError or TypeError<br/>Propagates with traceback; unsuccessful exit<br/>Not converted into the CLI's status-2 message"])
        FMT -->|No| BAD
        DEFAULTKEY -->|No: custom key missing| BAD
        FOUND -->|No| BAD
        TOKCHECK -->|No| BAD
        FILEEXISTS -->|No| BAD
        CHECKSPLIT -->|No| BAD
        LOOKUP -->|No| BAD
        PATHSAFE -->|No| BAD
        MODELKNOWN -->|No| BAD
        BAD --> CAUGHT
        LOADCFG -.->|File, YAML or validation error| CAUGHT
        NPZ -.->|Archive or file error in caught classes| CAUGHT
        HANDLER -.->|Missing imported dependency| MISSING
        FINITE -->|No| NONFINITE --> UNHANDLED
        UNPACK -.->|Wrong prepared-batch structure / types| UNHANDLED
        CKPT -.->|OSError while saving| CAUGHT
        PAYLOAD -.->|ValueError while validating export| CAUGHT
        INFENC -.->|ValueError; mode / RNG restored first| CAUGHT
        NPZOUT -.->|OSError while saving| CAUGHT
    end

    classDef config fill:#e8f1ff,stroke:#3569a8,color:#142c49;
    classDef model fill:#f2eaff,stroke:#8053a5,color:#39214d;
    classDef artifact fill:#e9f7ed,stroke:#398451,color:#163c23;
    classDef error fill:#fff0f0,stroke:#b74141,color:#652323;
    class LOADCFG,CFGOUT,DATAYAML,KL,TCONFIG config;
    class MODEL,ENCODE,DECODE,OUTPUT,LOSS,INFENC model;
    class PT,NPZOUT,DONE artifact;
    class ARGERR,BAD,CAUGHT,MISSING,NONFINITE,UNHANDLED error;
```

## Reading the important branches

The training command consumes an existing representation archive. Molecular
enumeration and tokenization belong to `nhc generate-representations`, which
is a separate command. `--data` changes the input for this invocation; it
does not modify the loaded settings object or the YAML file.

`file_or_create` reuses splits only if **all three** saved split arrays exist.
If they do, malformed arrays fail validation; the loader does not silently
replace invalid saved splits. If any array is missing, this policy creates
all three splits. `create` ignores saved splits. Created splits are held in
memory; this loader does not write them back to the source archive.

Split validation permits unused rows and empty validation/test sets, but
requires at least one training row. The training pipeline prepares the test
tensor without evaluating a test score. Optional latent export encodes every
row, and marks unused rows as `unassigned`.

For the default architecture, the symbols in the chart mean:

| Symbol | Meaning |
| --- | --- |
| N | Total representation rows |
| B | Current batch size, potentially smaller than the configured maximum |
| S / `size_s` | Sequence length |
| V / `size_v` | Real vocabulary size; the padding token ID is V |
| Z / `size_z` | Latent dimension, 16 in the sample YAML |
| `size_x` | Flattened input width, S multiplied by V |

The GRU sees the same sampled latent vector at each sequence position.
`target_tokens` supplies the sequence length; its token values are not fed
to the decoder. Validation uses the model's normal forward pass, so its
decoder also receives a random posterior sample. Exported embeddings use
the posterior mean, `mu`, and are stable for fixed weights and input.

Loss averages cross-entropy over real tokens and averages the Gaussian KL
term over all elements of the latent parameter matrices. An all-padding
batch has zero reconstruction loss but still has a KL term. Epoch loss is
an average of batch losses; validation quality weights each batch by its
number of real tokens. Quality is token accuracy, not the percentage of
perfectly reconstructed molecules.

Reporting occurs every ten epochs and at the configured final epoch.
Early stopping counts reports, requires twenty consecutive reports without
a new best score, and also requires the best validation score to be
strictly greater than 60%. Those values are trainer defaults, not accepted
fields in the current training YAML. The checkpoint contains the final
weights, even if an earlier report had a better validation score.

## Options, outputs, and failure boundaries

| CLI option | Effect |
| --- | --- |
| `--config FILE` | Required; selects the training YAML passed to `load_config`. |
| `--data FILE` | Overrides `settings.data.path` when locating the representation archive. |
| `--latent-output FILE` | Overrides the derived latent path if export is enabled. Must end in `.npz` and differ from the source and checkpoint paths. |
| `--no-latent-export` | Skips latent path validation, encoding and latent saving; checkpoint saving still occurs. |

| Artifact | Destination / contents |
| --- | --- |
| TensorBoard events | `./runs/{settings.run_name}`; loss and effective KL weight every epoch; reconstruction quality on reporting epochs. |
| Model checkpoint | `settings.path_model_save`; model reconstruction metadata, weights, fingerprint, tokenizer, settings and history. Optimizer state is not saved. |
| Latent archive | `--latent-output` or `practice/latent/latent_{settings.run_name}.npz`; final-model embeddings, posterior statistics, row metadata, splits and provenance. |

The error group shows representative propagation paths. The handler in
`main()` applies to matching exceptions from the entire dispatched command,
including lazy imports. Missing dependencies receive a separate message.
Other exception types propagate normally. Once the training loop enters
its `try` block, its `finally` closes the TensorBoard writer on success or
failure. Inference similarly restores model mode and RNG state on failure.

Saving the checkpoint happens **before** latent export. If export fails,
the checkpoint and TensorBoard events can already exist. Outputs are not
transactional, and existing output destinations can be overwritten.
Two runs with the same derived name also share the default log and latent
destinations. See [config.md](config.md) for exactly how that name is built.

## Source map

| Chart groups | Implementation |
| --- | --- |
| 1, 9 | [cli.py](../cli.py): `build_parser`, `main`, `_train` |
| YAML subroutine | [config.py](../config.py): `load_config`, `resolve_device` |
| 2, 3, default batch adaptation | [preprocessing.py](../preprocessing.py): loader, split helpers, adapter registry, one-hot conversion |
| 4, 8 | [autoencoder/pipeline.py](../autoencoder/pipeline.py): `train_autoencoder`, checkpoint and latent helpers |
| 5, 6, 7 | [autoencoder/trainer.py](../autoencoder/trainer.py): `fit`, `_train_epoch`, `_run_model_on_batch`, `evaluate_quality`, `_should_stop_early` |
| Model registry and construction | [autoencoder/models.py](../autoencoder/models.py) |
| Forward pass contract | [autoencoder/base.py](../autoencoder/base.py) |
| Gaussian sampling / GRU logits | [autoencoder/encoders.py](../autoencoder/encoders.py), [autoencoder/decoders.py](../autoencoder/decoders.py) |
| Loss and token accuracy | [autoencoder/metrics.py](../autoencoder/metrics.py) |
| Epoch KL weight | [autoencoder/schedules.py](../autoencoder/schedules.py) |
| Model fingerprint | [autoencoder/inference.py](../autoencoder/inference.py) |
