import torch

# Random seed for reproducible data splits, weight init and training.
# Keep fixed when comparing how hyperparameters affect loss / reconstruction.
SEED = 42

# VAE hyperparameters
LATENT_DIM = 16

# Latent-dimension sweep. Each value trains a fresh VAE (all other
# hyperparameters fixed); their Tanimoto-decay curves are overlaid on ONE plot
# (see TANIMOTO_SWEEP_SAVE_PATH), while every other plot (PCA / t-SNE / UMAP /
# training curve) is saved separately per dimension. Edit this list to change
# the range.
LATENT_DIM_SWEEP = [4, 6, 8, 12, 16, 32]
# Width of each encoder hidden layer, in order. Add or remove entries to
# change the number of layers.
HIDDEN_DIMS = [256, 128, 64]
# Activation after each encoder hidden layer. One of the keys of
# model.ACTIVATIONS: "relu", "leaky_relu", "elu", "gelu", "silu", "tanh".
ACTIVATION = "relu"
GRU_STACK = 1
GRU_NEURONS = 128
BATCH_SIZE = 256   # increase to 512 if GPU has >16 GB VRAM
NUM_EPOCHS = 100
LR_ENC = 1e-3
LR_DEC = 1e-3
KLD_ALPHA = 1

# Bayesian Optimization settings
N_BO_ITER = 5
XI = 0.01  # exploration-exploitation balance

# Run identifier built from the key hyperparameters.
# Used for TensorBoard log dirs and saved figure filenames so that
# different runs never overwrite each other.
RUN_NAME = (
    f"ld{LATENT_DIM}_ep{NUM_EPOCHS}_bs{BATCH_SIZE}"
    f"_kld{KLD_ALPHA}_lr{LR_ENC}"
)
# Path
FRAGMENT_SDF_DIR = "./practice/fragment_sdf"
XYZ_DIR = "./practice/xyz/"
MODEL_SAVE_PATH = f"./practice/best_model_{RUN_NAME}.pt"
LATENT_SAVE_PATH = f"./practice/best_latent_{RUN_NAME}.parquet"
# Model from the last epoch. Kept in its own file so it never overwrites the best model.
FINAL_MODEL_SAVE_PATH = f"./practice/final_model_{RUN_NAME}.pt"
NUM_CORES = 16

# latent space
N_SAMPLE = None  # optional, number of the latent vectors to sample from the latent space, if None, all latent vectors will be used


def run_name_for(latent_dim):
    """RUN_NAME for a given latent dimension (all other hyperparameters fixed).

    Used by the latent-dimension sweep so each dimension's figures and
    TensorBoard logs get their own non-overwriting names.
    """
    return (
        f"ld{latent_dim}_ep{NUM_EPOCHS}_bs{BATCH_SIZE}"
        f"_kld{KLD_ALPHA}_lr{LR_ENC}"
    )


def fig_path_for(kind, latent_dim):
    """Per-dimension figure path, e.g. fig_path_for('pca', 8) ->
    'practice/pca/pca_ld8_...png'. `kind` is one of
    'pca', 'tsne', 'umap', 'training_curve'.
    """
    return f"practice/{kind}/{kind}_{run_name_for(latent_dim)}.png"

# TensorBoard log directory (view with: tensorboard --logdir runs)
TENSORBOARD_LOG_DIR = f"./runs/{RUN_NAME}"

# t-SNE point colouring (global recolour by ONE segment).
#   None        -> default GP-predicted lambda_max colouring
#   "backbone"  -> colour every point by backbone segment(s)
#   "linker"    -> colour every point by linker segment(s)
#   "wingtip"   -> colour every point by wingtip segment(s)
# Molecules with more than one fragment of the chosen segment (e.g. bidentate
# ligands) are grouped by the full combination, e.g. "benzyl + isopropyl".
# Ignored when any HIGHLIGHT_* list below is non-empty.
COLOR_TSNE_BY_SEGMENT = None

# t-SNE highlight selection. List the human-readable fragment names from
# ligands.py for the wingtips / backbones / linkers you want to mark. An empty
# list means "no constraint" for that segment. A ligand is highlighted only when
# it satisfies ALL non-empty constraints (e.g. has a listed wingtip AND a listed
# backbone); within a list, matching any one fragment is enough. Each distinct
# matched combination gets its own colour; every other ligand is greyed out.
HIGHLIGHT_WINGTIPS = []  # e.g. ["benzyl", "isopropyl"]
HIGHLIGHT_BACKBONES = []  # e.g. ["dihydroimidazol-2-ylidene"]
HIGHLIGHT_LINKERS = []  # e.g. ["o-phenylene"]

# Mark the known-lambda_max ligands on the t-SNE / UMAP (crimson stars + annotations).
SHOW_KNOWN_LIGANDS = True

# Tanimoto latent-interpolation decay measurement.
# For N_TANIMOTO_PAIRS random validation-molecule pairs (A, B), the code walks
# the straight line from mu_A to mu_B in N_INTERP_STEPS points, decodes each
# point back to a molecule, and records its Morgan-fingerprint Tanimoto
# similarity to the ORIGINAL start molecule A. Averaged over all pairs, this
# shows how gracefully the latent space "decays" from A to B.
N_INTERP_STEPS = 11     # points along each A->B interpolation (x-axis steps 0..10)
N_TANIMOTO_PAIRS = 50   # random validation pairs averaged into the curve
TANIMOTO_FP_RADIUS = 2  # Morgan (ECFP4) fingerprint radius
TANIMOTO_FP_BITS = 2048  # Morgan fingerprint length

# UMAP hyperparameters
# n_neighbors: size of the local neighbourhood used for manifold approximation.
#   Lower values focus on local structure, higher values on global structure.
# min_dist: minimum distance between points in the embedding.
#   Lower values pack points tighter into clusters.
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1

# Cluster-based UMAP colouring. When True, points are grouped with KMeans
# (on the 2-D UMAP embedding) into UMAP_N_CLUSTERS clusters, and each cluster
# is assigned a colour from a continuous hue wheel ordered by the cluster's
# angle around the embedding's centroid -- so spatially neighbouring clusters
# get similar colours and the colour sweeps smoothly as you move across the
# plot. Ignored when COLOR_TSNE_BY_SEGMENT or any HIGHLIGHT_* list is set,
# since those take priority.
COLOR_UMAP_BY_CLUSTER = True
UMAP_N_CLUSTERS = 6

# Saved figure paths (config-named so runs are self-documenting)
TSNE_SAVE_PATH = f"practice/tsne/tsne_{RUN_NAME}.png"
UMAP_SAVE_PATH = f"practice/umap/umap_{RUN_NAME}.png"
PCA_SAVE_PATH = f"practice/pca/pca_{RUN_NAME}.png"
TANIMOTO_SAVE_PATH = f"practice/tanimoto/tanimoto_{RUN_NAME}.png"
# Combined Tanimoto-decay plot for the latent-dimension sweep (spans several
# dimensions, so no single ld in the name).
TANIMOTO_SWEEP_SAVE_PATH = (
    f"practice/tanimoto/tanimoto_sweep_ep{NUM_EPOCHS}_bs{BATCH_SIZE}"
    f"_kld{KLD_ALPHA}_lr{LR_ENC}.png"
)
TRAIN_CURVE_SAVE_PATH = f"practice/training_curve/training_curve_{RUN_NAME}.png"

# Device
DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
