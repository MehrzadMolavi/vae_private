import torch

# Paths
FRAGMENT_SDF_DIR = "./practice/fragment_sdf"
XYZ_DIR = "./practice/xyz/"
MODEL_SAVE_PATH = "./practice/nhc_vae_model.pt"
NUM_CORES = 16

# Random seed for reproducible data splits, weight init and training.
# Keep fixed when comparing how hyperparameters affect loss / reconstruction.
SEED = 42

# VAE hyperparameters
LATENT_DIM = 25
LAYER_1D = 256
LAYER_2D = 128
LAYER_3D = 64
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
HIGHLIGHT_WINGTIPS = ["benzyl"]  # e.g. ["benzyl", "isopropyl"]
HIGHLIGHT_BACKBONES = []  # e.g. ["dihydroimidazol-2-ylidene"]
HIGHLIGHT_LINKERS = ["o-phenylene"]  # e.g. ["o-phenylene"]

# Mark the known-lambda_max ligands on the t-SNE (crimson stars + annotations).
SHOW_KNOWN_LIGANDS = False

# Saved figure paths (config-named so runs are self-documenting)
TSNE_SAVE_PATH = f"practice/tsne/tsne_{RUN_NAME}.png"
PCA_SAVE_PATH = f"practice/pca/pca_{RUN_NAME}.png"
TRAIN_CURVE_SAVE_PATH = f"practice/training_curve/training_curve_{RUN_NAME}.png"

# Device
DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
