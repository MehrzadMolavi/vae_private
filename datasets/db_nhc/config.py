import os
import random
import numpy as np
import torch

# Reproducibility
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA).

    Call once at the top of the notebook/script. Does NOT enable strict
    CUDA determinism (`cudnn.deterministic=True`) — that costs ~10-30%
    perf for bitwise-identical results, which we're not requiring.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Paths
FRAGMENT_SDF_DIR = "./practice/fragment_sdf"
XYZ_DIR = None
MODEL_SAVE_PATH = "./practice/nhc_vae_model.pt"

# VAE hyperparameters
LATENT_DIM = 20
LAYER_1D = 256
LAYER_2D = 128
LAYER_3D = 64
GRU_STACK = 1
GRU_NEURONS = 128
BATCH_SIZE = 256   # increase to 512 if GPU has >16 GB VRAM
NUM_EPOCHS = 100
LR_ENC = 1e-3
LR_DEC = 1e-3
KLD_ALPHA = 0.8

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

# Saved figure paths (config-named so runs are self-documenting)
TSNE_SAVE_PATH = f"./practice/Images/tsne/tsne_{RUN_NAME}.png"
PCA_SAVE_PATH = f"./practice/Images/pca/pca_{RUN_NAME}.png"
TRAIN_CURVE_SAVE_PATH = (
    f"./practice/Images/training_curve/training_curve_{RUN_NAME}.png"
)

# Device
DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
