# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================
# All numeric constants, seed grids and design switches live here.
#
#   duration        = N_SAMPLES / SR = 20000 / 2000 = 10 s
#   CNN input       H_in = W_in = IMAGE_SIZE = 160
#   latent dim      d_z = AE_LATENT_DIM = 64
#   VAE loss        L = ||x - x_hat||^2 + beta * KL, beta = 0.001
#   dropout         a -> mask * a / (1 - rho), rho = AE_DROPOUT = 0.2
#   AST head dim    = AST_DIM / AST_HEADS = 192 / 3 = 64
#   AST MLP dim     = AST_MLP_DIM = 2 * AST_DIM = 384
#   |D_small(f)|    = floor(f * |D_pool|), f in SMALL_FRACTIONS
#   |D_thr| / |D|   = THR_FRACTION  = 0.20
#   |D_test| / |D|  = TEST_FRACTION = 0.20
#   |D_es| / |D_train| = ES_FRACTION = 0.15
#   |D_val| / |D_small_class| = VAL_FRACTION_OF_SMALL = 0.15
# ============================================================================

import os
from pathlib import Path
import torch

# ----------------------------------------------------------------------------
# Global seeds
# ----------------------------------------------------------------------------
# SEED       : fixed split seed. MUST stay constant across all runs so that
#              D_small / D_thr / D_test are IDENTICAL for every training seed.
#              Changing it would change the data comparison (SM vs SA vs LM).
# TRAIN_SEEDS: training seed grid. Each training seed re-initialises weights,
#              shuffles the DataLoader and draws VAE samples differently.
#              Five seeds give a stable std(ddof=1) across training runs.
#
# Rationale for the values:
#   - 42 is the study base seed (kept as first element).
#   - Constant offset 200 -> easy to describe in the paper:
#     "five seeds with constant offset 200 starting from the study seed 42".
#   - Spacing > 100 removes any perception of correlated RNG streams.
#     (Modern PRNGs — MT19937, Philox, PCG64 — already mix the seed, so
#      close seeds would not actually be correlated, but spacing is the
#      convention and is easier to defend.)
#   - 5 seeds give a usable std with ddof=1 (3 seeds is too noisy).
#   - If you only have time for a quick run, shorten to 3 seeds.
# ----------------------------------------------------------------------------
SEED = 42                                     # fixed split seed
TRAIN_SEEDS = [42, 242, 442, 642, 842]        # 5 training seeds, offset 200

# ----------------------------------------------------------------------------
# Design switches
# ----------------------------------------------------------------------------
# FIXED_NORM_STATS : True  -> z-score stats (mu, sd) are computed from the
#                            full pool, so LM is IDENTICAL at every budget
#                            (a true upper bound).
#                    False -> stats from SM of each budget (original design).
# SYNTH_CLASS_MODE : "match_pool" -> synthetic class distribution matches the
#                                    pool (~20.5% abnormal); SA keeps the
#                                    same class balance at every budget.
#                    "balanced"   -> 50/50 synthetic (original design).
# GRAD_CLIP        : max-norm gradient clipping applied in both VAE and
#                    classifier training loops. Helps AttentionCNN / AST
#                    stability at small f. Set 0.0 to disable.
# ----------------------------------------------------------------------------
FIXED_NORM_STATS = True
SYNTH_CLASS_MODE = "match_pool"
GRAD_CLIP = 1.0

# ----------------------------------------------------------------------------
# Signal / spectrogram dimensions
# ----------------------------------------------------------------------------
SR, N_SAMPLES = 2000, 20000        # 10 s at 2 kHz
IMAGE_SIZE = 160                   # CNN input H = W = 160

# ----------------------------------------------------------------------------
# VAE generator hyperparameters
# ----------------------------------------------------------------------------
AE_EPOCHS = 60                     # max VAE training epochs
AE_PATIENCE = 10                   # early-stopping patience on val loss
AE_LATENT_DIM = 64                 # d_z
AE_BATCH_SIZE = 32
AE_WEIGHT_DECAY = 1e-4             # L2 regularisation lambda
AE_DROPOUT = 0.2                   # dropout rate rho

# ----------------------------------------------------------------------------
# Classifier hyperparameters
# ----------------------------------------------------------------------------
CLASSIFIER_EPOCHS = 40
CLASSIFIER_PATIENCE = 10
CLASSIFIER_BATCH_SIZE = 32
CLASSIFIER_MODELS = ["GoogLeNet", "AttentionCNN", "AST"]

# AST-specific (from the published description, trained from scratch)
AST_EPOCHS = 20
AST_LR = 2e-4
AST_BATCH_SIZE = 32
AST_DIM = 192
AST_DEPTH = 6
AST_HEADS = 3
AST_MLP_DIM = 384
AST_DROPOUT = 0.1
AST_PATIENCE = 10

# ----------------------------------------------------------------------------
# Substitution design
# ----------------------------------------------------------------------------
SMALL_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.90]   # nine budgets f

THR_FRACTION = 0.20                # |D_thr| / |D|
TEST_FRACTION = 0.20               # |D_test| / |D|
ES_FRACTION = 0.15                 # |D_es| / |D_train|
VAL_FRACTION_OF_SMALL = 0.15       # |D_val| / |D_small_class|

# ----------------------------------------------------------------------------
# Paths and device
# ----------------------------------------------------------------------------
DATA_ROOT = Path("data/physionet_challenge_2016")
ZIP_PATH = Path("data/training.zip")
DATA_URL = ("https://physionet.org/files/"
            "challenge-2016/1.0.0/training.zip")

# On Google Colab the writable root is /content; otherwise use ./outputs
IN_COLAB = os.path.isdir("/content") and os.access("/content", os.W_OK)
BASE_OUT = Path("/content/outputs") if IN_COLAB else Path("outputs")
BASE_OUT.mkdir(parents=True, exist_ok=True)

# Pick GPU when available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")