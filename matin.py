# ============================================================================
# PCG SYNTHETIC SUBSTITUTION STUDY
# How much real heart-sound data can VAE-generated synthetic recordings replace?
# ============================================================================
# A controlled substitution experiment on PhysioNet/CinC 2016.
#
# For each budget f in {0.1, ..., 0.9}:
#   1. Keep f * |D_pool| real recordings as SM (small measured).
#   2. Train one VAE per class on SM.
#   3. Generate (1 - f) * |D_pool| synthetic recordings.
#   4. Build SA = SM U synthetic (same size as the pool).
#   5. LM = the whole pool as real data (upper bound).
#   6. Train three classifiers (GoogLeNet, AttentionCNN, AST) on each set.
#   7. Pick a threshold on D_thr, score on D_test.
#   8. Repeat for TRAIN_SEEDS; report mean +/- std across seeds.
# ============================================================================


# ============================================================================
# SECTION 0 — IMPORTS
# ============================================================================
# Standard library, scientific stack, PyTorch, scikit-learn, plotting.
# All imports are grouped; nothing is aliased in a non-standard way.

import os, csv, zipfile, random, pickle, warnings   # stdlib utilities
from pathlib import Path                            # filesystem paths
import requests                                     # HTTP download
import numpy as np                                  # numerical arrays
import pandas as pd                                 # CSV/DataFrame
import librosa                                      # audio I/O + DSP
import torch                                        # tensors + autograd
import torch.nn as nn                               # neural-network layers
import torch.nn.functional as F                     # functional ops (interpolate)
import torchvision                                  # vision models package
import torchvision.models as models                 # GoogLeNet pretrained
from torch.utils.data import DataLoader, TensorDataset  # batching
from sklearn.model_selection import train_test_split    # stratified split
from sklearn.metrics import (                       # all metrics used later
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    f1_score, fbeta_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix,
)
import sklearn                                      # for version check
import matplotlib                                   # plotting
matplotlib.use("Agg")                               # non-interactive backend
import matplotlib.pyplot as plt                     # pyplot
warnings.filterwarnings("ignore", category=UserWarning)  # silence warnings

# ----------------------------------------------------------------------------
# NOTE on patient-wise split (limitation #7):
# PhysioNet/CinC 2016 does NOT ship patient IDs in REFERENCE.csv. The
# recordings are anonymised, so a strict patient-wise split cannot be built
# from the public release. The splits below are recording-level and stratified
# by class. If you have access to patient metadata, replace the split logic
# in main() by a GroupShuffleSplit on patient_id.
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Minimum expected library versions. If the installed version is lower,
# a [WARN] line is printed; the script still runs.
# ----------------------------------------------------------------------------
VERSIONS = {
    "torch":       "2.0.0",
    "torchvision": "0.15.0",
    "librosa":     "0.10.0",
    "numpy":       "1.24.0",
    "pandas":      "2.0.0",
    "sklearn":     "1.2.0",
    "matplotlib":  "3.7.0",
    "requests":    "2.28.0",
}


def _ver_tuple(v):
    """Convert '2.0.1' -> (2, 0, 1) for lexicographic comparison."""
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def check_versions():
    """Print installed versions and compare against VERSIONS."""
    installed = {
        "torch":       torch.__version__,
        "torchvision": torchvision.__version__,
        "librosa":     librosa.__version__,
        "numpy":       np.__version__,
        "pandas":      pd.__version__,
        "sklearn":     sklearn.__version__,
        "matplotlib":  matplotlib.__version__,
        "requests":    requests.__version__,
    }
    print("Library versions:")
    for name, exp in VERSIONS.items():
        got = installed[name]
        ok = _ver_tuple(got) >= _ver_tuple(exp)
        print(f"  [{'OK' if ok else 'WARN'}] {name:12s} "
              f"installed={got:12s} expected>={exp}")
    return installed


# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================
# All numeric constants, seed grids and design switches live here.
#
# Formulas:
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
#   - Spacing > 100 removes any perception of correlated RNG streams.
#     (Modern PRNGs — MT19937, Philox, PCG64 — already mix the seed, so
#      close seeds would not actually be correlated, but spacing is the
#      convention and is easier to defend.)
#   - 5 seeds give a usable std with ddof=1 (3 seeds is too noisy).
#   - Alternative constant-offset choice: [42, 242, 442, 642, 842]
#     (offset 200, easier to describe in one sentence). Use whichever you
#     prefer — both are valid; the property that matters is n >= 5.
# ----------------------------------------------------------------------------
SEED = 42                                     # fixed split seed

# --- Training-seed grid -----------------------------------------------------
# Five primes, spaced by > 100 (except 42, which is 2*3*7 but kept as the
# study base seed). Spacing avoids any perception of correlated streams;
# n=5 gives a usable std (ddof=1) across seeds. Reduce to 3 for a fast run.
TRAIN_SEEDS = [42, 137, 271, 521, 1009]

# --- Design switches --------------------------------------------------------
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
FIXED_NORM_STATS = True              # True -> LM is constant across budgets
SYNTH_CLASS_MODE = "match_pool"      # "match_pool" or "balanced"
GRAD_CLIP = 1.0                      # 0.0 disables clipping

# ----------------------------------------------------------------------------
# Signal / spectrogram dimensions
# ----------------------------------------------------------------------------
SR, N_SAMPLES = 2000, 20000          # 10 s at 2 kHz (duration = 20000/2000)
IMAGE_SIZE = 160                     # CNN input H = W = 160

# ----------------------------------------------------------------------------
# VAE generator hyperparameters
# ----------------------------------------------------------------------------
# Architecture: 20000 -> 256 -> 256 -> (mu, log var) each 64 (encoder)
#               64    -> 256 -> 256 -> 20000 (decoder, tanh output)
# Loss:         L = ||x - x_hat||^2 + 0.001 * KL
# Optimiser:    Adam(lr=1e-3, wd=1e-4), batch=32
# Schedule:     ReduceLROnPlateau(factor=0.5, patience=5)
# Early stop:   patience=10 on val loss, restore best weights
# ----------------------------------------------------------------------------
AE_EPOCHS = 60                       # max VAE training epochs
AE_PATIENCE = 10                     # early-stopping patience on val loss
AE_LATENT_DIM = 64                   # d_z
AE_BATCH_SIZE = 32                   # mini-batch size
AE_WEIGHT_DECAY = 1e-4               # L2 regularisation lambda
AE_DROPOUT = 0.2                     # dropout rate rho

# ----------------------------------------------------------------------------
# Classifier hyperparameters (shared by GoogLeNet and AttentionCNN)
# ----------------------------------------------------------------------------
# GoogLeNet    : lr=1e-4, epochs=40, batch=32, patience=10
#                ImageNet-pretrained; ALL layers fine-tuned; fc 1024 -> 2
# AttentionCNN : lr=1e-3, epochs=40, batch=32, patience=10
#                GoogLeNet backbone (ImageNet-pretrained) + SE attention
#                SE layers and fc randomly initialised (trained from scratch)
# Loss         : class-weighted cross-entropy
#                 L = -(1/N) sum_i w_{y_i} log softmax(f_theta(x_i))_{y_i}
#                 w_c = N / (2 * N_c)
# ----------------------------------------------------------------------------
CLASSIFIER_EPOCHS = 40
CLASSIFIER_PATIENCE = 10
CLASSIFIER_BATCH_SIZE = 32
CLASSIFIER_MODELS = ["GoogLeNet", "AttentionCNN", "AST"]

# ----------------------------------------------------------------------------
# AST-specific hyperparameters (from the published description, trained
# from scratch — no pretraining)
# ----------------------------------------------------------------------------
# Input     : 1 x 96 x 28 log-Mel spectrogram (per-recording z-score)
# Patching  : (96/16) x (28/4) = 6 x 7 = 42 patches, each 16 x 4 = 64-d
# Embed     : Linear(64, 192) per patch
# Tokens    : [CLS] + 42 patches + positional embeddings -> 43 x 192
# Encoder   : 6 Transformer blocks (pre-norm, batch_first=True):
#             d_model=192, n_heads=3, FFN=384 (GELU), dropout=0.1
# Head      : LayerNorm(h[:, 0]) -> Linear(192, 2)
# Schedule  : Adam(lr=2e-4, wd=1e-4), batch=32, max 20 epochs,
#             ReduceLROnPlateau(factor=0.5, patience=5) on val AUROC,
#             early stop patience 10
# Note      : uses only the FIRST 4 s window (one window per recording)
# ----------------------------------------------------------------------------
AST_EPOCHS = 20
AST_LR = 2e-4
AST_BATCH_SIZE = 32
AST_DIM = 192                        # d_model
AST_DEPTH = 6                        # number of Transformer blocks
AST_HEADS = 3                        # attention heads (head dim = 192/3 = 64)
AST_MLP_DIM = 384                    # FFN width (= 2 * d_model)
AST_DROPOUT = 0.1
AST_PATIENCE = 10

# ----------------------------------------------------------------------------
# Substitution design
# ----------------------------------------------------------------------------
# Nine budgets f in {0.1, ..., 0.9}.
# For each f:
#   |D_small(f)| = floor(f * |D_pool|)
#   |D_synth(f)| = |D_pool| - |D_small(f)|
#   |D_aug(f)|   = |D_pool|  (= SM U synth)
# ----------------------------------------------------------------------------
SMALL_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.90]

# Global split fractions:
#   |D_train| = 0.60 * |D|
#   |D_thr|   = 0.20 * |D|
#   |D_test|  = 0.20 * |D|
#   |D_pool|  = 0.85 * |D_train| = 0.51 * |D|
#   |D_es|    = 0.15 * |D_train| = 0.09 * |D|
#   |D_val|   = 0.15 * |D_small_class|  (per class, disjoint from train)
THR_FRACTION = 0.20
TEST_FRACTION = 0.20
ES_FRACTION = 0.15
VAL_FRACTION_OF_SMALL = 0.15

# ----------------------------------------------------------------------------
# Paths and device
# ----------------------------------------------------------------------------
DATA_ROOT = Path("data/physionet_challenge_2016")
ZIP_PATH  = Path("data/training.zip")
DATA_URL  = ("https://physionet.org/files/"
             "challenge-2016/1.0.0/training.zip")

# On Google Colab the writable root is /content; otherwise use ./outputs
IN_COLAB = os.path.isdir("/content") and os.access("/content", os.W_OK)
BASE_OUT = Path("/content/outputs") if IN_COLAB else Path("outputs")
BASE_OUT.mkdir(parents=True, exist_ok=True)

# Pick GPU when available (used in every tensor .to(DEVICE) call)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# Global seeding helper. Sets Python random, NumPy, PyTorch CPU and GPU RNGs.
# Called once below with SEED, then again in each trainer with train_seed.
# ----------------------------------------------------------------------------
def set_all_seeds(seed=SEED):
    random.seed(seed)                                 # Python random
    np.random.seed(seed)                              # NumPy (legacy RNG)
    torch.manual_seed(seed)                           # PyTorch CPU (MT19937)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)              # PyTorch GPU (Philox)


# Apply initial seed + report configuration
set_all_seeds(SEED)
check_versions()
print("Device:", DEVICE)
print("Base out:", BASE_OUT)
print("Train seeds:", TRAIN_SEEDS, f"(n={len(TRAIN_SEEDS)})")
print("FIXED_NORM_STATS:", FIXED_NORM_STATS,
      "| SYNTH_CLASS_MODE:", SYNTH_CLASS_MODE,
      "| GRAD_CLIP:", GRAD_CLIP)


# ============================================================================
# SECTION 2 — DATASET
# ============================================================================
# Download PhysioNet/CinC 2016, load WAV + label, preprocess each recording.
#
# Formulas:
#   percent        = 100 * dl / L, L = content-length, dl = bytes so far
#   chunk_size     = 1024 * 1024 = 1,048,576 bytes (1 MiB)
#   label remap    -1 -> 0 (normal), +1 -> 1 (abnormal)
#   de-mean        s'(n)   = s(n) - (1/T) * sum_{k=0}^{T-1} s(k)
#   pre-emphasis   s''(n)  = s'(n) - alpha * s'(n-1), alpha ~ 0.97
#   peak norm      s'''(n) = s''(n) / (max_k |s''(k)| + eps), eps = 1e-8
#   fixed length   T = N_SAMPLES = 20000 = 10 s @ 2000 Hz
#   short pad      if |s| < T: s <- s (+) 0_{T-|s|}
#   truncate       if |s| > T: s <- s[0:T]
#   shapes         X in R^{N x T}, y in {0,1}^N
# ============================================================================

def download_dataset():
    """Download and extract PhysioNet/CinC 2016 training set.

    Skips the download if WAVs are already present.
    Extracts the ZIP if it exists but has not been unpacked.
    """
    data_root, zip_path = Path(DATA_ROOT), Path(ZIP_PATH)
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    # Already have WAVs? -> skip
    if list(data_root.rglob("*.wav")):
        print("Dataset already present, skipping download")
        return str(data_root)

    # Have ZIP but not extracted? -> extract
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        print("ZIP already present, extracting...")
    else:
        # Streaming GET: read the response body in 1 MiB chunks
        print("Downloading PhysioNet Challenge 2016...")
        r = requests.get(DATA_URL, stream=True, allow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0"},
                         timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"Download failed HTTP {r.status_code}")

        # total = L = content-length, dl = bytes so far
        total = int(r.headers.get("content-length", 0))
        dl = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                dl += len(chunk)
                if total:
                    # percent = 100 * dl / L
                    print(f"\r  {100*dl/total:6.2f}%", end="")
        print()

        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError("Downloaded file is not a valid ZIP")

    # Extract the archive
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(data_root)

    # Sanity check: at least one WAV and one REFERENCE.csv
    wavs = len(list(data_root.rglob("*.wav")))
    refs = len(list(data_root.rglob("REFERENCE.csv")))
    print("WAV:", wavs, "| REFERENCE:", refs)
    if wavs == 0 or refs == 0:
        raise RuntimeError("Dataset is missing files after extraction")
    return str(data_root)


def read_labels(root):
    """Return dict: recording_name -> label in {0, 1}.

    Label remap:  -1 -> 0 (normal), +1 -> 1 (abnormal).
    """
    labels = {}
    dup = 0
    for rf in Path(root).rglob("REFERENCE.csv"):
        with open(rf, "r", encoding="utf-8-sig") as f:
            for row in csv.reader(f):
                if len(row) < 2:
                    continue
                name = Path(row[0].strip()).stem
                try:
                    v = int(float(row[1].strip()))
                except ValueError:
                    continue
                if name in labels:
                    dup += 1
                # label remap: -1 -> 0, +1 -> 1
                if v == -1:
                    labels[name] = 0
                elif v == 1:
                    labels[name] = 1
    print(f"Labels: {len(labels)} | normal: "
          f"{sum(v == 0 for v in labels.values())} | abnormal: "
          f"{sum(v == 1 for v in labels.values())} | dup names: {dup}")
    return labels


def load_dataset(root):
    """Load WAVs, preprocess each recording, return (X, y).

    Preprocessing chain (per recording):
        resample       -> SR = 2000 Hz, mono
        de-mean        -> s'(n)  = s(n) - mean(s)
        pre-emphasis   -> s''(n) = s'(n) - 0.97 * s'(n-1)
        peak norm      -> s'''(n)= s''(n) / (max|s''| + 1e-8)
        truncate/pad   -> exactly N_SAMPLES = 20000 samples

    Shapes:
        X in R^{N x 20000}  (float32)
        y in {0,1}^N        (int64)
    """
    labels = read_labels(root)
    sigs, tgts = [], []

    for wav in sorted(Path(root).rglob("*.wav")):
        name = wav.stem
        if name not in labels:
            continue

        # Resample to SR = 2000 Hz, mono
        s, _ = librosa.load(wav, sr=SR, mono=True)

        # De-mean: s'(n) = s(n) - mean(s)
        s = s - np.mean(s)

        # Pre-emphasis: s''(n) = s'(n) - alpha * s'(n-1), alpha ~ 0.97
        s = librosa.effects.preemphasis(s)

        # Peak normalisation: s'''(n) = s''(n) / (max|s''| + eps)
        s = s / (np.max(np.abs(s)) + 1e-8)

        # Truncate to T = N_SAMPLES
        s = s[:N_SAMPLES]

        # Zero-pad if shorter than T
        if len(s) < N_SAMPLES:
            s = np.pad(s, (0, N_SAMPLES - len(s)))

        sigs.append(s.astype(np.float32))
        tgts.append(labels[name])

    sigs = np.asarray(sigs, dtype=np.float32)
    tgts = np.asarray(tgts, dtype=np.int64)
    if len(sigs) == 0:
        raise RuntimeError("No labelled records found")

    print("Recordings:", len(sigs))
    return sigs, tgts


# ============================================================================
# SECTION 3 — FEATURES
# ============================================================================
# Converts each raw 1-D signal into:
#   - Mel dB spectrogram for the CNNs -> 3 x 160 x 160 image
#   - AST mel patch grid for the transformer -> 1 x 96 x 28
#
# Formulas:
#   CNN mel       M(t,m) = sum_f |STFT(s)(t,f)|^2 * B(f,m)
#   dB            dB(t,m) = 10 * log10( M(t,m) / max M )
#   time pad      T* = max_i T_i; if T_i < T*: edge-replicate (T*-T_i) cols
#   channel       M^{N x 64 x T*} -> X^{N x 1 x 64 x T*} -> X^{N x 3 x 64 x T*}
#   pool z-score  x_hat = (x - mu) / sigma
#   bilinear      X^{N x 3 x 64 x T*} -> X^{N x 3 x 160 x 160}
#   AST window    win_len = 4 * SR = 8000 samples (4 s)
#   AST mel       A(t,m) = mel(w), n_fft = 1024, hop = 256,
#                 96 mels, [25, 800] Hz
#   AST dB        dB_A(t,m) = 10 * log10( A(t,m) / max A )
#   AST frames    T_A < 28 -> edge-pad to 28; T_A > 28 -> crop to first 28
#   per-sample    A_hat(t,m) = (A(t,m) - mu_A) / (sigma_A + eps)
#   AST output    (N, 1, 96, 28)
# ============================================================================

def _mel(s):
    """Mel spectrogram in dB relative to its maximum.

    n_fft = 256, hop = 64, 64 mels, f in [20, 1000] Hz.
    dB relative to max: 10 * log10(M / max M).
    """
    m = librosa.feature.melspectrogram(
        y=s, sr=SR, n_fft=256, hop_length=64,
        n_mels=64, fmin=20, fmax=1000)
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)


def make_features(signals):
    """Build Mel dB spectrograms for a batch of signals.

    Time-pads all recordings to T* = max_i T_i by edge replication.
    Returns M in R^{N x 64 x T*}.
    """
    if len(signals) == 0:
        return np.zeros((0, 64, 1), dtype=np.float32)

    mels = [_mel(s) for s in signals]
    # T* = max_i T_i
    max_w = max(a.shape[1] for a in mels)
    # Edge-pad shorter spectrograms to T* columns
    padded = [
        np.pad(a, ((0, 0), (0, max_w - a.shape[1])), mode="edge")
        if a.shape[1] < max_w else a
        for a in mels
    ]
    return np.asarray(padded, dtype=np.float32)


def precompute_images(mel, mu, sd):
    """Convert M^{N x 64 x T*} into X^{N x 3 x 160 x 160} for the CNNs.

    Steps:
        1. Add channel dim:   (N, 64, T*)   -> (N, 1, 64, T*)
        2. Repeat to 3 ch:    (N, 1, 64, T*) -> (N, 3, 64, T*)
        3. Z-score:           x_hat = (x - mu) / sd
        4. Bilinear resize:   -> (N, 3, 160, 160)
    """
    if mel is None or len(mel) == 0:
        return torch.zeros((0, 3, IMAGE_SIZE, IMAGE_SIZE))

    # Add channel dim
    x = torch.from_numpy(np.asarray(mel)[:, None]).float()
    # Repeat to 3 channels (required by ImageNet-pretrained backbones)
    x = x.repeat(1, 3, 1, 1)
    # Z-score: x_hat = (x - mu) / sd
    x = (x - mu) / sd
    # Bilinear resize to 160 x 160
    return F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE),
                         mode="bilinear", align_corners=False)


def make_ast_features(signals):
    """Build per-recording 96 x 28 log-Mel spectrograms for the AST.

    Steps per recording:
        1. Take the first 4 s window:  w = s[:4 * SR]
        2. Mel spectrogram:            n_fft = 1024, hop = 256,
                                        96 mels, f in [25, 800] Hz
        3. dB relative to max:         10 * log10(A / max A)
        4. Pad or crop to 28 frames:   T_A < 28 -> edge-pad, else crop
        5. Per-sample z-score:         A_hat = (A - mu_A) / (sigma_A + eps)
        6. Stack and add channel dim:  -> (N, 1, 96, 28)
    """
    if len(signals) == 0:
        return np.zeros((0, 1, 96, 28), dtype=np.float32)

    win_len = 4 * SR   # 4 s window = 8000 samples
    out = []
    for s in signals:
        w = s[:win_len]                            # take first 4 s
        # AST mel: n_fft=1024, hop=256, 96 mels, 25-800 Hz
        m = librosa.feature.melspectrogram(
            y=w, sr=SR, n_fft=1024, hop_length=256,
            n_mels=96, fmin=25, fmax=800)
        m = librosa.power_to_db(m, ref=np.max)
        # Pad or crop to exactly 28 frames
        if m.shape[1] < 28:
            m = np.pad(m, ((0, 0), (0, 28 - m.shape[1])), mode="edge")
        elif m.shape[1] > 28:
            m = m[:, :28]
        # Per-sample z-score: A_hat = (A - mu_A) / (sigma_A + eps)
        m = (m - m.mean()) / (m.std() + 1e-8)
        out.append(m.astype(np.float32))

    # Stack and add channel dim: (N, 96, 28) -> (N, 1, 96, 28)
    return np.stack(out)[:, None, :, :].astype(np.float32)


# ============================================================================
# SECTION 4 — VAE GENERATOR
# ============================================================================
# Trains one fully connected VAE per class on the small real data, then
# samples synthetic signals from the aggregated posterior.
#
# ARCHITECTURE (per class):
#   Encoder (fully connected):
#     Linear(20000, 256) -> ReLU -> Dropout(0.2)        [hidden layer 1]
#     Linear(256,   256) -> ReLU -> Dropout(0.2)        [hidden layer 2]
#     Linear(256,   64)  -> mu                          [head, linear]
#     Linear(256,   64)  -> log sigma^2                 [head, linear]
#     => 2 hidden layers + 2 linear heads.
#   Decoder (mirrored):
#     Linear(64,  256) -> ReLU -> Dropout(0.2)          [hidden layer 1]
#     Linear(256, 256) -> ReLU -> Dropout(0.2)          [hidden layer 2]
#     Linear(256, 20000) -> Tanh                        [output in [-1, 1]]
#     => 2 hidden layers + 1 output head.
#
#   Total trainable parameters: ~5.3 M (mostly the 20000-wide layers).
#   Latent dimension: d_z = 64.
#
# LOSS:
#   L = E[||x - x_hat||^2] + beta * KL,   beta = 0.001
#   KL = -0.5 * sum_j (1 + log sigma^2_j - mu_j^2 - sigma^2_j)
#
# REPARAMETERISATION:
#   z = mu_phi(x) + sigma_phi(x) * eps,   eps ~ N(0, I)
#   sigma = exp(0.5 * log sigma^2)
#
# SAMPLING (aggregated posterior):
#   mu_bar    = (1/N_src) * sum_i mu_phi(x_i)
#   sigma_bar = max( (1/N_src) * sum_i sigma_phi(x_i), 1e-3 )
#   z_new     = mu_bar + sigma_bar * eps
#   x_new     = decoder_theta(z_new)
#
# OPTIMISATION:
#   Adam(lr=1e-3, weight_decay=1e-4), batch size 32
#   ReduceLROnPlateau(factor=0.5, patience=5)
#   Early stop: patience=10 on val loss, restore best weights
#   Gradient clipping: max-norm 1.0 (stabilises training)
# ============================================================================

class VAE(nn.Module):
    """Fully connected VAE with 64-d latent and 20000-d input/output.

    Encoder: 20000 -> 256 -> 256 -> (mu, log sigma^2), each 64.
    Decoder: 64    -> 256 -> 256 -> 20000, tanh output.

    Layer count:
        encoder   : 2 hidden Linear + ReLU + Dropout(0.2)
                    + 2 linear heads (mean, logvar)
        decoder   : 2 hidden Linear + ReLU + Dropout(0.2)
                    + 1 output Linear + Tanh
    """

    def __init__(self, n_in, latent=AE_LATENT_DIM, dropout=AE_DROPOUT):
        super().__init__()
        self.n_in = n_in
        self.latent_dim = latent

        # Encoder: two hidden layers, ReLU + dropout
        self.encoder = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout))

        # Two linear heads: mu and log sigma^2
        self.mean   = nn.Linear(256, latent)
        self.logvar = nn.Linear(256, latent)

        # Decoder: mirrored, tanh output in [-1, 1]
        self.decoder = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256),    nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_in),   nn.Tanh())

    def encode(self, x):
        """Return (mu, log sigma^2) of shape (N, 64)."""
        h = self.encoder(x)
        return self.mean(h), self.logvar(h)

    def reparameterize(self, mu, lv):
        """z = mu + sigma * eps, sigma = exp(0.5 * lv), eps ~ N(0, I)."""
        return mu + torch.randn_like(lv) * torch.exp(0.5 * lv)

    def decode(self, z):
        """x_hat = decoder(z) in [-1, 1]."""
        return self.decoder(z)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = self.reparameterize(mu, lv)
        return self.decode(z), mu, lv


def train_generator(x_train, x_val, gen_type="vae", seed=None):
    """Train one VAE for a single class.

    Arguments:
        x_train : (N_train, D) real signals for ONE class
        x_val   : (N_val,   D) held-out real signals for the SAME class
                  (disjoint from x_train; split is done by the caller)
        gen_type: name tag, used only for logging
        seed    : training seed (overrides SEED)
    """
    if seed is None:
        seed = SEED
    set_all_seeds(seed)

    if len(x_train) == 0:
        raise ValueError(f"train_generator: empty x_train for {gen_type}")

    # Mini-batch loader with batch size 32
    loader = DataLoader(
        TensorDataset(torch.tensor(x_train, dtype=torch.float32)),
        batch_size=AE_BATCH_SIZE, shuffle=True)

    has_val = x_val is not None and len(x_val) > 0
    xv = torch.tensor(x_val, dtype=torch.float32).to(DEVICE) if has_val else None

    model = VAE(x_train.shape[1]).to(DEVICE)

    # Adam with lr = 1e-3 and L2 weight decay lambda = 1e-4
    opt = torch.optim.Adam(model.parameters(), lr=1e-3,
                           weight_decay=AE_WEIGHT_DECAY)

    # ReduceLROnPlateau: halve LR if val loss does not improve for 5 epochs
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5)

    best_state, best_val, bad = None, float("inf"), 0
    model.train()

    for ep in range(AE_EPOCHS):
        running = 0.0
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            r, mu, lv = model(xb)

            # Closed-form KL: -0.5 * mean(1 + lv - mu^2 - exp(lv))
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())

            # L = E[||x - x_hat||^2] + beta * KL, beta = 0.001
            loss = torch.mean((r - xb) ** 2) + 0.001 * kl

            loss.backward()
            # Gradient clipping (max-norm)
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            running += loss.item()

        # Validation + early stopping
        if has_val:
            model.eval()
            with torch.no_grad():
                r, mu, lv = model(xv)
                kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
                vloss = (torch.mean((r - xv) ** 2) + 0.001 * kl).item()
            model.train()
            sched.step(vloss)

            if vloss < best_val - 1e-4:
                best_val = vloss
                bad = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= AE_PATIENCE:
                    print(f"  {gen_type} (seed={seed}): "
                          f"early stop at epoch {ep+1}")
                    break

        if (ep + 1) % 10 == 0:
            print(f"  {gen_type} (seed={seed}) ep {ep+1} "
                  f"loss={running/len(loader):.4f}"
                  + (f" val={best_val:.4f}" if has_val else ""))

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def generate_data(generator, source, n):
    """Sample n synthetic signals from the aggregated posterior.

    Formula:
        mu_bar    = mean_i(mu_phi(x_i))
        sigma_bar = max(mean_i(sigma_phi(x_i)), 1e-3)
        z_new     = mu_bar + sigma_bar * eps, eps ~ N(0, I)
        x_new     = decoder_theta(z_new)
    """
    if n <= 0:
        return np.zeros((0, N_SAMPLES), dtype=np.float32)

    generator.eval()
    out = []
    with torch.no_grad():
        src = torch.tensor(source, dtype=torch.float32).to(DEVICE)
        mu, lv = generator.encode(src)
        sigma = torch.exp(0.5 * lv)
        mu_mean = mu.mean(0)
        sigma_mean = torch.clamp(sigma.mean(0), min=1e-3)
        for _ in range(n):
            z = mu_mean + sigma_mean * torch.randn_like(mu_mean)
            x_hat = generator.decode(z.unsqueeze(0))
            out.append(x_hat.cpu().numpy()[0])

    return np.asarray(out, dtype=np.float32)


# ============================================================================
# SECTION 5 — CLASSIFIERS
# ============================================================================
# Three classifiers with a shared training loop.
#
# ----------------------------------------------------------------------------
# 5.A  GoogLeNet (TRANSFER LEARNING — yes)
# ----------------------------------------------------------------------------
#   Backbone : torchvision.models.googlenet, 22 layers, pretrained on
#              ImageNet-1k (GoogLeNet_Weights.DEFAULT = IMAGENET1K_V1).
#              9 Inception modules: 3a, 3b, 4a, 4b, 4c, 4d, 4e, 5a, 5b
#              + 4 max-pool layers + stem conv1/conv2/conv3.
#   Input    : 3 x 160 x 160 (channels replicated from 1-channel mel image).
#   Transfer : ALL layers fine-tuned (no freezing); only the final
#              fully-connected layer is replaced: fc 1024 -> 2.
#              Auxiliary classifiers are disabled (aux_logits = False).
#   Forward  : f = F_backbone(x) in R^{B x 1024 x h x w}
#              logits = Dropout(flatten(GAP(f))) W_fc^T + b_fc in R^{B x 2}
#   Loss     : class-weighted cross-entropy
#                L = -(1/N) sum_i w_{y_i} log softmax(f_theta(x_i))_{y_i}
#                w_c = N / (2 * N_c),   N = N_0 + N_1
#   Schedule : Adam(lr=1e-4, wd=1e-4), batch 32, max 40 epochs
#              ReduceLROnPlateau(factor=0.5, patience=5) on val AUROC
#              Early stop patience 10, restore best
#
# ----------------------------------------------------------------------------
# 5.B  AttentionCNN (GoogLeNet backbone + Squeeze-and-Excitation)
# ----------------------------------------------------------------------------
#   Backbone : GoogLeNet conv part up to the last Inception module (5b).
#              Initialised from ImageNet weights, then fine-tuned.
#              (Same pretrained weights as GoogLeNet.)
#   Attention: Channel Squeeze-and-Excitation on the 1024 feature maps:
#                s_c = (1/(H W)) * sum_{h,w} x_{c,h,w}        (GAP)
#                a   = sigma(W2 * ReLU(W1 * s))                (MLP gate)
#                W1 in R^{(C/r) x C}, W2 in R^{C x (C/r)}, r = 16
#                hidden = 1024 / 16 = 64
#                x'  = x * a                                   (reweight)
#   Head     : GAP -> Dropout(0.4) -> Linear(1024, 2)
#   Input, loss, schedule: same as GoogLeNet, but lr = 1e-3
#              (higher LR is needed because the SE layers and fc are
#               randomly initialised and trained from scratch).
#
# ----------------------------------------------------------------------------
# 5.C  Audio Spectrogram Transformer (AST) — trained from scratch
# ----------------------------------------------------------------------------
#   Pretrain : NONE. Trained from scratch on each training set.
#   Input    : 1 x 96 x 28 log-Mel spectrogram (per-recording z-score).
#   Patching : (96/16) x (28/4) = 6 x 7 = 42 patches, each 16 x 4 = 64-d.
#   Embed    : Linear(64, 192) per patch.
#   Tokens   : [CLS] + 42 patches + positional embeddings
#              -> sequence of length 43, dim 192.
#   Encoder  : 6 Transformer blocks (pre-norm, batch_first=True):
#              d_model=192, n_heads=3 (head dim = 192/3 = 64),
#              FFN=384 (GELU), dropout=0.1.
#   Head     : LayerNorm(h[:, 0]) -> Linear(192, 2).
#   Schedule : Adam(lr=2e-4, wd=1e-4), batch 32, max 20 epochs,
#              ReduceLROnPlateau(factor=0.5, patience=5) on val AUROC,
#              early stop patience 10.
#   Note     : uses only the first 4 s window (one window per recording).
#
# ----------------------------------------------------------------------------
# SHARED TRAINING LOOP (all three)
# ----------------------------------------------------------------------------
#   Decision : p(x) = softmax(f_theta(x))_1
#   Loss     : class-weighted cross-entropy
#                w_c = N / (2 * N_c)
#              guarantees sum_c w_c * N_c / N = 1
#   LR sched : eta <- eta * 0.5 if val AUROC plateaus (5 epochs)
#   Early    : if AUROC > best + 1e-4: reset bad; else bad += 1;
#              stop when bad >= patience
#   Grad clip: max-norm 1.0 (stabilises AttentionCNN / AST at small f)
# ============================================================================

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention on feature maps.

    s_c = GAP(x)_c                     (B, C)
    a   = sigmoid(W2 * ReLU(W1 * s))   (B, C)
    x'  = x * a                        (B, C, H, W)
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)   # hidden = 1024 / 16 = 64
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),   # W1: C -> C/r
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),   # W2: C/r -> C
            nn.Sigmoid())                              # gate in (0, 1)

    def forward(self, x):
        b, c, _, _ = x.size()
        # GAP: s_c = (1/(H W)) * sum_{h,w} x_{c,h,w}
        # Then SE MLP -> reshape to (B, C, 1, 1)
        w = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        # x' = x * a
        return x * w


class GoogLeNetWithAttention(nn.Module):
    """GoogLeNet conv backbone (up to inception5b) + SE + linear head.

    Backbone is initialised from ImageNet weights, then fine-tuned.
    SE layers and the final fc are randomly initialised.
    """

    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()
        # Pretrained ImageNet GoogLeNet backbone
        b = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,
                             aux_logits=True)
        # Keep the convolutional part up to the last Inception module (5b)
        # 9 Inception modules + 4 max pools + 3 stem convs
        self.features = nn.Sequential(
            b.conv1, b.maxpool1, b.conv2, b.conv3, b.maxpool2,
            b.inception3a, b.inception3b, b.maxpool3,
            b.inception4a, b.inception4b, b.inception4c,
            b.inception4d, b.inception4e, b.maxpool4,
            b.inception5a, b.inception5b)
        # SE attention on 1024 feature maps (reduction 16 -> hidden 64)
        self.attn = ChannelAttention(1024)
        # Global average pool to (B, 1024, 1, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # Dropout rho = 0.4
        self.dropout = nn.Dropout(dropout)
        # Linear classifier 1024 -> num_classes
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.features(x)                  # f = F_backbone(x)
        x = self.attn(x)                      # f' = f * a(f)
        x = self.avgpool(x)                   # f'' = GAP(f')
        return self.fc(self.dropout(torch.flatten(x, 1)))


class AST(nn.Module):
    """Audio Spectrogram Transformer for 96 x 28 log-Mel inputs.

    Patches 16 x 4 -> 6 x 7 = 42 tokens. Each token is 64-d, embedded to 192.
    Sequence = [CLS] + 42 patches + positional embeddings.
    6 pre-norm Transformer blocks, d=192, 3 heads, FFN=384, GELU.
    """

    def __init__(self, n_classes=2, n_mels=96, n_frames=28,
                 patch_h=16, patch_w=4, dim=AST_DIM, depth=AST_DEPTH,
                 n_heads=AST_HEADS, mlp_dim=AST_MLP_DIM, dropout=AST_DROPOUT):
        super().__init__()
        assert n_mels % patch_h == 0        # 96 mod 16 = 0
        assert n_frames % patch_w == 0      # 28 mod 4  = 0
        self.patch_h, self.patch_w = patch_h, patch_w

        # n_patches = (96/16) * (28/4) = 6 * 7 = 42
        n_patches = (n_mels // patch_h) * (n_frames // patch_w)
        self.n_patches = n_patches

        # Patch embedding: 16*4 = 64 -> d = 192
        self.patch_embed = nn.Linear(patch_h * patch_w, dim)
        # Learnable [CLS] token and positional embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)

        # Transformer layer: pre-norm, GELU, batch_first
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        # 6 layers
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        B = x.shape[0]
        # Split (B, 1, 96, 28) into (B, 1, 6, 7, 16, 4) patches
        x = x.unfold(2, self.patch_h, self.patch_h) \
             .unfold(3, self.patch_w, self.patch_w)
        # Flatten patches -> (B, 42, 64)
        x = x.contiguous().view(B, 1, self.n_patches,
                                self.patch_h * self.patch_w).squeeze(1)
        # t_p = W_p * flat(patch_p) + b_p
        x = self.patch_embed(x)
        # [CLS] repeated B times: (B, 1, 192)
        cls = self.cls_token.expand(B, -1, -1)
        # seq = [CLS; patches] + E_pos -> (B, 43, 192)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        # h = Transformer(seq)
        x = self.transformer(x)
        # h_[CLS] = LayerNorm(h[:, 0])
        x = self.norm(x[:, 0])
        # logits = h_[CLS] W_head^T + b_head -> (B, 2)
        return self.head(x)


def create_model(name):
    """Build one of the three classifiers on DEVICE."""
    if name == "GoogLeNet":
        # Pretrained GoogLeNet; replace final fc: 1024 -> 2.
        # All layers fine-tuned; aux_logits disabled.
        m = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,
                             aux_logits=True)
        m.fc = nn.Linear(m.fc.in_features, 2)
        m.aux_logits = False
    elif name == "AttentionCNN":
        m = GoogLeNetWithAttention(2)
    elif name == "AST":
        m = AST(2)
    else:
        raise ValueError(name)
    return m.to(DEVICE)


def _probs(model, img):
    """Return p(x) = softmax(f_theta(x))_1 for a batch of images."""
    model.eval()
    with torch.inference_mode():
        return torch.softmax(model(img.to(DEVICE)), dim=1)[:, 1].cpu().numpy()


def _safe_class_weights(y):
    """Class weights w_c = N / (2 * N_c), with a fallback if a class is empty.

    Guarantees sum_c w_c * N_c / N = 1.
    """
    counts = np.bincount(y, minlength=2).astype(np.float32)
    if counts[0] == 0 or counts[1] == 0:
        return [1.0, 1.0]
    counts = np.maximum(counts, 1.0)
    return (counts.sum() / (2.0 * counts)).tolist()


def train_classifier(name, img_train, y_train, img_val=None, y_val=None,
                     class_weights=None, seed=None):
    """Train one classifier with class-weighted CE and val-AUROC early stop.

    Hyperparameters:
        GoogLeNet    : lr=1e-4, epochs=40, batch=32, patience=10
        AttentionCNN : lr=1e-3, epochs=40, batch=32, patience=10
        AST          : lr=2e-4, epochs=20, batch=32, patience=10

    LR schedule : ReduceLROnPlateau(mode='max', factor=0.5, patience=5)
                  on val AUROC
    Grad clip   : max-norm 1.0
    """
    if seed is None:
        seed = SEED
    set_all_seeds(seed)

    if len(img_train) == 0:
        raise ValueError(f"train_classifier: empty img_train for {name}")

    # Per-model hyperparameters
    if name == "AST":
        epochs, lr, bs, patience = AST_EPOCHS, AST_LR, AST_BATCH_SIZE, AST_PATIENCE
    else:
        epochs, bs, patience = CLASSIFIER_EPOCHS, CLASSIFIER_BATCH_SIZE, CLASSIFIER_PATIENCE
        lr = 1e-3 if name == "AttentionCNN" else 1e-4

    loader = DataLoader(
        TensorDataset(img_train, torch.tensor(y_train)),
        batch_size=bs, shuffle=True)

    model = create_model(name)

    # Adam with L2 weight decay lambda = 1e-4
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Halve LR if val AUROC does not improve for 5 epochs
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=5)

    # Class-weighted cross-entropy
    cw = (torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
          if class_weights is not None else None)
    crit = nn.CrossEntropyLoss(weight=cw)

    best_state, best_score, bad = None, -float("inf"), 0
    use_es = img_val is not None and y_val is not None
    model.train()

    for ep in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            # Gradient clipping (max-norm)
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

        # Validation + early stopping on val AUROC
        if use_es:
            vp = _probs(model, img_val)
            try:
                score = roc_auc_score(y_val, vp)
            except ValueError:
                score = 0.5
            sched.step(score)

            if score > best_score + 1e-4:
                best_score = score
                bad = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"    {name} (seed={seed}): early stop at epoch {ep+1} "
                          f"(val AUC={best_score:.4f})")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_probs(model, features, mu=None, sd=None, is_ast=False):
    """Predict P(abnormal) for a batch of raw features.

    For CNNs, features are Mel spectrograms; for the AST, they are
    96 x 28 patch grids. The CNN path applies z-score + resize via
    precompute_images.
    """
    if is_ast:
        x = torch.from_numpy(np.asarray(features)).float()
    else:
        x = precompute_images(features, mu, sd)
    return _probs(model, x)


# ============================================================================
# SECTION 6 — METRICS AND THRESHOLD SELECTION
# ============================================================================
# Picks a decision threshold t* on D_thr, then computes all metrics on D_test
# at that fixed t*.
#
# Formulas:
#   decision      y_hat_i = 1[p_i >= t]
#   grid          T_grid = linspace(0.01, 0.99, 197) = {0.01, 0.015, ..., 0.99}
#   objective     B(t) = 0.5 * (TPR(t) + TNR(t))   = balanced accuracy
#                 TPR(t) = TP/(TP+FN),  TNR(t) = TN/(TN+FP)
#   selection     t* = argmax_{t in T_grid} B(t)
#   confusion     TN, FP, FN, TP
#   metrics       Accuracy      = (TP+TN)/(TP+TN+FP+FN)
#                 BalancedAcc   = 0.5*(TPR+TNR)
#                 Precision     = TP/(TP+FP)
#                 Recall (TPR)  = TP/(TP+FN)
#                 Specificity   = TN/(TN+FP)
#                 F1            = 2PR/(P+R)
#                 F2            = 5PR/(4P+R)
#                 MCC           = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
#                 Kappa         = (p_o - p_e)/(1 - p_e)
#                 AUROC         = int TPR d(FPR) = P(p(x+) > p(x-))
#                 PR-AUC        = int P d(R)
#                 Brier         = (1/N) sum_i (p_i - y_i)^2
#                 NLL           = -(1/N) sum_i [y log p + (1-y) log(1-p)]
# ============================================================================

def pick_threshold(probs, y):
    """Return (t*, B(t*)) where t* maximises BA on D_thr.

    Grid: 197 points in [0.01, 0.99].
    B(t) = 0.5 * (TPR(t) + TNR(t)).
    """
    grid = np.linspace(0.01, 0.99, 197)
    scores = [balanced_accuracy_score(y, probs >= t) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def metrics_at_threshold(probs, y, t):
    """Compute the full metric dict on D_test at threshold t."""
    pred = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "threshold":         t,
        "accuracy":          accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision":         precision_score(y, pred, zero_division=0),
        "recall":            recall_score(y, pred, zero_division=0),
        "specificity":       spec,
        "f1":                f1_score(y, pred, zero_division=0),
        "f2":                fbeta_score(y, pred, beta=2, zero_division=0),
        "mcc":               matthews_corrcoef(y, pred),
        "kappa":             cohen_kappa_score(y, pred),
        "auroc":             roc_auc_score(y, probs),
        "pr_auc":            average_precision_score(y, probs),
        "brier":             brier_score_loss(y, probs),
        "nll":               log_loss(y, np.clip(probs, 1e-9, 1 - 1e-9)),
    }


# ============================================================================
# SECTION 7 — FIGURE PLOTTING
# ============================================================================
# Bars show MEAN over TRAIN_SEEDS; error bars show STD (ddof=1) over
# TRAIN_SEEDS. With len(TRAIN_SEEDS) == 5 the std estimate is stable.
#
# Formulas:
#   bar position  bar_pos(k, i) = x_k + (i - 1) * w
#                 x_k = k, k = 0..8, i in {0,1,2}, w = 0.27
#                 i=0: x_k - w (red) | i=1: x_k (green) | i=2: x_k + w (blue)
#   ticks         tick_k = x_k = k
#   bar height    h(k, i, met) = mean over seeds of met(fraction_k, regime_i)
#   error bar     e(k, i, met) = std(ddof=1) over seeds
#   y-axis        0 <= y <= 1.05
#   subplot grid  n_rows = 1, n_cols = |M| = 3
#                 figsize = (5.5 * |M|, 4.2) = (16.5, 4.2) inches
#   export        PNG dpi = 300, PDF vector, bbox = "tight"
# ============================================================================

CASE_COLORS = {
    "small_measured":  "#d62728",   # red
    "small_augmented": "#2ca02c",   # green
    "large_measured":  "#1f77b4",   # blue
}
CASE_LABELS = {
    "small_measured":  "Small (measured)",
    "small_augmented": "Small + VAE",
    "large_measured":  "Large (measured)",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save_fig(fig, out_dir, name):
    """Save both PNG (300 dpi) and vector PDF."""
    fig.savefig(Path(out_dir) / f"{name}.png")
    fig.savefig(Path(out_dir) / f"{name}.pdf")


def plot_bars_overall(headline_df, fig_dir):
    """Plot mean +/- std across seeds for four metrics and three models."""
    metrics_list = ["balanced_accuracy", "auroc", "f1", "mcc"]
    models_list = list(headline_df["model"].unique())

    for metric in metrics_list:
        # 1 row, |M| columns, shared y-axis
        fig, axes = plt.subplots(
            1, len(models_list),
            figsize=(5.5 * len(models_list), 4.2),
            sharey=True)
        if len(models_list) == 1:
            axes = [axes]

        for ax, mn in zip(axes, models_list):
            sub = headline_df[headline_df["model"] == mn]
            x = np.arange(len(SMALL_FRACTIONS))   # x_k = k
            w = 0.27                              # bar width

            for i, case in enumerate(["small_measured",
                                      "small_augmented",
                                      "large_measured"]):
                vals, errs = [], []
                for f in SMALL_FRACTIONS:
                    s = sub[(sub["fraction"] == f) &
                            (sub["case"] == case)][metric]
                    vals.append(float(s.mean()))                # mean over seeds
                    errs.append(float(s.std(ddof=1))            # std over seeds
                                if len(s) > 1 else 0.0)
                ax.bar(x + (i - 1) * w, vals, w,
                       yerr=errs, capsize=2,
                       color=CASE_COLORS[case], label=CASE_LABELS[case])

            ax.set_xticks(x)
            ax.set_xticklabels([f"{f:.1f}" for f in SMALL_FRACTIONS])
            ax.set_ylim(0, 1.05)
            ax.set_title(mn)
            ax.set_xlabel("Small-data fraction f")
            ax.set_ylabel(metric)

        axes[-1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        save_fig(fig, fig_dir, f"bars_overall_{metric}")
        plt.close(fig)


# ============================================================================
# SECTION 8 — EXPERIMENT RUNNER
# ============================================================================
# Orchestrates the full grid: for each classifier x fraction x training seed:
#   1. Carve D_small out of D_pool (split seed is fixed = SEED).
#   2. Train a VAE per class on D_small.
#   3. Generate n_needed = |D_pool| - |D_small| synthetic signals.
#   4. Build D_aug = D_small U D_synth.
#   5. For each of the three regimes (SM, SA, LM):
#        a. Train the classifier.
#        b. Pick t* on D_thr.
#        c. Compute all metrics on D_test.
#   6. Append three rows to headline_df (with the training seed tag).
#
# Formulas:
#   small split   |D_small(f)| = floor(f * |D_pool|)
#   VAE val split |D_val,c| = 0.15 * |D_small,c|  (per class, disjoint)
#   synthetic     n_needed = |D_pool| - |D_small|
#                 n_c      = round(n_needed * pool_class_share[c])
#                            (if SYNTH_CLASS_MODE == "match_pool")
#                 n_c      = floor(n_needed / 2) + remainder
#                            (if SYNTH_CLASS_MODE == "balanced")
#   augmented     |D_aug| = |D_small| + n_needed = |D_pool|
#   z-score       mu = mean(M_pool), sigma = std(M_pool) + 1e-8
#                 (if FIXED_NORM_STATS else mean/std of M_small)
#   threshold     t* = argmax_t 0.5*(TPR(t) + TNR(t)) on D_thr
#   class weights w_c = N / (2 * N_c)
#
# Outputs (per generator):
#   headline_<g>.csv             : every row, with `seed` column
#   aggregated_<g>.csv           : mean + std across seeds, per (model, f, case)
#   summary_<g>.csv              : headline subset (no probs)
#   real_data_equivalent_<g>.csv : real-data equivalent at f = 0.1
#   probs_<g>.pkl                : per-seed test probabilities
#   bars_overall_<metric>.{png,pdf}
# ============================================================================

def _stratified_class_split(y, frac_val, seed):
    """Return disjoint train/val indices for ONE class.

    |val| = max(1, round(frac_val * |class|)), capped at |class| - 1.
    """
    idx = np.arange(len(y))
    if len(idx) < 2:
        return idx, np.array([], dtype=int)
    n_val = max(1, int(round(frac_val * len(idx))))
    if n_val >= len(idx):
        n_val = len(idx) - 1
    tr, v = train_test_split(idx, test_size=n_val, random_state=seed)
    return tr, v


def aggregate_seeds_to_csv(headline_df, out_dir, gen_type):
    """Group by (model, fraction, case, generator) and write mean/std."""
    group_cols = ["model", "fraction", "case", "generator"]
    metric_cols = ["balanced_accuracy", "auroc", "f1", "mcc",
                   "recall", "specificity", "threshold"]
    rows = []
    for keys, grp in headline_df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        for m in metric_cols:
            row[f"{m}_mean"] = float(grp[m].mean())
            row[f"{m}_std"]  = (float(grp[m].std(ddof=1))
                                if len(grp) > 1 else 0.0)
        row["n_seeds"] = int(len(grp))
        rows.append(row)
    agg_df = pd.DataFrame(rows)
    agg_df.to_csv(out_dir / f"aggregated_{gen_type}.csv", index=False)
    return agg_df


def compute_real_data_equivalent(agg_df, frac=0.1, n_pool=1652):
    """Compute real-data equivalent at budget `frac`.

    For each (model, metric):
        find f_eq where the linearly interpolated SM curve reaches SA(frac).
        equivalent = (f_eq - frac) * n_pool.

    Uses the seed-averaged CSV so the estimate is less noisy.
    """
    out = []
    for model in agg_df["model"].unique():
        for metric in ["balanced_accuracy_mean", "auroc_mean", "f1_mean"]:
            sm = agg_df[(agg_df["model"] == model) &
                        (agg_df["case"] == "small_measured")].sort_values("fraction")
            sa = agg_df[(agg_df["model"] == model) &
                        (agg_df["case"] == "small_augmented") &
                        (agg_df["fraction"] == frac)]
            if len(sa) == 0 or len(sm) < 2:
                continue
            sa_val = float(sa[metric].iloc[0])
            sm_f = sm["fraction"].values
            sm_v = sm[metric].values
            f_eq = None
            for i in range(len(sm_f) - 1):
                if sm_v[i] <= sa_val <= sm_v[i + 1]:
                    t = (sa_val - sm_v[i]) / (sm_v[i + 1] - sm_v[i] + 1e-12)
                    f_eq = sm_f[i] + t * (sm_f[i + 1] - sm_f[i])
                    break
            equiv = (f_eq - frac) * n_pool if f_eq is not None else float("nan")
            out.append({"model": model, "metric": metric,
                        "sa_value": sa_val, "f_eq": f_eq, "equivalent": equiv})
    return pd.DataFrame(out)


def run_one_generator(gen_type, signals, labels,
                      idx_thr, idx_test, idx_pool_main, idx_es):
    """Run the full grid for a single generator type (currently only "vae")."""
    out_dir = BASE_OUT / gen_type
    out_dir.mkdir(parents=True, exist_ok=True)

    x_thr,  y_thr  = signals[idx_thr],  labels[idx_thr]
    x_test, y_test = signals[idx_test], labels[idx_test]
    x_pool, y_pool = signals[idx_pool_main], labels[idx_pool_main]
    x_es,   y_es   = signals[idx_es],   labels[idx_es]

    USE_AST = "AST" in CLASSIFIER_MODELS

    # Precompute fixed features once per dataset split
    print("Precomputing fixed features (test/thr/es/pool) ...")
    thr_mel  = make_features(x_thr)
    test_mel = make_features(x_test)
    es_mel   = make_features(x_es)
    pool_mel = make_features(x_pool)
    thr_ast  = make_ast_features(x_thr)  if USE_AST else None
    test_ast = make_ast_features(x_test) if USE_AST else None
    es_ast   = make_ast_features(x_es)   if USE_AST else None
    pool_ast = make_ast_features(x_pool) if USE_AST else None

    all_headline = []
    all_probs    = []

    for frac in SMALL_FRACTIONS:
        print(f"\n=== {gen_type} | f={frac:.2f} ===")

        # SM subset: fixed by SEED=42, same for all training seeds
        small_idx, _ = train_test_split(
            np.arange(len(y_pool)), test_size=1.0 - frac,
            stratify=y_pool, random_state=SEED)
        small_idx = np.sort(small_idx)

        x_small, y_small = x_pool[small_idx], y_pool[small_idx]
        small_mel = pool_mel[small_idx]
        small_ast = make_ast_features(x_small) if USE_AST else None

        # CNN normalisation stats
        if FIXED_NORM_STATS:
            # LM is identical at every budget -> true upper bound.
            sm_mu = float(pool_mel.mean())
            sm_sd = float(pool_mel.std() + 1e-8)
        else:
            sm_mu = float(small_mel.mean())
            sm_sd = float(small_mel.std() + 1e-8)

        # VAE train/val split, fixed (same for all training seeds)
        vae_splits = {}
        for c in (0, 1):
            xc = x_small[y_small == c]
            tr_i, v_i = _stratified_class_split(
                np.zeros(len(xc)), VAL_FRACTION_OF_SMALL, SEED)
            vae_splits[c] = (xc[tr_i],
                             xc[v_i] if len(v_i) else None)

        # Synthetic class counts
        n_needed = len(x_pool) - len(x_small)
        if SYNTH_CLASS_MODE == "balanced":
            # 50/50 synthetic; remainder to abnormal
            n_each = n_needed // 2
            rem = n_needed - 2 * n_each
            synth_counts = {0: n_each, 1: n_each + rem}
        else:  # "match_pool"
            # Match the pool's abnormal share (~20.5%)
            pool_abn = float(y_pool.mean())
            n_abn = int(round(n_needed * pool_abn))
            synth_counts = {0: n_needed - n_abn, 1: n_abn}

        # Loop over training seeds
        for train_seed in TRAIN_SEEDS:
            print(f"  seed={train_seed}")

            # Train one VAE per class
            gens = {}
            for c in (0, 1):
                x_tr, x_va = vae_splits[c]
                gens[c] = train_generator(x_tr, x_va,
                                          gen_type, seed=train_seed)

            # Sample synthetic data
            synth_parts, synth_y_parts = [], []
            for c in (0, 1):
                n_c = synth_counts[c]
                if n_c > 0:
                    xc = x_small[y_small == c]
                    s_c = generate_data(gens[c], xc, n_c)
                    synth_parts.append(s_c)
                    synth_y_parts.append(np.full(n_c, c, dtype=np.int64))
            if synth_parts:
                synth_x = np.concatenate(synth_parts)
                synth_y = np.concatenate(synth_y_parts)
            else:
                synth_x = np.zeros((0, N_SAMPLES), dtype=np.float32)
                synth_y = np.zeros((0,), dtype=np.int64)

            x_aug = np.concatenate([x_small, synth_x])
            y_aug = np.concatenate([y_small, synth_y])

            # Features for the augmented set
            aug_mel = make_features(x_aug)
            aug_ast = make_ast_features(x_aug) if USE_AST else None

            cases = {
                "small_measured": {
                    "x": x_small, "y": y_small, "mel": small_mel,
                    "mu": sm_mu, "sd": sm_sd, "ast": small_ast},
                "small_augmented": {
                    "x": x_aug, "y": y_aug, "mel": aug_mel,
                    "mu": sm_mu, "sd": sm_sd, "ast": aug_ast},
                "large_measured": {
                    "x": x_pool, "y": y_pool, "mel": pool_mel,
                    "mu": sm_mu, "sd": sm_sd, "ast": pool_ast},
            }

            for model_name in CLASSIFIER_MODELS:
                print(f"    {model_name}")
                for case, payload in cases.items():
                    yv = payload["y"]
                    mu, sd = payload["mu"], payload["sd"]
                    cw = _safe_class_weights(yv)

                    if model_name == "AST":
                        img_train = torch.from_numpy(payload["ast"]).float()
                        img_val   = torch.from_numpy(es_ast).float()
                    else:
                        img_train = precompute_images(payload["mel"], mu, sd)
                        img_val   = precompute_images(es_mel, mu, sd)

                    m = train_classifier(model_name, img_train,
                                         torch.tensor(yv), img_val, y_es, cw,
                                         seed=train_seed)

                    if model_name == "AST":
                        vp = predict_probs(m, thr_ast, is_ast=True)
                        tp = predict_probs(m, test_ast, is_ast=True)
                    else:
                        vp = predict_probs(m, thr_mel, mu, sd, is_ast=False)
                        tp = predict_probs(m, test_mel, mu, sd, is_ast=False)

                    t_star, _ = pick_threshold(vp, y_thr)
                    met = metrics_at_threshold(tp, y_test, t_star)
                    met.update({"model": model_name, "fraction": frac,
                                "case": case, "generator": gen_type,
                                "seed": train_seed})
                    all_headline.append(met)

                    all_probs.append({
                        "model": model_name, "fraction": frac, "case": case,
                        "seed": train_seed, "threshold": t_star,
                        "test_probs": tp, "test_labels": y_test,
                    })

                    print(f"      {case:16s} BA={met['balanced_accuracy']:.4f} "
                          f"AUROC={met['auroc']:.4f} thr={t_star:.3f}")

    # ---- Save outputs --------------------------------------------------------
    headline_df = pd.DataFrame(all_headline)
    headline_df.to_csv(out_dir / f"headline_{gen_type}.csv", index=False)

    agg_df = aggregate_seeds_to_csv(headline_df, out_dir, gen_type)
    print("\nAggregated (mean over seeds) preview:")
    print(agg_df[["model", "fraction", "case", "n_seeds",
                  "balanced_accuracy_mean", "balanced_accuracy_std"]].head(12))

    equiv_df = compute_real_data_equivalent(agg_df, frac=0.1)
    equiv_df.to_csv(out_dir / f"real_data_equivalent_{gen_type}.csv",
                    index=False)
    print("\nReal-data equivalent at f=0.10 (seed-averaged):")
    print(equiv_df)

    keep = ["model", "fraction", "case", "generator", "seed", "threshold",
            "balanced_accuracy", "auroc", "f1", "mcc", "recall", "specificity"]
    headline_df[keep].to_csv(out_dir / f"summary_{gen_type}.csv", index=False)

    with open(out_dir / f"probs_{gen_type}.pkl", "wb") as f:
        pickle.dump(all_probs, f)

    plot_bars_overall(headline_df, out_dir)
    return headline_df


# ============================================================================
# SECTION 9 — MAIN
# ============================================================================
# Loads the dataset, creates the four splits, and calls run_one_generator.
#
# Formulas:
#   global splits  |D_train| = 0.60 * |D|
#                  |D_thr|   = 0.20 * |D|
#                  |D_test|  = 0.20 * |D|
#   train -> pool  |D_pool| = 0.85 * |D_train| = 0.51 * |D|
#   train -> es    |D_es|   = 0.15 * |D_train| = 0.09 * |D|
#   thr/test size  test_size = TEST_FRACTION / (THR_FRACTION + TEST_FRACTION)
#                             = 0.20 / (0.20 + 0.20) = 0.5
#                  => |D_thr| = |D_test| = 0.20 * |D|  (symmetric)
#   stratify       P(y=1 | split) = P(y=1 | D) for every split
# ============================================================================

def main():
    """Entry point: split data, then run the substitution study."""
    root = download_dataset()
    signals, labels = load_dataset(root)
    idx = np.arange(len(labels))

    # First split: train (0.60) vs tmp (0.40)
    idx_train, idx_tmp = train_test_split(
        idx, test_size=THR_FRACTION + TEST_FRACTION,
        stratify=labels, random_state=SEED)

    # Second split: thr (0.20) vs test (0.20) from tmp
    idx_thr, idx_test = train_test_split(
        idx_tmp,
        test_size=TEST_FRACTION / (THR_FRACTION + TEST_FRACTION),
        stratify=labels[idx_tmp], random_state=SEED)

    # Third split: pool (0.85 of train) vs es (0.15 of train)
    idx_pool_main, idx_es = train_test_split(
        idx_train, test_size=ES_FRACTION,
        stratify=labels[idx_train], random_state=SEED)

    for gen_type in ["vae"]:
        try:
            df = run_one_generator(gen_type, signals, labels,
                                   idx_thr, idx_test,
                                   idx_pool_main, idx_es)
        except Exception as e:
            print(f"[{gen_type}] failed: {e}")
            raise


if __name__ == "__main__":
    main()
