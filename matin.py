# -*- coding: utf-8 -*-
"""
PhysioNet Challenge 2016 — Substitution Study (VAE only)
========================================================
"""

# ============================================================================
# IMPORTS
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Binds external libraries. No computation happens here.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# None. Module bindings only.
#
# VARIABLE INVENTORY
# ------------------
# os, csv, zipfile, random, pickle, warnings : stdlib modules
# Path                                        : pathlib.Path class
# requests                                    : HTTP client module
# np                                          : numpy module
# pd                                          : pandas module
# librosa                                     : audio/spectrogram module
# torch, nn, F                                : PyTorch core / nn / functional
# models                                      : torchvision.models
# DataLoader, TensorDataset                   : torch.utils.data
# train_test_split                            : sklearn.model_selection
# *_score, confusion_matrix, …                : sklearn.metrics
# plt, matplotlib                             : plotting
# ============================================================================

import os, csv, zipfile, random, pickle, warnings          # math: —
from pathlib import Path                                   # math: —
import requests                                            # math: —
import numpy as np                                         # math: —
import pandas as pd                                        # math: —
import librosa                                             # math: —
import torch                                               # math: —
import torch.nn as nn                                      # math: —
import torch.nn.functional as F                            # math: —
import torchvision.models as models                        # math: —
from torch.utils.data import DataLoader, TensorDataset     # math: —
from sklearn.model_selection import train_test_split       # math: —
from sklearn.metrics import (                              # math: —
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    f1_score, fbeta_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix,
)
import matplotlib                                          # math: —
matplotlib.use("Agg")                                      # math: —
import matplotlib.pyplot as plt                            # math: —
warnings.filterwarnings("ignore", category=UserWarning)    # math: —


# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Declares every numeric constant once, at the top, so the rest of the file
# can refer to a name instead of a magic number.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Recording duration:
#       duration = N_SAMPLES / SR = 20000 / 2000 = 10 s
#
# 2. CNN input size:
#       H_in = W_in = IMAGE_SIZE = 160
#
# 3. VAE latent space:
#       z ∈ R^{d_z},  d_z = AE_LATENT_DIM = 64
#
# 4. VAE loss (constants used here):
#       L = ‖x − x̂‖² + β·KL + λ‖θ‖²,   β = 0.001 (literal in Sec 4),
#                                          λ = AE_WEIGHT_DECAY = 1e-4
#
# 5. Dropout scaling:
#       a → mask · a / (1 − ρ),   ρ = AE_DROPOUT = 0.2
#
# 6. AST head dimension:
#       head_dim = AST_DIM / AST_HEADS = 192 / 3 = 64
#
# 7. AST FFN width:
#       mlp_dim = AST_MLP_DIM = 2 · AST_DIM = 384
#
# 8. Small-split size for each fraction:
#       |D_small(f)| = ⌊f · |D_pool|⌋,   f ∈ SMALL_FRACTIONS
#
# 9. Global split proportions:
#       |D_thr|  / |D|       = THR_FRACTION  = 0.20
#       |D_test| / |D|       = TEST_FRACTION = 0.20
#       |D_es|   / |D_train| = ES_FRACTION   = 0.15
#       |D_val|  / |D_small| = VAL_FRACTION_OF_POOL = 0.15
#
# VARIABLE INVENTORY
# ------------------
# SEED                    : int    = 42
# SR, N_SAMPLES           : int    = 2000, 20000
# IMAGE_SIZE              : int    = 160
# AE_EPOCHS               : int    = 60
# AE_PATIENCE             : int    = 10
# AE_LATENT_DIM           : int    = 64
# AE_BATCH_SIZE           : int    = 32
# AE_WEIGHT_DECAY         : float  = 1e-4
# AE_DROPOUT              : float  = 0.2
# CLASSIFIER_EPOCHS       : int    = 40
# CLASSIFIER_PATIENCE     : int    = 10
# CLASSIFIER_BATCH_SIZE   : int    = 32
# CLASSIFIER_MODELS       : list[str] = 3 names
# AST_EPOCHS              : int    = 20
# AST_LR                  : float  = 2e-4
# AST_BATCH_SIZE          : int    = 32
# AST_DIM                 : int    = 192
# AST_DEPTH               : int    = 6
# AST_HEADS               : int    = 3
# AST_MLP_DIM             : int    = 384
# AST_DROPOUT             : float  = 0.1
# AST_PATIENCE            : int    = 10
# SMALL_FRACTIONS         : list[float] = [0.1..0.9]
# THR_FRACTION            : float  = 0.20
# TEST_FRACTION           : float  = 0.20
# ES_FRACTION             : float  = 0.15
# VAL_FRACTION_OF_POOL    : float  = 0.15
# DATA_ROOT, ZIP_PATH     : Path
# DATA_URL                : str
# IN_COLAB                : bool
# BASE_OUT                : Path
# DEVICE                  : torch.device
# ============================================================================

SEED = 42
# var: SEED — int — 42
# math: — (integer constant; no formula)

SR, N_SAMPLES = 2000, 20000
# var: SR — int — 2000 Hz ; N_SAMPLES — int — 20000
# math: duration = N_SAMPLES / SR = 20000 / 2000 = 10 s

IMAGE_SIZE = 160
# var: IMAGE_SIZE — int — 160
# math: H_in = W_in = IMAGE_SIZE = 160

AE_EPOCHS = 60                                    # math: E_AE = 60
AE_PATIENCE = 10                                  # math: p_AE = 10
AE_LATENT_DIM = 64                                # math: d_z = 64
AE_BATCH_SIZE = 32                                # math: B = 32
AE_WEIGHT_DECAY = 1e-4                            # math: λ_L2 = 1e-4
AE_DROPOUT = 0.2                                  # math: ρ_AE = 0.2

CLASSIFIER_EPOCHS = 40                            # math: E_clf = 40
CLASSIFIER_PATIENCE = 10                          # math: p_clf = 10
CLASSIFIER_BATCH_SIZE = 32                        # math: B_clf = 32
CLASSIFIER_MODELS = ["GoogLeNet", "AttentionCNN", "AST"]
# math: M = {GoogLeNet, AttentionCNN, AST}, |M| = 3

AST_EPOCHS = 20                                   # math: E_AST = 20
AST_LR = 2e-4                                     # math: η_AST = 2e-4
AST_BATCH_SIZE = 32                               # math: B_AST = 32
AST_DIM = 192                                     # math: d = 192
AST_DEPTH = 6                                     # math: L = 6
AST_HEADS = 3                                     # math: h = 3
AST_MLP_DIM = 384                                 # math: mlp_dim = 384
AST_DROPOUT = 0.1                                 # math: ρ_A = 0.1
AST_PATIENCE = 10                                 # math: p_A = 10

SMALL_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.90]
# math: F = {0.1,…,0.9}; |D_small(f)| = ⌊f·|D_pool|⌋

THR_FRACTION = 0.20                               # math: |D_thr|/|D| = 0.20
TEST_FRACTION = 0.20                              # math: |D_test|/|D| = 0.20
ES_FRACTION = 0.15                                # math: |D_es|/|D_train| = 0.15
VAL_FRACTION_OF_POOL = 0.15                       # math: |D_val|/|D_small| = 0.15

DATA_ROOT = Path("data/physionet_challenge_2016") # math: —
ZIP_PATH  = Path("data/training.zip")             # math: —
DATA_URL  = ("https://physionet.org/files/"
             "challenge-2016/1.0.0/training.zip") # math: —

IN_COLAB = os.path.isdir("/content") and os.access("/content", os.W_OK)
# math: IN_COLAB = [isdir("/content")] ∧ [writable("/content")]

BASE_OUT = Path("/content/outputs") if IN_COLAB else Path("outputs")
# math: BASE_OUT = /content/outputs if IN_COLAB else outputs

BASE_OUT.mkdir(parents=True, exist_ok=True)       # math: —

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# math: DEVICE = cuda if available else cpu


def set_all_seeds(seed=SEED):
    """
    Fix all RNGs so runs are reproducible.

    math: seed → random,  seed → numpy.random,  seed → torch.manual,
          seed → torch.cuda.manual (if CUDA)
    """
    random.seed(seed)                                # math: RNG_py ← seed
    np.random.seed(seed)                             # math: RNG_np ← seed
    torch.manual_seed(seed)                          # math: RNG_torch ← seed
    if torch.cuda.is_available():                    # math: —
        torch.cuda.manual_seed_all(seed)             # math: RNG_cuda ← seed


set_all_seeds(SEED)                                  # math: apply seed

print("Device:", DEVICE,
      "| torch:", torch.__version__,
      "| librosa:", librosa.__version__,
      "| sklearn:", __import__("sklearn").__version__)  # math: —
print("Base out:", BASE_OUT)                             # math: —


# ============================================================================
# SECTION 2 — DATASET
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Downloads the PhysioNet 2016 zip (if not already on disk), loads every
# WAV + its label, applies four preprocessing steps per recording, and
# returns two arrays X ∈ R^{N×T} and y ∈ {0,1}^N.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Download progress:
#       percent = 100 · dl / L,      L = content-length,  dl = bytes so far
#
# 2. Chunk size:
#       chunk_size = 1024 · 1024 = 1,048,576 bytes (1 MiB)
#
# 3. Label remap:
#       -1 ↦ 0 (normal),   +1 ↦ 1 (abnormal)
#
# 4. De-mean:
#       s'(n) = s(n) − (1/T) · Σ_{k=0}^{T−1} s(k)
#
# 5. Pre-emphasis:
#       s''(n) = s'(n) − α · s'(n−1),     α ≈ 0.97
#
# 6. Peak normalisation:
#       s'''(n) = s''(n) / ( max_k |s''(k)| + ε ),     ε = 1e-8
#
# 7. Fixed length:
#       T = N_SAMPLES = 20000 samples = 10 s @ 2000 Hz
#
# 8. Zero-padding short signals:
#       if |s| < T:  s ← s ⊕ 0_{T − |s|}
#
# 9. Truncation:
#       if |s| > T:  s ← s[0:T]
#
# 10. Stacked shapes:
#       X ∈ R^{N×T},   y ∈ {0,1}^N
#
# VARIABLE INVENTORY (download_dataset)
# -------------------------------------
# data_root : Path
# zip_path  : Path
# r         : requests.Response
# total     : int   — L
# dl        : int   — bytes downloaded
# chunk     : bytes — 1 MiB slice
# f         : file  — local zip handle
# z         : zipfile.ZipFile
# wavs      : int   — |WAV|
# refs      : int   — |REFERENCE.csv|
#
# VARIABLE INVENTORY (read_labels)
# --------------------------------
# root   : str | Path
# labels : dict[str,int]  — D: name ↦ y
# rf     : Path
# f      : file
# row    : list[str]
# name   : str
# v      : int
#
# VARIABLE INVENTORY (load_dataset)
# ---------------------------------
# labels : dict
# sigs   : list[np.ndarray] → X ∈ R^{N×T}
# tgts   : list[int]        → y ∈ {0,1}^N
# wav    : Path
# name   : str
# s      : np.ndarray (T,) float32
# _      : discarded librosa sr
# ============================================================================

def download_dataset():
    data_root, zip_path = Path(DATA_ROOT), Path(ZIP_PATH)
    # math: data_root = PATH(DATA_ROOT);  zip_path = PATH(ZIP_PATH)

    data_root.mkdir(parents=True, exist_ok=True)     # math: —
    zip_path.parent.mkdir(parents=True, exist_ok=True)# math: —

    if list(data_root.rglob("*.wav")):                # math: |WAV in root| > 0 ?
        print("Dataset already present, skipping download")  # math: —
        return str(data_root)                         # math: —

    print("Downloading PhysioNet Challenge 2016...")  # math: —

    r = requests.get(DATA_URL, stream=True, allow_redirects=True,
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
    # math: r = HTTP_GET(DATA_URL) in streaming mode

    if r.status_code != 200:                          # math: status ≠ 200 ?
        raise RuntimeError(f"Download failed HTTP {r.status_code}")  # math: —

    total = int(r.headers.get("content-length", 0))
    # math: L = content-length (bytes),  L = 0 if absent
    dl = 0                                            # math: dl ← 0

    with open(zip_path, "wb") as f:                   # math: —
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            # math: chunk_size = 1024·1024 = 1,048,576 bytes
            if not chunk:                             # math: |chunk| = 0 ?
                continue                              # math: —
            f.write(chunk)                            # math: write(chunk)
            dl += len(chunk)                          # math: dl ← dl + |chunk|
            if total:                                 # math: L > 0 ?
                print(f"\r  {100*dl/total:6.2f}%", end="")
                # math: percent = 100·dl/L
    print()                                           # math: —

    if not zipfile.is_zipfile(zip_path):              # math: is_zipfile = False ?
        raise RuntimeError("Downloaded file is not a valid ZIP")  # math: —

    with zipfile.ZipFile(zip_path, "r") as z:         # math: —
        z.extractall(data_root)                       # math: —

    wavs = len(list(data_root.rglob("*.wav")))        # math: wavs = |WAV|
    refs = len(list(data_root.rglob("REFERENCE.csv")))# math: refs = |REFERENCE.csv|
    print("WAV:", wavs, "| REFERENCE:", refs)         # math: —

    if wavs == 0 or refs == 0:                        # math: wavs=0 ∨ refs=0 ?
        raise RuntimeError("Dataset is missing files after extraction")  # math: —

    return str(data_root)                             # math: —


def read_labels(root):
    labels = {}                                       # math: D: name ↦ y

    for rf in Path(root).rglob("REFERENCE.csv"):      # math: ∀ CSV
        with open(rf, "r", encoding="utf-8-sig") as f:# math: —
            for row in csv.reader(f):                 # math: —
                if len(row) < 2:                      # math: |row| < 2 ?
                    continue                          # math: —
                name = Path(row[0].strip()).stem      # math: name = stem(row[0])
                try:
                    v = int(float(row[1].strip()))    # math: v = int(float(row[1]))
                except ValueError:                    # math: —
                    continue                          # math: —
                if v == -1:                           # math: v = −1 ?
                    labels[name] = 0                  # math: −1 ↦ 0 (normal)
                elif v == 1:                          # math: v = +1 ?
                    labels[name] = 1                  # math: +1 ↦ 1 (abnormal)

    print("Labels:", len(labels),
          "| normal:", sum(v == 0 for v in labels.values()),
          "| abnormal:", sum(v == 1 for v in labels.values()))
    # math: N = |D|;  N_0 = |{y=0}|;  N_1 = |{y=1}|
    return labels                                     # math: —


def load_dataset(root):
    labels = read_labels(root)                        # math: D = READ_LABELS(root)
    sigs, tgts = [], []                               # math: X ← [];  y ← []

    for wav in sorted(Path(root).rglob("*.wav")):     # math: ∀ wav sorted
        name = wav.stem                               # math: name = stem(wav)
        if name not in labels:                        # math: name ∉ D ?
            continue                                  # math: —

        s, _ = librosa.load(wav, sr=SR, mono=True)
        # math: resample(f_native → SR = 2000 Hz)

        s = s - np.mean(s)
        # math: s'(n) = s(n) − (1/T)·Σ_{k=0}^{T−1} s(k)

        s = librosa.effects.preemphasis(s)
        # math: s''(n) = s'(n) − α·s'(n−1),  α ≈ 0.97

        s = s / (np.max(np.abs(s)) + 1e-8)
        # math: s'''(n) = s''(n) / (max_k |s''(k)| + ε),  ε = 1e-8

        s = s[:N_SAMPLES]                             # math: s ← s[0:T], T = 20000
        if len(s) < N_SAMPLES:                        # math: |s| < T ?
            s = np.pad(s, (0, N_SAMPLES - len(s)))    # math: s ← s ⊕ 0_{T−|s|}

        sigs.append(s.astype(np.float32))             # math: X ← X ∪ {s}
        tgts.append(labels[name])                     # math: y ← y ∪ {label}

    sigs = np.asarray(sigs, dtype=np.float32)         # math: X ∈ R^{N×T}
    tgts = np.asarray(tgts, dtype=np.int64)           # math: y ∈ {0,1}^N

    if len(sigs) == 0:                                # math: N = 0 ?
        raise RuntimeError("No labelled records found")  # math: —
    print("Recordings:", len(sigs))                   # math: —
    return sigs, tgts                                 # math: —


# ============================================================================
# SECTION 3 — FEATURES
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Converts each raw signal (1-D, length T) into one of two representations:
#   - Mel dB spectrogram for the CNNs → reshaped to a 3×160×160 image.
#   - AST mel patch grid for the transformer → 1×96×28.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Mel spectrogram (CNN path, 64 mels, f ∈ [20, 1000] Hz):
#       M(t, m) = Σ_f |STFT(s)(t, f)|² · B(f, m)
#
# 2. Decibel conversion:
#       dB(t, m) = 10 · log₁₀( M(t, m) / max M )
#
# 3. Time padding to common width:
#       T* = max_i T_i
#       if T_i < T*:  edge-replicate (T* − T_i) columns
#
# 4. Channel expansion:
#       M^{N×64×T*} → X^{N×1×64×T*} → X^{N×3×64×T*}   (repeat ×3)
#
# 5. Pool-wide z-score (CNN):
#       x̂ = (x − μ) / σ,    μ = mean(M_small),  σ = std(M_small) + 1e-8
#
# 6. Bilinear resize:
#       X^{N×3×64×T*} → X^{N×3×160×160}
#       each output pixel = weighted average of the 4 nearest inputs
#
# 7. AST analysis window:
#       win_len = 4·SR = 4·2000 = 8000 samples (4 s)
#
# 8. AST mel spectrogram (96 mels, f ∈ [25, 800] Hz):
#       A(t, m) = mel(w),   n_fft = 1024,  hop = 256
#
# 9. AST dB:
#       dB_A(t, m) = 10 · log₁₀( A(t, m) / max A )
#
# 10. AST frame forcing:
#       T_A < 28 → edge-pad to 28
#       T_A > 28 → crop to first 28
#
# 11. Per-sample z-score (AST):
#       Ā(t, m) = (A(t, m) − μ_A) / (σ_A + ε)
#       μ_A, σ_A = this spectrogram's own mean/std
#
# 12. AST output shape:
#       (N, 1, 96, 28)
#
# VARIABLE INVENTORY (_mel)
# -------------------------
# s : np.ndarray      — input 1-D signal
# m : np.ndarray (64, T_mel) — mel power spectrogram
#
# VARIABLE INVENTORY (make_features)
# ----------------------------------
# signals : np.ndarray (N,T)
# mels    : list[np.ndarray] — m_i ∈ R^{64×T_i}
# max_w   : int              — T*
# padded  : list[np.ndarray]
# a       : np.ndarray       — loop variable over mels
#
# VARIABLE INVENTORY (precompute_images)
# --------------------------------------
# mel : np.ndarray (N,64,T*)
# mu  : float
# sd  : float
# x   : torch.Tensor
#
# VARIABLE INVENTORY (make_ast_features)
# --------------------------------------
# signals : np.ndarray
# win_len : int
# out     : list[np.ndarray]
# s       : np.ndarray
# w       : np.ndarray
# m       : np.ndarray (96, T_A)
# ============================================================================

def _mel(s):
    m = librosa.feature.melspectrogram(
        y=s, sr=SR, n_fft=256, hop_length=64,
        n_mels=64, fmin=20, fmax=1000)
    # math: M(t,m) = Σ_f |STFT(s)(t,f)|²·B(f,m), 64 mels, f ∈ [20,1000] Hz
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)
    # math: dB(t,m) = 10·log₁₀(M(t,m)/max M)


def make_features(signals):
    if len(signals) == 0:                             # math: N = 0 ?
        return np.zeros((0, 64, 1), dtype=np.float32) # math: shape (0,64,1)
    mels = [_mel(s) for s in signals]                 # math: {m_i ∈ R^{64×T_i}}
    max_w = max(a.shape[1] for a in mels)             # math: T* = max_i T_i
    padded = [np.pad(a, ((0, 0), (0, max_w - a.shape[1])), mode="edge")
              if a.shape[1] < max_w else a for a in mels]
    # math: if T_i < T*: edge-replicate (T*−T_i) cols
    return np.asarray(padded, dtype=np.float32)       # math: M ∈ R^{N×64×T*}


def precompute_images(mel, mu, sd):
    x = torch.from_numpy(np.asarray(mel)[:, None]).float()
    # math: M^{N×64×T*} → X^{N×1×64×T*}
    x = x.repeat(1, 3, 1, 1)                          # math: X ↦ X ⊗ 1₃
    x = (x - mu) / sd                                 # math: x̂ = (x−μ)/σ
    return F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE),
                         mode="bilinear", align_corners=False)
    # math: bilinear resize → R^{N×3×160×160}


def make_ast_features(signals):
    if len(signals) == 0:                             # math: N = 0 ?
        return np.zeros((0, 1, 96, 28), dtype=np.float32)  # math: shape (0,1,96,28)
    win_len = 4 * SR                                  # math: win_len = 4·2000 = 8000
    out = []                                          # math: out ← []
    for s in signals:                                 # math: ∀ s
        w = s[:win_len]                               # math: w = s[0 : 4·SR]
        m = librosa.feature.melspectrogram(
            y=w, sr=SR, n_fft=1024, hop_length=256,
            n_mels=96, fmin=25, fmax=800)
        # math: A(t,m) = mel(w), 96 mels, f ∈ [25,800] Hz
        m = librosa.power_to_db(m, ref=np.max)        # math: dB_A = 10·log₁₀(A/max A)
        if m.shape[1] < 28:                           # math: T_A < 28 ?
            m = np.pad(m, ((0, 0), (0, 28 - m.shape[1])), mode="edge")
            # math: pad edge to 28
        elif m.shape[1] > 28:                         # math: T_A > 28 ?
            m = m[:, :28]                             # math: crop to 28
        m = (m - m.mean()) / (m.std() + 1e-8)
        # math: Ā = (A − μ_A)/(σ_A + ε)
        out.append(m.astype(np.float32))              # math: out ← out ∪ {m}
    return np.stack(out)[:, None, :, :].astype(np.float32)
    # math: A ∈ R^{N×1×96×28}


# ============================================================================
# SECTION 4 — VAE GENERATOR
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Trains a VAE on the *small* real data (one VAE per class), then samples
# synthetic signals from it. Synthetic signals get mixed into D_small.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Encoder posterior:
#       q_φ(z|x) = N( z ; μ_φ(x), diag σ²_φ(x) )
#
# 2. Encoder network:
#       h₁ = xW₁ᵀ + b₁,   a₁ = ReLU(h₁),  dropout
#       h₂ = a₁W₂ᵀ + b₂,  a₂ = ReLU(h₂),  dropout
#       μ_φ(x)      = a₂W_μ + b_μ
#       log σ²_φ(x) = a₂W_{logσ²} + b_{logσ²}
#
# 3. Reparameterisation:
#       z = μ_φ(x) + σ_φ(x) ⊙ ε,   ε ∼ N(0, I)
#       σ = exp(½·log σ²)
#       gradients: ∂z/∂μ = 1,   ∂z/∂σ = ε
#
# 4. Decoder network:
#       g₁ = zU₁ᵀ+c₁,  b₁ = ReLU(g₁),  dropout
#       g₂ = b₁U₂ᵀ+c₂, b₂ = ReLU(g₂),  dropout
#       g₃ = b₂U₃ᵀ+c₃
#       x̂ = tanh(g₃)   ∈ [−1, 1]
#
# 5. KL divergence (closed form):
#       KL(N(μ,σ²) ‖ N(0,I)) = −½ Σ_{j=1}^{d_z} (1 + log σ²_j − μ²_j − σ²_j)
#
# 6. Full VAE loss:
#       L = E[‖x − x̂‖²] + β · KL,   β = 0.001
#
# 7. LR schedule:
#       η ← η·0.5 if val loss plateaus for 5 epochs
#
# 8. Early stopping:
#       if vloss < best_val − 1e-4: best_val=vloss; bad=0
#       else: bad += 1; if bad ≥ 10: stop
#
# 9. Aggregated posterior:
#       μ̄ = (1/N_src)·Σ_i μ_φ(x_i)
#       σ̄ = max( (1/N_src)·Σ_i σ_φ(x_i), 1e-3 )
#
# 10. New sample:
#       z_new = μ̄ + σ̄ ⊙ ε,     x_new = decoder_θ(z_new)
#
# 11. Shape contract:
#       x ∈ R^{D_in} (D_in = 20000), z ∈ R^{d_z} (d_z = 64)
#
# VARIABLE INVENTORY (VAE)
# ------------------------
# self.n_in        : int — D_in
# self.latent_dim  : int — d_z
# self.encoder     : nn.Sequential — 2-layer MLP
# self.mean        : nn.Linear — μ_φ head
# self.logvar      : nn.Linear — log σ²_φ head
# self.decoder     : nn.Sequential — 2-layer MLP + Tanh
#
# VARIABLE INVENTORY (train_generator)
# ------------------------------------
# x           : np.ndarray        — training signals
# x_val       : np.ndarray|None   — validation signals
# gen_type    : str               — label
# loader      : DataLoader        — batches {(x_b)}
# has_val     : bool
# xv          : torch.Tensor|None
# model       : VAE
# opt         : Adam
# sched       : ReduceLROnPlateau
# best_state  : dict|None
# best_val    : float
# bad         : int
# ep          : int
# running     : float
# xb          : torch.Tensor (B,D_in)
# r           : torch.Tensor      — x̂
# mu          : torch.Tensor      — μ_φ(x)
# lv          : torch.Tensor      — log σ²_φ(x)
# kl          : torch.Tensor      — −½·mean(1+lv−μ²−exp(lv))
# loss        : torch.Tensor      — mean((r−xb)²) + 0.001·kl
# vloss       : float
#
# VARIABLE INVENTORY (generate_data)
# ----------------------------------
# generator  : VAE
# source     : np.ndarray
# n          : int
# out        : list[np.ndarray]
# src        : torch.Tensor
# mu, lv     : torch.Tensor (N_src, d_z)
# sigma      : torch.Tensor (N_src, d_z)
# mu_mean    : torch.Tensor (d_z,)
# sigma_mean : torch.Tensor (d_z,)
# z          : torch.Tensor (d_z,)
# x_hat      : torch.Tensor (1, T)
# ============================================================================

class VAE(nn.Module):
    def __init__(self, n_in, latent=AE_LATENT_DIM, dropout=AE_DROPOUT):
        super().__init__()                            # math: —
        self.n_in = n_in                              # math: D_in = n_in = 20000
        self.latent_dim = latent                      # math: d_z = 64

        self.encoder = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout))
        # math: h₁ = xW₁ᵀ+b₁, a₁ = ReLU(h₁), dropout,
        #       h₂ = a₁W₂ᵀ+b₂, a₂ = ReLU(h₂), dropout

        self.mean   = nn.Linear(256, latent)          # math: μ_φ(x) = a₂W_μ + b_μ
        self.logvar = nn.Linear(256, latent)          # math: log σ²_φ(x) = a₂W_{logσ²} + b_{logσ²}

        self.decoder = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256),    nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_in),   nn.Tanh())
        # math: g₁=zU₁ᵀ+c₁, b₁=ReLU(g₁), g₂=b₁U₂ᵀ+c₂, b₂=ReLU(g₂),
        #       g₃=b₂U₃ᵀ+c₃, x̂ = tanh(g₃)

    def encode(self, x):
        h = self.encoder(x)                           # math: h = Encoder(x)
        return self.mean(h), self.logvar(h)           # math: (μ_φ(x), log σ²_φ(x)) ∈ R^{d_z}×R^{d_z}

    def reparameterize(self, mu, lv):
        return mu + torch.randn_like(lv) * torch.exp(0.5 * lv)
        # math: z = μ + σ⊙ε,  σ = exp(½·lv),  ε ∼ N(0,I)
        # math: ∂z/∂μ = 1,  ∂z/∂σ = ε

    def decode(self, z):
        return self.decoder(z)                        # math: x̂ = p_θ(x | z)

    def forward(self, x):
        mu, lv = self.encode(x)                       # math: (μ, lv) = Encode(x)
        z = self.reparameterize(mu, lv)               # math: z = μ + σ⊙ε
        return self.decode(z), mu, lv                 # math: (x̂, μ, lv)


def train_generator(x, x_val=None, gen_type="vae"):
    set_all_seeds(SEED)                               # math: seed all RNGs
    if len(x) == 0:                                   # math: N = 0 ?
        raise ValueError(f"train_generator: empty x for {gen_type}")  # math: —

    loader = DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32)),
                        batch_size=AE_BATCH_SIZE, shuffle=True)
    # math: batches {(x_b)},  |x_b| = 32

    has_val = x_val is not None and len(x_val) > 0   # math: has_val = (x_val ≠ ∅)
    xv = torch.tensor(x_val, dtype=torch.float32).to(DEVICE) if has_val else None
    # math: x_v on DEVICE (if any)

    model = VAE(x.shape[1]).to(DEVICE)                # math: D_in = T = 20000
    opt = torch.optim.Adam(model.parameters(), lr=1e-3,
                           weight_decay=AE_WEIGHT_DECAY)
    # math: θ ← θ − η·Adam(∇_θL),  η = 1e-3,  λ = 1e-4

    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5)
    # math: η ← η·0.5 if val plateaus 5 epochs

    best_state, best_val, bad = None, float("inf"), 0 # math: best ← (∅, +∞, 0)
    model.train()                                     # math: dropout ON

    for ep in range(AE_EPOCHS):                       # math: ep = 1..60
        running = 0.0                                 # math: running ← 0
        for (xb,) in loader:                          # math: ∀ x_b
            xb = xb.to(DEVICE)                        # math: x_b → DEVICE
            opt.zero_grad()                           # math: ∇_θ ← 0
            r, mu, lv = model(xb)                     # math: (x̂, μ, lv) = forward(x_b)
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            # math: KL = −½·mean(1 + lv − μ² − exp(lv))
            loss = torch.mean((r - xb) ** 2) + 0.001 * kl
            # math: L = mean((x̂ − x_b)²) + 0.001·KL
            loss.backward()                           # math: ∇_θL, ∇_φL
            opt.step()                                # math: θ ← θ − η·∇_θL
            running += loss.item()                    # math: running ← running + L

        if has_val:                                   # math: has_val ?
            model.eval()                              # math: dropout OFF
            with torch.no_grad():                     # math: —
                r, mu, lv = model(xv)                 # math: forward(x_v)
                kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
                # math: KL_val = −½·E[1 + lv − μ² − exp(lv)]
                vloss = (torch.mean((r - xv) ** 2) + 0.001 * kl).item()
                # math: L_val = E[‖x_v−x̂_v‖²] + β·KL_val
            model.train()                             # math: dropout ON
            sched.step(vloss)                         # math: η ← η·0.5 if plateau
            if vloss < best_val - 1e-4:               # math: L_val < best − 1e-4 ?
                best_val = vloss                      # math: best ← L_val
                bad = 0                               # math: bad ← 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                # math: θ* ← θ,  φ* ← φ
            else:
                bad += 1                              # math: bad ← bad + 1
                if bad >= AE_PATIENCE:                # math: bad ≥ 10 ?
                    print(f"  {gen_type}: early stop at epoch {ep+1}")  # math: —
                    break                             # math: —

        if (ep + 1) % 10 == 0:                        # math: (ep+1) mod 10 = 0 ?
            print(f"  {gen_type} ep {ep+1} loss={running/len(loader):.4f}"
                  + (f" val={best_val:.4f}" if has_val else ""))
            # math: mean_loss = running / |batches|

    if best_state is not None:                        # math: best_state ≠ ∅ ?
        model.load_state_dict(best_state)             # math: θ ← θ*,  φ ← φ*
    return model                                      # math: —


def generate_data(generator, source, n):
    if n <= 0:                                        # math: n ≤ 0 ?
        return np.zeros((0, N_SAMPLES), dtype=np.float32)  # math: shape (0,T)
    generator.eval()                                  # math: dropout OFF
    out = []                                          # math: out ← []
    with torch.no_grad():                             # math: —
        src = torch.tensor(source, dtype=torch.float32).to(DEVICE)
        # math: x_src on DEVICE
        mu, lv = generator.encode(src)                # math: (μ_i, lv_i) per sample
        sigma = torch.exp(0.5 * lv)                   # math: σ_i = exp(½·lv_i)
        mu_mean = mu.mean(0)                          # math: μ̄ = mean_i(μ_i)
        sigma_mean = torch.clamp(sigma.mean(0), min=1e-3)
        # math: σ̄ = max(mean_i(σ_i), 1e-3)
        for _ in range(n):                            # math: n iterations
            z = mu_mean + sigma_mean * torch.randn_like(mu_mean)
            # math: z_new = μ̄ + σ̄⊙ε
            x_hat = generator.decode(z.unsqueeze(0))  # math: x_new = decoder_θ(z_new)
            out.append(x_hat.cpu().numpy()[0])        # math: out ← out ∪ {x_new}
    return np.asarray(out, dtype=np.float32)          # math: S ∈ R^{n×T}


# ============================================================================
# SECTION 5 — CLASSIFIERS
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Defines three classifier architectures and the training loop they share.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Channel attention (Squeeze-and-Excitation):
#       GAP(x):  s_c = (1/(HW))·Σ_{h,w} x_{c,h,w}
#       a        = σ(W₂ · ReLU(W₁ · s)),   W₁∈R^{(C/r)×C},  W₂∈R^{C×(C/r)}
#       x'       = x ⊙ a
#
# 2. GoogLeNet backbone:
#       f = F_backbone(x) ∈ R^{B×1024×h×w}
#       logits = Dropout(GAP( f ⊙ a(f) ))·W_fcᵀ + b_fc ∈ R^{B×2}
#
# 3. AST patchification:
#       n_patches = (96/16)·(28/4) = 6·7 = 42
#       (B,1,96,28) → (B,1,6,7,16,4) → (B,42,64)
#
# 4. AST patch embedding:
#       t_p = W_p·flat(patch_p) + b_p ∈ R^{d},   d = 192
#
# 5. AST sequence construction:
#       seq = [CLS; t_1; …; t_42] + E_pos ∈ R^{B×43×192}
#
# 6. AST transformer:
#       h = TransformerEncoder(seq; L=6, h=3, mlp_dim=384)
#
# 7. AST classification:
#       logits = LayerNorm(h[:,0])·W_headᵀ + b_head ∈ R^{B×2}
#
# 8. Probability extraction:
#       p(x) = softmax(f_θ(x))_1 = e^{z_1}/(e^{z_0} + e^{z_1})
#
# 9. Inverse-frequency class weights:
#       w_c = N / (2·N_c),   N = N_0 + N_1
#       guarantee: Σ_c w_c·N_c/N = 1
#
# 10. Weighted cross-entropy:
#       L_CE(θ) = −(1/N)·Σ_i w_{y_i}·log softmax(f_θ(x_i))_{y_i}
#
# 11. LR schedule / early stopping (same pattern as VAE):
#       η ← η·0.5 if AUROC plateaus
#       if AUROC > best + 1e-4: reset bad; else bad += 1; bad ≥ patience → stop
#
# VARIABLE INVENTORY (ChannelAttention)
# -------------------------------------
# channels, reduction : int
# hidden              : int — max(1, C//r) = 64
# self.fc             : nn.Sequential
# forward:
#   b,c  : int — B, C
#   w    : torch.Tensor (B,C,1,1) — gate a
#
# VARIABLE INVENTORY (GoogLeNetWithAttention)
# -------------------------------------------
# num_classes, dropout : int / float
# b                    : nn.Module
# self.features        : nn.Sequential
# self.attn            : ChannelAttention(1024)
# self.avgpool         : AdaptiveAvgPool2d((1,1))
# self.dropout         : nn.Dropout(0.4)
# self.fc              : nn.Linear(1024,2)
#
# VARIABLE INVENTORY (AST)
# ------------------------
# n_classes, n_mels, n_frames : int
# patch_h, patch_w            : int
# dim, depth, n_heads         : int
# mlp_dim, dropout            : int / float
# n_patches                   : int — 42
# self.patch_embed            : nn.Linear(64, 192)
# self.cls_token              : nn.Parameter (1,1,192)
# self.pos_embed              : nn.Parameter (1,43,192)
# encoder_layer               : TransformerEncoderLayer
# self.transformer            : TransformerEncoder
# self.norm                   : LayerNorm(192)
# self.head                   : nn.Linear(192,2)
# forward:
#   B   : int — x.shape[0]
#   cls : torch.Tensor (B,1,192)
#
# VARIABLE INVENTORY (create_model)
# ---------------------------------
# name : str
# m    : nn.Module
#
# VARIABLE INVENTORY (_probs)
# ---------------------------
# model : nn.Module
# img   : torch.Tensor
#
# VARIABLE INVENTORY (_safe_class_weights)
# ----------------------------------------
# y      : np.ndarray
# counts : np.ndarray (2,)
#
# VARIABLE INVENTORY (train_classifier)
# -------------------------------------
# name          : str
# img_train     : torch.Tensor
# y_train       : np.ndarray
# img_val, y_val: optional
# class_weights : list[float] | None
# epochs, lr, bs, patience : int/float
# loader        : DataLoader
# model         : nn.Module
# opt           : Adam
# sched         : ReduceLROnPlateau
# cw            : torch.Tensor | None
# crit          : nn.CrossEntropyLoss
# best_state    : dict | None
# best_score    : float — −inf
# bad           : int
# use_es        : bool
# ep            : int
# xb, yb        : torch.Tensor
# loss          : torch.Tensor
# vp            : np.ndarray
# score         : float
#
# VARIABLE INVENTORY (predict_probs)
# ----------------------------------
# model, features  : model / np.ndarray
# mu, sd, is_ast   : optional / bool
# x                : torch.Tensor
# ============================================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()                            # math: —
        hidden = max(1, channels // reduction)        # math: hidden = max(1, C/r) = 64
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid())
        # math: a = σ(W₂·ReLU(W₁·s)),  W₁∈R^{(C/r)×C}, W₂∈R^{C×(C/r)}

    def forward(self, x):
        b, c, _, _ = x.size()                         # math: (b,c,H,W) ← x.shape
        w = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        # math: s_c = (1/(HW))·Σ_{h,w} x_{c,h,w};  a = fc(s) ∈ (0,1)^C
        return x * w                                  # math: x' = x ⊙ a


class GoogLeNetWithAttention(nn.Module):
    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()                            # math: —
        b = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,
                             aux_logits=True)         # math: —
        self.features = nn.Sequential(
            b.conv1, b.maxpool1, b.conv2, b.conv3, b.maxpool2,
            b.inception3a, b.inception3b, b.maxpool3,
            b.inception4a, b.inception4b, b.inception4c,
            b.inception4d, b.inception4e, b.maxpool4,
            b.inception5a, b.inception5b)
        # math: f = F_backbone(x) ∈ R^{B×1024×h×w}
        self.attn    = ChannelAttention(1024)         # math: C = 1024
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))   # math: R^{B×1024×h×w} → R^{B×1024×1×1}
        self.dropout = nn.Dropout(dropout)            # math: ρ = 0.4
        self.fc      = nn.Linear(1024, num_classes)   # math: logits = z·W_fcᵀ + b_fc ∈ R^{B×2}

    def forward(self, x):
        x = self.features(x)                          # math: f = F_backbone(x)
        x = self.attn(x)                              # math: f' = f ⊙ a(f)
        x = self.avgpool(x)                           # math: f'' = GAP(f')
        return self.fc(self.dropout(torch.flatten(x, 1)))
        # math: logits = Dropout(f''_flat)·W_fcᵀ + b_fc


class AST(nn.Module):
    def __init__(self, n_classes=2, n_mels=96, n_frames=28,
                 patch_h=16, patch_w=4, dim=AST_DIM, depth=AST_DEPTH,
                 n_heads=AST_HEADS, mlp_dim=AST_MLP_DIM, dropout=AST_DROPOUT):
        super().__init__()                            # math: —
        assert n_mels % patch_h == 0                  # math: 96 mod 16 = 0
        assert n_frames % patch_w == 0                # math: 28 mod 4 = 0
        self.patch_h, self.patch_w = patch_h, patch_w # math: —
        n_patches = (n_mels // patch_h) * (n_frames // patch_w)
        # math: n_patches = (96/16)·(28/4) = 6·7 = 42
        self.n_patches = n_patches                    # math: n_patches = 42
        self.patch_embed = nn.Linear(patch_h * patch_w, dim)
        # math: W_p ∈ R^{d×(patch_h·patch_w)},  t_p = W_p·flat(patch_p)+b_p
        self.cls_token   = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        # math: [CLS] ∈ R^{1×1×d}, init randn·0.02
        self.pos_embed   = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        # math: E_pos ∈ R^{1×43×d}, init randn·0.02
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        # math: d=192, h=3, head_dim=d/h=64, FFN=384, dropout=0.1, GELU, pre-LN
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        # math: h = TransformerEncoder(seq; L=6 layers)
        self.norm = nn.LayerNorm(dim)                 # math: LN(x)=γ·(x−μ)/σ + β
        self.head = nn.Linear(dim, n_classes)         # math: logits = h_[CLS]·W_headᵀ + b_head

    def forward(self, x):
        B = x.shape[0]                                # math: B = x.shape[0]
        x = x.unfold(2, self.patch_h, self.patch_h) \
             .unfold(3, self.patch_w, self.patch_w)
        # math: (B,1,96,28) → (B,1,6,28,16) → (B,1,6,7,16,4)
        x = x.contiguous().view(B, 1, self.n_patches,
                                self.patch_h * self.patch_w).squeeze(1)
        # math: (B,1,6,7,16,4) → (B,1,42,64) → (B,42,64)
        x = self.patch_embed(x)                       # math: t_p = W_p·flat(patch_p)+b_p
        cls = self.cls_token.expand(B, -1, -1)        # math: [CLS]_B = cls_token.expand(B,1,d)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        # math: seq = [CLS; t_1;…;t_42] + E_pos ∈ R^{B×43×192}
        x = self.transformer(x)                       # math: h = Transformer(seq)
        x = self.norm(x[:, 0])                        # math: h_[CLS] = LN(h[:,0]) ∈ R^{B×192}
        return self.head(x)                           # math: logits = h_[CLS]·W_headᵀ + b_head


def create_model(name):
    if name == "GoogLeNet":                           # math: name = "GoogLeNet" ?
        m = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,
                             aux_logits=True)          # math: —
        m.fc = nn.Linear(m.fc.in_features, 2)         # math: fc: R^{1024} → R^{2}
        m.aux_logits = False                          # math: —
    elif name == "AttentionCNN":                      # math: name = "AttentionCNN" ?
        m = GoogLeNetWithAttention(2)                 # math: —
    elif name == "AST":                               # math: name = "AST" ?
        m = AST(2)                                    # math: —
    else:
        raise ValueError(name)                        # math: —
    return m.to(DEVICE)                               # math: —


def _probs(model, img):
    model.eval()                                      # math: dropout OFF
    with torch.inference_mode():                      # math: —
        return torch.softmax(model(img.to(DEVICE)), dim=1)[:, 1].cpu().numpy()
        # math: p(x) = softmax(f_θ(x))_1 = e^{z_1}/(e^{z_0}+e^{z_1})


def _safe_class_weights(y):
    counts = np.bincount(y, minlength=2).astype(np.float32)
    # math: N_c = |{i : y_i = c}|, c ∈ {0,1}
    if counts[0] == 0 or counts[1] == 0:              # math: N_0=0 ∨ N_1=0 ?
        return [1.0, 1.0]                             # math: w_0 = w_1 = 1
    counts = np.maximum(counts, 1.0)                  # math: N_c ← max(N_c, 1)
    return (counts.sum() / (2.0 * counts)).tolist()   # math: w_c = N/(2·N_c)


def train_classifier(name, img_train, y_train, img_val=None, y_val=None,
                     class_weights=None):
    set_all_seeds(SEED)                               # math: seed all RNGs
    if len(img_train) == 0:                           # math: N_train = 0 ?
        raise ValueError(f"train_classifier: empty img_train for {name}")  # math: —

    if name == "AST":                                 # math: name = "AST" ?
        epochs, lr, bs, patience = AST_EPOCHS, AST_LR, AST_BATCH_SIZE, AST_PATIENCE
        # math: E=20, η=2e-4, B=32, p=10
    else:
        epochs, bs, patience = CLASSIFIER_EPOCHS, CLASSIFIER_BATCH_SIZE, CLASSIFIER_PATIENCE
        # math: E=40, B=32, p=10
        lr = 1e-3 if name == "AttentionCNN" else 1e-4
        # math: η = 1e-3 (AttentionCNN) | 1e-4 (GoogLeNet)

    loader = DataLoader(TensorDataset(img_train, torch.tensor(y_train)),
                        batch_size=bs, shuffle=True)
    # math: batches {(x_b, y_b)},  |x_b| = bs
    model = create_model(name)                        # math: —
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    # math: θ ← θ − η·Adam(∇_θL)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=5)
    # math: η ← η·0.5 if AUROC plateaus 5 epochs
    cw = (torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
          if class_weights is not None else None)
    # math: cw = w_c ∈ R^2 on DEVICE
    crit = nn.CrossEntropyLoss(weight=cw)
    # math: L_CE(θ) = −(1/N)·Σ_i w_{y_i}·log softmax(f_θ(x_i))_{y_i}
    best_state, best_score, bad = None, -float("inf"), 0
    # math: best ← (∅, −∞, 0)
    use_es = img_val is not None and y_val is not None  # math: use_es = (img_val≠∅ ∧ y_val≠∅)
    model.train()                                     # math: dropout ON

    for ep in range(epochs):                          # math: ep = 1..E
        for xb, yb in loader:                         # math: ∀ (x_b, y_b)
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)     # math: → DEVICE
            opt.zero_grad()                           # math: ∇_θ ← 0
            loss = crit(model(xb), yb)                # math: L = L_CE(f_θ(x_b), y_b)
            loss.backward()                           # math: ∇_θL_CE
            opt.step()                                # math: θ ← θ − η·∇_θL_CE

        if use_es:                                    # math: use_es ?
            vp = _probs(model, img_val)               # math: p_v = softmax(f_θ(x_v))[:,1]
            try:
                score = roc_auc_score(y_val, vp)      # math: AUROC = P(p(x⁺) > p(x⁻))
            except ValueError:
                score = 0.5                           # math: fallback 0.5
            sched.step(score)                         # math: η ← η·0.5 if plateau
            if score > best_score + 1e-4:             # math: AUROC > best + 1e-4 ?
                best_score = score                    # math: best ← AUROC
                bad = 0                               # math: bad ← 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                # math: θ* ← θ
            else:
                bad += 1                              # math: bad ← bad + 1
                if bad >= patience:                   # math: bad ≥ p ?
                    print(f"    {name}: early stop at epoch {ep+1} "
                          f"(val AUC={best_score:.4f})")  # math: —
                    break                             # math: —

    if best_state is not None:                        # math: best_state ≠ ∅ ?
        model.load_state_dict(best_state)             # math: θ ← θ*
    return model                                      # math: —


def predict_probs(model, features, mu=None, sd=None, is_ast=False):
    if is_ast:                                        # math: is_ast ?
        x = torch.from_numpy(np.asarray(features)).float()
        # math: x ∈ R^{B×1×96×28}
    else:
        x = precompute_images(features, mu, sd)       # math: x ∈ R^{B×3×160×160}
    return _probs(model, x)                           # math: p(x) = softmax(f_θ(x))[:,1]


# ============================================================================
# SECTION 6 — METRICS AND THRESHOLD SELECTION
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Picks a decision threshold t* on D_thr (not the test set), then computes
# all metrics on D_test at that fixed t*.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Decision rule:
#       ŷ_i = 1[ p_i ≥ t ]
#
# 2. Threshold grid:
#       T_grid = linspace(0.01, 0.99, 197) = {0.01, 0.015, …, 0.99}
#
# 3. Balanced-accuracy objective:
#       B(t) = ½ ( TPR(t) + TNR(t) )
#       TPR(t) = TP/(TP+FN),   TNR(t) = TN/(TN+FP)
#
# 4. Threshold selection:
#       t* = argmax_{t ∈ T_grid} B(t)
#
# 5. Confusion counts at t*:
#       TN = |{ŷ=0 ∧ y=0}|, FP = |{ŷ=1 ∧ y=0}|
#       FN = |{ŷ=0 ∧ y=1}|, TP = |{ŷ=1 ∧ y=1}|
#
# 6. Metrics at t*:
#       Accuracy        = (TP+TN)/(TP+TN+FP+FN)
#       Balanced acc    = ½(TPR+TNR)
#       Precision       = TP/(TP+FP)
#       Recall (TPR)    = TP/(TP+FN)
#       Specificity     = TN/(TN+FP)
#       F1              = 2PR/(P+R)
#       F2              = 5PR/(4P+R)
#       MCC             = (TP·TN−FP·FN)/√((TP+FP)(TP+FN)(TN+FP)(TN+FN))
#       Kappa           = (p_o − p_e)/(1 − p_e)
#       AUROC           = ∫ TPR d(FPR) = P(p(x⁺) > p(x⁻))
#       PR-AUC          = ∫ P d(R)
#       Brier           = (1/N)Σ(p_i − y_i)²
#       NLL             = −(1/N)Σ[ y log p + (1−y) log(1−p) ]
#
# VARIABLE INVENTORY (pick_threshold)
# -----------------------------------
# probs  : np.ndarray
# y      : np.ndarray
# grid   : np.ndarray (197,)
# scores : list[float]
# i      : int
#
# VARIABLE INVENTORY (metrics_at_threshold)
# -----------------------------------------
# probs       : np.ndarray
# y           : np.ndarray
# t           : float
# pred        : np.ndarray
# tn,fp,fn,tp : int
# spec        : float
# return      : dict
# ============================================================================

def pick_threshold(probs, y):
    grid = np.linspace(0.01, 0.99, 197)               # math: T_grid = {0.01,0.015,…,0.99}
    scores = [balanced_accuracy_score(y, probs >= t) for t in grid]
    # math: B(t) = ½(TPR(t)+TNR(t))
    i = int(np.argmax(scores))                        # math: i* = argmax_i B(grid[i])
    return float(grid[i]), float(scores[i])           # math: (t*, B(t*))


def metrics_at_threshold(probs, y, t):
    pred = (probs >= t).astype(int)                   # math: ŷ_i = 1[p_i ≥ t]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # math: (TN,FP,FN,TP) row-major
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0   # math: Spec = TN/(TN+FP)
    return {
        "threshold":         t,                       # math: t
        "accuracy":          accuracy_score(y, pred),
        # math: Acc = (TP+TN)/(TP+TN+FP+FN)
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        # math: BA = ½(TPR+TNR)
        "precision":         precision_score(y, pred, zero_division=0),
        # math: Prec = TP/(TP+FP)
        "recall":            recall_score(y, pred, zero_division=0),
        # math: Rec = TP/(TP+FN)
        "specificity":       spec,                    # math: Spec = TN/(TN+FP)
        "f1":                f1_score(y, pred, zero_division=0),
        # math: F1 = 2PR/(P+R)
        "f2":                fbeta_score(y, pred, beta=2, zero_division=0),
        # math: F2 = 5PR/(4P+R)
        "mcc":               matthews_corrcoef(y, pred),
        # math: MCC = (TP·TN−FP·FN)/√((TP+FP)(TP+FN)(TN+FP)(TN+FN))
        "kappa":             cohen_kappa_score(y, pred),
        # math: κ = (p_o−p_e)/(1−p_e)
        "auroc":             roc_auc_score(y, probs),
        # math: AUROC = ∫TPR d(FPR)
        "pr_auc":            average_precision_score(y, probs),
        # math: PR-AUC = ∫P d(R)
        "brier":             brier_score_loss(y, probs),
        # math: Brier = (1/N)Σ(p_i−y_i)²
        "nll":               log_loss(y, np.clip(probs, 1e-9, 1 - 1e-9)),
        # math: NLL = −(1/N)Σ[y log p + (1−y)log(1−p)]
    }


# ============================================================================
# SECTION 7 — FIGURE PLOTTING (bars_overall_*)
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Builds the bars_overall_* figures: one panel per classifier, one bar per
# (fraction, regime).
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Bar x-position within a group:
#       bar_pos(k, i) = x_k + (i − 1)·w
#       x_k = k,  k = 0..8,  i ∈ {0,1,2},  w = 0.27
#       → i=0: x_k − w (red) | i=1: x_k (green) | i=2: x_k + w (blue)
#
# 2. Tick positions:
#       tick_k = x_k = k
#
# 3. Bar height:
#       h(k, i, met) = mean over runs of met(fraction_k, regime_i)
#
# 4. Y-axis clamp:
#       0 ≤ y ≤ 1.05
#
# 5. Subplot grid:
#       n_rows = 1,  n_cols = |M| = 3
#       figsize = (5.5·|M|, 4.2) = (16.5, 4.2) inches
#
# 6. Export:
#       PNG at dpi = 300,  PDF vector,  bbox = "tight"
#
# 7. Metric selection:
#       metrics_list = {balanced_accuracy, auroc, f1, mcc}
#
# VARIABLE INVENTORY
# ------------------
# CASE_COLORS  : dict[str,str]
# CASE_LABELS  : dict[str,str]
# plt.rcParams : dict
# save_fig:
#   fig, out_dir, name
# plot_bars_overall:
#   headline_df : pd.DataFrame
#   fig_dir     : Path|str
#   metrics_list: list[str]
#   models_list : list[str]
#   metric      : str
#   fig, axes   : Figure, list[Axes]
#   ax, mn      : Axes, str
#   sub         : pd.DataFrame
#   x           : np.ndarray
#   w           : float — 0.27
#   i, case     : int, str
#   vals        : list[float]
# ============================================================================

CASE_COLORS = {"small_measured":  "#d62728",          # math: —
               "small_augmented": "#2ca02c",          # math: —
               "large_measured":  "#1f77b4"}          # math: —

CASE_LABELS = {"small_measured":  "Small (measured)", # math: —
               "small_augmented": "Small + VAE",      # math: —
               "large_measured":  "Large (measured)"} # math: —

plt.rcParams.update({"font.size": 10,                 # math: —
                     "axes.titlesize": 11,            # math: —
                     "axes.grid": True,               # math: —
                     "grid.alpha": 0.3,               # math: α_grid = 0.3
                     "savefig.dpi": 300,              # math: dpi = 300
                     "savefig.bbox": "tight"})        # math: bbox = tight


def save_fig(fig, out_dir, name):
    fig.savefig(Path(out_dir) / f"{name}.png")        # math: raster dpi=300
    fig.savefig(Path(out_dir) / f"{name}.pdf")        # math: vector


def plot_bars_overall(headline_df, fig_dir):
    metrics_list = ["balanced_accuracy", "auroc", "f1", "mcc"]
    # math: metrics_list = {BA, AUROC, F1, MCC}, |·| = 4
    models_list  = list(headline_df["model"].unique())# math: |M| = 3

    for metric in metrics_list:                       # math: ∀ met ∈ metrics_list
        fig, axes = plt.subplots(1, len(models_list),
                                 figsize=(5.5 * len(models_list), 4.2),
                                 sharey=True)
        # math: n_rows=1, n_cols=|M|=3, figsize=(16.5, 4.2), sharey=True
        if len(models_list) == 1:                     # math: |M|=1 ?
            axes = [axes]                             # math: —
        for ax, mn in zip(axes, models_list):         # math: ∀ (ax, model)
            sub = headline_df[headline_df["model"] == mn]  # math: filter by model
            x = np.arange(len(SMALL_FRACTIONS))       # math: x_k = k, k=0..8
            w = 0.27                                  # math: w = 0.27
            for i, case in enumerate(["small_measured",
                                      "small_augmented",
                                      "large_measured"]):
                # math: i ∈ {0,1,2} indexing regimes
                vals = [sub[(sub["fraction"] == f) &
                            (sub["case"] == case)][metric].mean()
                        for f in SMALL_FRACTIONS]
                # math: h(k) = mean over runs of met(fraction_k, regime_i)
                ax.bar(x + (i - 1) * w, vals, w,
                       color=CASE_COLORS[case], label=CASE_LABELS[case])
                # math: bar_pos = x_k + (i−1)·w,  height = vals[k],  width = w
            ax.set_xticks(x)                          # math: tick_k = k
            ax.set_xticklabels([f"{f:.1f}" for f in SMALL_FRACTIONS])  # math: —
            ax.set_ylim(0, 1.05)                      # math: 0 ≤ y ≤ 1.05
            ax.set_title(mn)                          # math: —
            ax.set_xlabel("Small-data fraction f")    # math: —
            ax.set_ylabel(metric)                     # math: —
        axes[-1].legend(loc="lower right", fontsize=8)# math: —
        fig.tight_layout()                            # math: —
        save_fig(fig, fig_dir, f"bars_overall_{metric}")  # math: —
        plt.close(fig)                                # math: —


# ============================================================================
# SECTION 8 — EXPERIMENT RUNNER
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Orchestrates the full grid: for each classifier × fraction:
#   1. Carve D_small out of D_pool.
#   2. Train a VAE per class on D_small.
#   3. Generate n_needed = |D_pool| − |D_small| synthetic signals.
#   4. Build D_aug = D_small ∪ D_synth.
#   5. For each of the three regimes:
#        a. Train the classifier.
#        b. Pick t* on D_thr.
#        c. Compute all metrics on D_test.
#   6. Append three rows to headline_df.
#   7. Checkpoint after each (model, fraction).
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Small split size:
#       |D_small(f)| = ⌊f · |D_pool|⌋
#
# 2. VAE validation split:
#       |D_val| = 0.15 · |D_small|
#
# 3. Number of synthetic signals:
#       n_needed = |D_pool| − |D_small|
#       n_each   = ⌊n_needed / 2⌋
#
# 4. Augmented size:
#       |D_aug| = |D_small| + n_needed = |D_pool|
#
# 5. Z-score stats for CNN path:
#       μ = mean(M_small),  σ = std(M_small) + 1e-8
#
# 6. Balanced-accuracy threshold (per regime):
#       t* = argmax_t ½(TPR(t) + TNR(t))   on D_thr
#
# 7. Class weights:
#       w_c = N / (2·N_c)
#
# VARIABLE INVENTORY
# ------------------
# gen_type       : str — "vae"
# signals, labels: np.ndarray
# idx_thr, idx_test, idx_pool_main, idx_es : np.ndarray
# out_dir        : Path
# x_thr, y_thr   : np.ndarray
# x_test, y_test : np.ndarray
# x_pool, y_pool : np.ndarray
# x_es, y_es     : np.ndarray
# thr_mel        : np.ndarray
# USE_AST        : bool
# thr_ast        : np.ndarray | None
# all_headline   : list[dict]
# completed_runs : set[tuple]
# model_name     : str
# frac           : float
# run_key        : tuple
# small_idx, _   : np.ndarray
# x_small, y_small : np.ndarray
# small_mel      : np.ndarray
# sm_mu, sm_sd   : float
# tr, v          : np.ndarray
# n_needed       : int
# gens           : dict[int→VAE]
# n_each         : int
# px             : list[np.ndarray]
# synth_x        : np.ndarray
# synth_y        : np.ndarray
# x_aug, y_aug   : np.ndarray
# cases          : dict[str→(feat, y, mu, sd)]
# tensor_cache   : dict[str→torch.Tensor]
# models_dict    : dict[str→nn.Module]
# sel_thr        : dict[str→(t*,BA)]
# met            : dict
# headline_df    : pd.DataFrame
# keep           : list[str]
# ============================================================================

def run_one_generator(gen_type, signals, labels, idx_thr, idx_test,
                      idx_pool_main, idx_es):
    out_dir = BASE_OUT / gen_type                     # math: out_dir = BASE_OUT/gen_type
    out_dir.mkdir(parents=True, exist_ok=True)        # math: —

    x_thr,  y_thr  = signals[idx_thr],  labels[idx_thr]      # math: D_thr
    x_test, y_test = signals[idx_test], labels[idx_test]     # math: D_test
    x_pool, y_pool = signals[idx_pool_main], labels[idx_pool_main]  # math: D_pool
    x_es,   y_es   = signals[idx_es],   labels[idx_es]       # math: D_es

    thr_mel = make_features(x_thr)                    # math: M_thr
    USE_AST = "AST" in CLASSIFIER_MODELS              # math: USE_AST = (AST ∈ M)
    thr_ast = make_ast_features(x_thr) if USE_AST else None  # math: A_thr (if AST)

    all_headline = []                                 # math: results ← []
    completed_runs = set()                            # math: done ← ∅

    for model_name in CLASSIFIER_MODELS:              # math: ∀ m ∈ M
        for frac in SMALL_FRACTIONS:                  # math: ∀ f ∈ F
            run_key = (model_name, frac)              # math: key = (m, f)
            if run_key in completed_runs:             # math: key ∈ done ?
                continue                              # math: —

            small_idx, _ = train_test_split(
                np.arange(len(y_pool)), test_size=1.0 - frac,
                stratify=y_pool, random_state=SEED)
            # math: |D_small| = ⌊f·|D_pool|⌋, stratified
            x_small, y_small = x_pool[small_idx], y_pool[small_idx]
            # math: D_small = (X_small, y_small)

            small_mel = make_features(x_small)        # math: M_small
            sm_mu = small_mel.mean()                  # math: μ = mean(M_small)
            sm_sd = small_mel.std() + 1e-8            # math: σ = std(M_small) + ε

            tr, v = train_test_split(
                small_idx, test_size=VAL_FRACTION_OF_POOL,
                stratify=y_small, random_state=SEED)
            # math: |D_val| = 0.15·|D_small|

            n_needed = len(x_pool) - len(x_small)     # math: n_needed = |D_pool| − |D_small|
            gens = {c: train_generator(x_small[y_small == c],
                                       x_small[y_small == c][:max(1, int(0.15*len(x_small)))],
                                       gen_type) for c in (0, 1)}
            # math: VAE_c trained on D_small ∩ {y=c}
            n_each = n_needed // 2                    # math: n_each = ⌊n_needed/2⌋
            px = [generate_data(gens[c], x_small[y_small == c], n_each)
                  for c in (0, 1)]                    # math: S_c ~ AggPost_c
            synth_x = np.concatenate(px)              # math: S = S_0 ∪ S_1
            if n_needed % 2 == 1:                     # math: n_needed odd ?
                synth_x = np.concatenate(
                    [synth_x, generate_data(gens[0], x_small[y_small == 0], 1)])
                # math: S ← S ∪ {one extra class-0 sample}
            synth_y = np.concatenate([np.full(n_each, 0),
                                      np.full(n_each, 1),
                                      np.zeros(n_needed % 2, dtype=int)])
            # math: y_synth = [0]^n_each ∪ [1]^n_each (∪ [0] if odd)

            x_aug = np.concatenate([x_small, synth_x]) # math: X_aug = X_small ∪ S
            y_aug = np.concatenate([y_small, synth_y]) # math: y_aug = y_small ∪ y_synth
            # math: |D_aug| = |D_small| + |S| = |D_pool|

            cases = {
                "small_measured":  (small_mel, y_small, sm_mu, sm_sd),
                "small_augmented": (make_features(x_aug), y_aug, sm_mu, sm_sd),
                "large_measured":  (make_features(x_pool), y_pool,
                                    make_features(x_pool).mean(),
                                    make_features(x_pool).std() + 1e-8),
            }
            # math: cases = {regime → (feat, y, μ, σ)}
            tensor_cache = {c: precompute_images(cases[c][0],
                                                 cases[c][2],
                                                 cases[c][3])
                            for c in cases}
            # math: img_c ∈ R^{N_c×3×160×160}

            models_dict, sel_thr = {}, {}             # math: M_hat ← {};  t* ← {}
            for case, (feat, yv, mu, sd) in cases.items():  # math: ∀ regime
                cw = _safe_class_weights(yv)          # math: w_c = N/(2·N_c)
                if model_name == "AST":               # math: model = AST ?
                    img_train = torch.from_numpy(
                        make_ast_features(
                            x_small if case == "small_measured"
                            else (x_aug if case == "small_augmented" else x_pool))
                    ).float()                         # math: A_train ∈ R^{N×1×96×28}
                    img_val = torch.from_numpy(
                        make_ast_features(x_es)).float()  # math: A_val ∈ R^{N_es×1×96×28}
                    y_val_es = y_es                   # math: y_val = y_es
                else:
                    img_train = tensor_cache[case]    # math: img_train ∈ R^{N_c×3×160×160}
                    img_val = precompute_images(make_features(x_es), mu, sd)
                    # math: img_val ∈ R^{N_es×3×160×160}
                    y_val_es = y_es                   # math: y_val = y_es

                m = train_classifier(model_name, img_train,
                                     torch.tensor(yv), img_val, y_val_es, cw)
                # math: θ* = argmin_θ L_CE(θ) with early stop
                models_dict[case] = m                 # math: M_hat[case] ← m

                if model_name == "AST":               # math: model = AST ?
                    vp = predict_probs(m, thr_ast, is_ast=True)
                    # math: p_thr = P(m(A_thr))
                else:
                    vp = predict_probs(m, thr_mel, mu, sd, is_ast=False)
                    # math: p_thr = P(m(M_thr))
                sel_thr[case] = pick_threshold(vp, y_thr)
                # math: t* = argmax_t ½(TPR+TNR) on D_thr

                if model_name == "AST":               # math: model = AST ?
                    p = predict_probs(m, make_ast_features(x_test), is_ast=True)
                    # math: p_test = P(m(A_test))
                else:
                    p = predict_probs(m, make_features(x_test), mu, sd)
                    # math: p_test = P(m(M_test))
                met = metrics_at_threshold(p, y_test, sel_thr[case][0])
                # math: metrics on D_test at fixed t*
                met.update({"model": model_name, "fraction": frac,
                            "case": case, "generator": gen_type})
                # math: — (attach metadata)
                all_headline.append(met)              # math: results ← results ∪ {met}

            completed_runs.add(run_key)               # math: done ← done ∪ {(m,f)}
            # (checkpoint save would go here)         # math: —

    headline_df = pd.DataFrame(all_headline)          # math: —
    headline_df.to_csv(out_dir / f"headline_{gen_type}.csv", index=False)  # math: —
    keep = ["model", "fraction", "case", "generator", "threshold",
            "balanced_accuracy", "auroc", "f1", "mcc", "recall", "specificity"]
    # math: — (column subset)
    headline_df[keep].to_csv(out_dir / f"summary_{gen_type}.csv", index=False)  # math: —
    plot_bars_overall(headline_df, out_dir)           # math: —
    return headline_df                                # math: —


# ============================================================================
# SECTION 9 — MAIN
# ============================================================================
# WHAT THIS SECTION DOES
# ----------------------
# Loads the dataset, creates the four splits, calls run_one_generator, and
# prints final locations.
#
# FORMULAS USED IN THIS SECTION
# -----------------------------
# 1. Global split proportions:
#       |D_train| = 0.60·|D|
#       |D_thr|   = 0.20·|D|
#       |D_test|  = 0.20·|D|
#
# 2. Train split → pool + es:
#       |D_pool| = 0.85·|D_train| = 0.51·|D|
#       |D_es|   = 0.15·|D_train| = 0.09·|D|
#
# 3. test_size for the thr/test split:
#       test_size = TEST_FRACTION / (THR_FRACTION + TEST_FRACTION)
#                 = 0.20 / (0.20 + 0.20) = 0.5
#       ⇒ |D_thr| = |D_test| = 0.20·|D|   (symmetric)
#
# 4. Stratification:
#       P(y=1 | split) = P(y=1 | D)   for every split
#
# VARIABLE INVENTORY
# ------------------
# root            : str
# signals, labels : np.ndarray
# idx             : np.ndarray
# idx_train       : np.ndarray
# idx_tmp         : np.ndarray
# idx_thr         : np.ndarray
# idx_test        : np.ndarray
# idx_pool_main   : np.ndarray
# idx_es          : np.ndarray
# gen_type        : str — "vae"
# df              : pd.DataFrame
# ============================================================================

def main():
    root = download_dataset()                         # math: —
    signals, labels = load_dataset(root)              # math: (X, y) = LOAD_DATASET(root)
    idx = np.arange(len(labels))                      # math: idx = {0,…,N−1}

    idx_train, idx_tmp = train_test_split(
        idx, test_size=THR_FRACTION + TEST_FRACTION,
        stratify=labels, random_state=SEED)
    # math: |D_train| = 0.60·|D|,  |D_tmp| = 0.40·|D|

    idx_thr, idx_test = train_test_split(
        idx_tmp, test_size=TEST_FRACTION / (THR_FRACTION + TEST_FRACTION),
        stratify=labels[idx_tmp], random_state=SEED)
    # math: test_size = 0.20/(0.20+0.20) = 0.5 ⇒ |D_thr|=|D_test|=0.20·|D|

    idx_pool_main, idx_es = train_test_split(
        idx_train, test_size=ES_FRACTION,
        stratify=labels[idx_train], random_state=SEED)
    # math: |D_es| = 0.15·|D_train| = 0.09·|D|
    #       |D_pool| = 0.85·|D_train| = 0.51·|D|

    for gen_type in ["vae"]:                          # math: ∀ g ∈ {"vae"}
        try:
            df = run_one_generator(gen_type, signals, labels,
                                   idx_thr, idx_test,
                                   idx_pool_main, idx_es)
            # math: df = RUN_ONE_GENERATOR(g, X, y, idx_thr, idx_test, idx_pool, idx_es)
        except Exception as e:
            print(f"[{gen_type}] failed: {e}")        # math: —


if __name__ == "__main__":                            # math: —
    main()                                            # math: —