# ============================================================================
# SECTION 0 — IMPORTS
# ============================================================================


import os, csv, zipfile, random, pickle, warnings
from pathlib import Path
import requests
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.models as models
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    f1_score, fbeta_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix,
)
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------
# Version check: compare installed version tuple (a,b,c) against expected.
# Formula: ok = (installed_tuple >= expected_tuple) lexicographically.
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
    # "2.0.1" -> (2, 0, 1)
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())

def check_versions():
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
        print(f"  [{'OK' if ok else 'WARN'}] {name:12s} installed={got:12s} expected>={exp}")
    return installed


# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================
# All numeric constants are declared once. Formulas:
#
#   duration        = N_SAMPLES / SR = 20000 / 2000 = 10 s
#   CNN input       H_in = W_in = IMAGE_SIZE = 160
#   latent dim      d_z = AE_LATENT_DIM = 64
#   VAE loss        L = ||x - x_hat||^2 + beta * KL + lambda * ||theta||^2
#                   beta = 0.001, lambda = 1e-4
#   dropout         a -> mask * a / (1 - rho), rho = AE_DROPOUT = 0.2
#   AST head dim    = AST_DIM / AST_HEADS = 192 / 3 = 64
#   AST MLP dim     = AST_MLP_DIM = 2 * AST_DIM = 384
#   |D_small(f)|    = floor(f * |D_pool|), f in SMALL_FRACTIONS
#   |D_thr| / |D|   = THR_FRACTION = 0.20
#   |D_test| / |D|  = TEST_FRACTION = 0.20
#   |D_es| / |D_train| = ES_FRACTION = 0.15
#   |D_val| / |D_small_class| = VAL_FRACTION_OF_SMALL = 0.15
# ============================================================================

SEED = 42

SR, N_SAMPLES = 2000, 20000
IMAGE_SIZE = 160

AE_EPOCHS = 60
AE_PATIENCE = 10
AE_LATENT_DIM = 64
AE_BATCH_SIZE = 32
AE_WEIGHT_DECAY = 1e-4
AE_DROPOUT = 0.2

CLASSIFIER_EPOCHS = 40
CLASSIFIER_PATIENCE = 10
CLASSIFIER_BATCH_SIZE = 32
CLASSIFIER_MODELS = ["GoogLeNet", "AttentionCNN", "AST"]

AST_EPOCHS = 20
AST_LR = 2e-4
AST_BATCH_SIZE = 32
AST_DIM = 192
AST_DEPTH = 6
AST_HEADS = 3
AST_MLP_DIM = 384
AST_DROPOUT = 0.1
AST_PATIENCE = 10

SMALL_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.90]

THR_FRACTION = 0.20
TEST_FRACTION = 0.20
ES_FRACTION = 0.15
VAL_FRACTION_OF_SMALL = 0.15

DATA_ROOT = Path("data/physionet_challenge_2016")
ZIP_PATH  = Path("data/training.zip")
DATA_URL  = ("https://physionet.org/files/"
             "challenge-2016/1.0.0/training.zip")

IN_COLAB = os.path.isdir("/content") and os.access("/content", os.W_OK)
BASE_OUT = Path("/content/outputs") if IN_COLAB else Path("outputs")
BASE_OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------
# Global seeding: set Python, NumPy, PyTorch CPU and GPU RNGs to SEED.
# This makes random splits, dropout masks and weight init reproducible.
# ----------------------------------------------------------------------------
def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_all_seeds(SEED)
check_versions()
print("Device:", DEVICE)
print("Base out:", BASE_OUT)


# ============================================================================
# SECTION 2 — DATASET
# ============================================================================
# Download PhysioNet 2016, load WAV + label, preprocess each recording.
#
# Formulas:
#   percent        = 100 * dl / L, L = content-length, dl = bytes so far
#   chunk_size     = 1024 * 1024 = 1,048,576 bytes (1 MiB)
#   label remap    -1 -> 0 (normal), +1 -> 1 (abnormal)
#   de-mean        s'(n)  = s(n) - (1/T) * sum_{k=0}^{T-1} s(k)
#   pre-emphasis   s''(n) = s'(n) - alpha * s'(n-1), alpha ~ 0.97
#   peak norm      s'''(n)= s''(n) / (max_k |s''(k)| + eps), eps = 1e-8
#   fixed length   T = N_SAMPLES = 20000 = 10 s @ 2000 Hz
#   short pad      if |s| < T: s <- s (+) 0_{T-|s|}
#   truncate       if |s| > T: s <- s[0:T]
#   shapes         X in R^{N x T}, y in {0,1}^N
# ============================================================================

def download_dataset():
    data_root, zip_path = Path(DATA_ROOT), Path(ZIP_PATH)
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    # If WAVs already exist, skip download.
    if list(data_root.rglob("*.wav")):
        print("Dataset already present, skipping download")
        return str(data_root)

    # If ZIP exists but was not extracted, extract without re-downloading.
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        print("ZIP already present, extracting...")
    else:
        print("Downloading PhysioNet Challenge 2016...")
        # Streaming GET: read the response body in 1 MiB chunks.
        r = requests.get(DATA_URL, stream=True, allow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"Download failed HTTP {r.status_code}")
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

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(data_root)

    wavs = len(list(data_root.rglob("*.wav")))
    refs = len(list(data_root.rglob("REFERENCE.csv")))
    print("WAV:", wavs, "| REFERENCE:", refs)
    if wavs == 0 or refs == 0:
        raise RuntimeError("Dataset is missing files after extraction")
    return str(data_root)


def read_labels(root):
    # Build dict: recording_name -> label in {0,1}.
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
    print(f"Labels: {len(labels)} | normal: {sum(v==0 for v in labels.values())} "
          f"| abnormal: {sum(v==1 for v in labels.values())} | dup names: {dup}")
    return labels


def load_dataset(root):
    labels = read_labels(root)
    sigs, tgts = [], []
    for wav in sorted(Path(root).rglob("*.wav")):
        name = wav.stem
        if name not in labels:
            continue
        # Resample to SR = 2000 Hz, mono.
        s, _ = librosa.load(wav, sr=SR, mono=True)
        # De-mean: s'(n) = s(n) - mean(s)
        s = s - np.mean(s)
        # Pre-emphasis: s''(n) = s'(n) - alpha * s'(n-1), alpha ~ 0.97
        s = librosa.effects.preemphasis(s)
        # Peak normalisation: s'''(n) = s''(n) / (max|s''| + eps)
        s = s / (np.max(np.abs(s)) + 1e-8)
        # Truncate to T = N_SAMPLES.
        s = s[:N_SAMPLES]
        # Zero-pad if shorter than T.
        if len(s) < N_SAMPLES:
            s = np.pad(s, (0, N_SAMPLES - len(s)))
        sigs.append(s.astype(np.float32))
        tgts.append(labels[name])
    sigs = np.asarray(sigs, dtype=np.float32)   # X in R^{N x T}
    tgts = np.asarray(tgts, dtype=np.int64)     # y in {0,1}^N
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
#   time pad      T* = max_i T_i; if T_i < T*: edge-replicate (T* - T_i) cols
#   channel       M^{N x 64 x T*} -> X^{N x 1 x 64 x T*} -> X^{N x 3 x 64 x T*}
#   pool z-score  x_hat = (x - mu) / sigma, mu = mean(M_small), sigma = std(M_small) + eps
#   bilinear      X^{N x 3 x 64 x T*} -> X^{N x 3 x 160 x 160}
#   AST window    win_len = 4 * SR = 8000 samples (4 s)
#   AST mel       A(t,m) = mel(w), n_fft = 1024, hop = 256, 96 mels, [25,800] Hz
#   AST dB        dB_A(t,m) = 10 * log10( A(t,m) / max A )
#   AST frames    T_A < 28 -> edge-pad to 28; T_A > 28 -> crop to first 28
#   per-sample    A_hat(t,m) = (A(t,m) - mu_A) / (sigma_A + eps)
#   AST output    (N, 1, 96, 28)
# ============================================================================

def _mel(s):
    # Mel spectrogram with n_fft=256, hop=64, 64 mels, 20-1000 Hz.
    m = librosa.feature.melspectrogram(
        y=s, sr=SR, n_fft=256, hop_length=64,
        n_mels=64, fmin=20, fmax=1000)
    # dB relative to max: 10 * log10(M / max M)
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)


def make_features(signals):
    if len(signals) == 0:
        return np.zeros((0, 64, 1), dtype=np.float32)
    mels = [_mel(s) for s in signals]
    # T* = max_i T_i
    max_w = max(a.shape[1] for a in mels)
    # Edge-pad shorter spectrograms to T* columns.
    padded = [np.pad(a, ((0, 0), (0, max_w - a.shape[1])), mode="edge")
              if a.shape[1] < max_w else a for a in mels]
    return np.asarray(padded, dtype=np.float32)   # M in R^{N x 64 x T*}


def precompute_images(mel, mu, sd):
    # Add channel dim: (N, 64, T*) -> (N, 1, 64, T*)
    x = torch.from_numpy(np.asarray(mel)[:, None]).float()
    # Repeat to 3 channels: (N, 1, 64, T*) -> (N, 3, 64, T*)
    x = x.repeat(1, 3, 1, 1)
    # Z-score: x_hat = (x - mu) / sigma
    x = (x - mu) / sd
    # Bilinear resize to 160 x 160: (N, 3, 64, T*) -> (N, 3, 160, 160)
    return F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE),
                         mode="bilinear", align_corners=False)


def make_ast_features(signals):
    if len(signals) == 0:
        return np.zeros((0, 1, 96, 28), dtype=np.float32)
    win_len = 4 * SR   # 4 s window = 8000 samples
    out = []
    for s in signals:
        w = s[:win_len]                         # take first 4 s
        # AST mel: n_fft=1024, hop=256, 96 mels, 25-800 Hz
        m = librosa.feature.melspectrogram(
            y=w, sr=SR, n_fft=1024, hop_length=256,
            n_mels=96, fmin=25, fmax=800)
        m = librosa.power_to_db(m, ref=np.max)
        # Pad or crop to exactly 28 frames.
        if m.shape[1] < 28:
            m = np.pad(m, ((0, 0), (0, 28 - m.shape[1])), mode="edge")
        elif m.shape[1] > 28:
            m = m[:, :28]
        # Per-sample z-score: A_hat = (A - mu_A) / (sigma_A + eps)
        m = (m - m.mean()) / (m.std() + 1e-8)
        out.append(m.astype(np.float32))
    # Stack: (N, 96, 28) -> (N, 1, 96, 28)
    return np.stack(out)[:, None, :, :].astype(np.float32)


# ============================================================================
# SECTION 4 — VAE GENERATOR
# ============================================================================
# Trains one VAE per class on the small real data, then samples synthetic
# signals from the aggregated posterior.
#
# Formulas:
#   encoder        h1 = x W1^T + b1, a1 = ReLU(h1), dropout
#                  h2 = a1 W2^T + b2, a2 = ReLU(h2), dropout
#                  mu_phi(x)       = a2 W_mu + b_mu
#                  log sigma2_phi(x) = a2 W_logvar + b_logvar
#   reparam        z = mu_phi(x) + sigma_phi(x) * eps, eps ~ N(0, I)
#                  sigma = exp(0.5 * log sigma2)
#                  dz/dmu = 1, dz/dsigma = eps
#   decoder        g1 = z U1^T + c1, b1 = ReLU(g1), dropout
#                  g2 = b1 U2^T + c2, b2 = ReLU(g2), dropout
#                  g3 = b2 U3^T + c3, x_hat = tanh(g3) in [-1, 1]
#   KL             KL(N(mu, sigma2) || N(0, I))
#                    = -0.5 * sum_j (1 + log sigma2_j - mu_j^2 - sigma2_j)
#   loss           L = E[||x - x_hat||^2] + beta * KL, beta = 0.001
#   LR schedule    eta <- eta * 0.5 if val loss plateaus for 5 epochs
#   early stop     if vloss < best - 1e-4: best = vloss; bad = 0
#                  else bad += 1; if bad >= 10: stop
#   agg post       mu_bar = (1/N_src) * sum_i mu_phi(x_i)
#                  sigma_bar = max( (1/N_src) * sum_i sigma_phi(x_i), 1e-3 )
#   new sample     z_new = mu_bar + sigma_bar * eps, x_new = decoder_theta(z_new)
#   shapes         x in R^{D_in}, D_in = 20000; z in R^{d_z}, d_z = 64
# ============================================================================

class VAE(nn.Module):
    def __init__(self, n_in, latent=AE_LATENT_DIM, dropout=AE_DROPOUT):
        super().__init__()
        self.n_in = n_in
        self.latent_dim = latent
        # Encoder: 20000 -> 256 -> 256 -> (mu, logvar) each 64
        self.encoder = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout))
        # Two linear heads: mu and log sigma2
        self.mean   = nn.Linear(256, latent)
        self.logvar = nn.Linear(256, latent)
        # Decoder: 64 -> 256 -> 256 -> 20000, tanh output in [-1, 1]
        self.decoder = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256),    nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_in),   nn.Tanh())

    def encode(self, x):
        h = self.encoder(x)
        return self.mean(h), self.logvar(h)     # (mu, log sigma2)

    def reparameterize(self, mu, lv):
        # z = mu + sigma * eps, sigma = exp(0.5 * lv), eps ~ N(0, I)
        return mu + torch.randn_like(lv) * torch.exp(0.5 * lv)

    def decode(self, z):
        return self.decoder(z)                  # x_hat = decoder(z)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = self.reparameterize(mu, lv)
        return self.decode(z), mu, lv


def train_generator(x_train, x_val, gen_type="vae"):
    """
    x_train: (N_train, D) real signals for ONE class
    x_val:   (N_val,   D) held-out real signals for the SAME class
             (disjoint from x_train; the split is done outside, stratified).
    """
    set_all_seeds(SEED)

    if len(x_train) == 0:
        raise ValueError(f"train_generator: empty x_train for {gen_type}")

    # Mini-batch loader with batch size 32.
    loader = DataLoader(
        TensorDataset(torch.tensor(x_train, dtype=torch.float32)),
        batch_size=AE_BATCH_SIZE, shuffle=True)

    has_val = x_val is not None and len(x_val) > 0
    xv = torch.tensor(x_val, dtype=torch.float32).to(DEVICE) if has_val else None

    model = VAE(x_train.shape[1]).to(DEVICE)
    # Adam with lr = 1e-3 and L2 weight decay lambda = 1e-4.
    opt = torch.optim.Adam(model.parameters(), lr=1e-3,
                           weight_decay=AE_WEIGHT_DECAY)
    # ReduceLROnPlateau: halve LR if val loss does not improve for 5 epochs.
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
            opt.step()
            running += loss.item()

        if has_val:
            model.eval()
            with torch.no_grad():
                r, mu, lv = model(xv)
                kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
                vloss = (torch.mean((r - xv) ** 2) + 0.001 * kl).item()
            model.train()
            sched.step(vloss)

            # Early stopping: if vloss < best - 1e-4, reset; else increment.
            if vloss < best_val - 1e-4:
                best_val = vloss
                bad = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= AE_PATIENCE:
                    print(f"  {gen_type}: early stop at epoch {ep+1}")
                    break

        if (ep + 1) % 10 == 0:
            print(f"  {gen_type} ep {ep+1} loss={running/len(loader):.4f}"
                  + (f" val={best_val:.4f}" if has_val else ""))

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def generate_data(generator, source, n):
    if n <= 0:
        return np.zeros((0, N_SAMPLES), dtype=np.float32)
    generator.eval()
    out = []
    with torch.no_grad():
        src = torch.tensor(source, dtype=torch.float32).to(DEVICE)
        # Encode all source recordings: (mu_i, log sigma2_i).
        mu, lv = generator.encode(src)
        # sigma_i = exp(0.5 * lv_i)
        sigma = torch.exp(0.5 * lv)
        # Aggregated posterior mean and std:
        # mu_bar = mean_i(mu_i), sigma_bar = max(mean_i(sigma_i), 1e-3)
        mu_mean = mu.mean(0)
        sigma_mean = torch.clamp(sigma.mean(0), min=1e-3)
        for _ in range(n):
            # z_new = mu_bar + sigma_bar * eps, eps ~ N(0, I)
            z = mu_mean + sigma_mean * torch.randn_like(mu_mean)
            # x_new = decoder(z_new)
            x_hat = generator.decode(z.unsqueeze(0))
            out.append(x_hat.cpu().numpy()[0])
    return np.asarray(out, dtype=np.float32)    # S in R^{n x T}


# ============================================================================
# SECTION 5 — CLASSIFIERS
# ============================================================================
# Defines three classifiers and their shared training loop.
#
# Formulas:
#   SE attention  s_c = (1/(H W)) * sum_{h,w} x_{c,h,w}
#                 a = sigma(W2 * ReLU(W1 * s)), W1 in R^{(C/r) x C}, W2 in R^{C x (C/r)}
#                 x' = x * a
#   GoogLeNet     f = F_backbone(x) in R^{B x 1024 x h x w}
#                 logits = Dropout(GAP(f * a(f))) W_fc^T + b_fc in R^{B x 2}
#   AST patches   n_patches = (96/16) * (28/4) = 6 * 7 = 42
#                 (B,1,96,28) -> (B,1,6,7,16,4) -> (B,42,64)
#   patch embed   t_p = W_p * flat(patch_p) + b_p in R^d, d = 192
#   AST sequence  seq = [CLS; t_1; ...; t_42] + E_pos in R^{B x 43 x 192}
#   transformer   h = TransformerEncoder(seq; L=6, h=3, mlp_dim=384)
#   AST head      logits = LayerNorm(h[:,0]) W_head^T + b_head in R^{B x 2}
#   probability   p(x) = softmax(f_theta(x))_1 = e^{z1} / (e^{z0} + e^{z1})
#   class weights w_c = N / (2 * N_c), N = N_0 + N_1
#                 guarantee sum_c w_c * N_c / N = 1
#   weighted CE   L_CE(theta) = -(1/N) * sum_i w_{y_i} * log softmax(f_theta(x_i))_{y_i}
#   LR / ES       eta <- eta * 0.5 if AUROC plateaus
#                 if AUROC > best + 1e-4: reset bad; else bad += 1; bad >= p -> stop
# ============================================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        # hidden = max(1, C / r) = max(1, 1024 / 16) = 64
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),   # W1: C -> C/r
            nn.ReLU(inplace=True),                     # ReLU
            nn.Linear(hidden, channels, bias=False),   # W2: C/r -> C
            nn.Sigmoid())                              # sigma gate in (0,1)

    def forward(self, x):
        b, c, _, _ = x.size()
        # GAP: s_c = (1/(H W)) * sum_{h,w} x_{c,h,w}
        # Then SE MLP -> reshape to (B, C, 1, 1)
        w = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        # x' = x * a
        return x * w


class GoogLeNetWithAttention(nn.Module):
    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()
        # Pretrained ImageNet GoogLeNet backbone.
        b = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,
                             aux_logits=True)
        # Keep convolutional part up to the last Inception module.
        self.features = nn.Sequential(
            b.conv1, b.maxpool1, b.conv2, b.conv3, b.maxpool2,
            b.inception3a, b.inception3b, b.maxpool3,
            b.inception4a, b.inception4b, b.inception4c,
            b.inception4d, b.inception4e, b.maxpool4,
            b.inception5a, b.inception5b)
        self.attn    = ChannelAttention(1024)     # SE on 1024 feature maps
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # GAP -> (B,1024,1,1)
        self.dropout = nn.Dropout(dropout)        # dropout rho = 0.4
        self.fc      = nn.Linear(1024, num_classes)  # 1024 -> 2

    def forward(self, x):
        x = self.features(x)                      # f = F_backbone(x)
        x = self.attn(x)                          # f' = f * a(f)
        x = self.avgpool(x)                       # f'' = GAP(f')
        # logits = Dropout(flatten(f'')) W_fc^T + b_fc
        return self.fc(self.dropout(torch.flatten(x, 1)))


class AST(nn.Module):
    def __init__(self, n_classes=2, n_mels=96, n_frames=28,
                 patch_h=16, patch_w=4, dim=AST_DIM, depth=AST_DEPTH,
                 n_heads=AST_HEADS, mlp_dim=AST_MLP_DIM, dropout=AST_DROPOUT):
        super().__init__()
        assert n_mels % patch_h == 0              # 96 mod 16 = 0
        assert n_frames % patch_w == 0            # 28 mod 4 = 0
        self.patch_h, self.patch_w = patch_h, patch_w
        # n_patches = (96/16) * (28/4) = 6 * 7 = 42
        n_patches = (n_mels // patch_h) * (n_frames // patch_w)
        self.n_patches = n_patches
        # Patch embedding: 16*4 = 64 -> d = 192
        self.patch_embed = nn.Linear(patch_h * patch_w, dim)
        # Learnable [CLS] token and positional embeddings.
        self.cls_token   = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed   = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        # One transformer layer: d=192, h=3, FFN=384, GELU, pre-LN.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        # L = 6 layers.
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        B = x.shape[0]
        # Split (B,1,96,28) into (B,1,6,7,16,4) patches.
        x = x.unfold(2, self.patch_h, self.patch_h) \
             .unfold(3, self.patch_w, self.patch_w)
        # Flatten patches -> (B, 42, 64).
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
        # h_[CLS] = LayerNorm(h[:,0])
        x = self.norm(x[:, 0])
        # logits = h_[CLS] W_head^T + b_head -> (B, 2)
        return self.head(x)


def create_model(name):
    if name == "GoogLeNet":
        # Pretrained GoogLeNet; replace final fc: 1024 -> 2.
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
    model.eval()
    with torch.inference_mode():
        # p(x) = softmax(f_theta(x))_1 = e^{z1} / (e^{z0} + e^{z1})
        return torch.softmax(model(img.to(DEVICE)), dim=1)[:, 1].cpu().numpy()


def _safe_class_weights(y):
    # N_c per class, cast to float.
    counts = np.bincount(y, minlength=2).astype(np.float32)
    if counts[0] == 0 or counts[1] == 0:
        return [1.0, 1.0]
    counts = np.maximum(counts, 1.0)
    # w_c = N / (2 * N_c), N = N_0 + N_1
    return (counts.sum() / (2.0 * counts)).tolist()


def train_classifier(name, img_train, y_train, img_val=None, y_val=None,
                     class_weights=None):
    set_all_seeds(SEED)

    if len(img_train) == 0:
        raise ValueError(f"train_classifier: empty img_train for {name}")

    # Per-model hyperparameters.
    if name == "AST":
        epochs, lr, bs, patience = AST_EPOCHS, AST_LR, AST_BATCH_SIZE, AST_PATIENCE
    else:
        epochs, bs, patience = CLASSIFIER_EPOCHS, CLASSIFIER_BATCH_SIZE, CLASSIFIER_PATIENCE
        lr = 1e-3 if name == "AttentionCNN" else 1e-4

    loader = DataLoader(TensorDataset(img_train, torch.tensor(y_train)),
                        batch_size=bs, shuffle=True)

    model = create_model(name)
    # Adam with L2 weight decay lambda = 1e-4.
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    # Halve LR if val AUROC does not improve for 5 epochs.
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=5)

    # Class-weighted cross-entropy: L = -(1/N) sum_i w_{y_i} log p_{y_i}.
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
            opt.step()

        if use_es:
            vp = _probs(model, img_val)
            try:
                score = roc_auc_score(y_val, vp)   # val AUROC
            except ValueError:
                score = 0.5
            sched.step(score)

            # Early stopping: if AUROC > best + 1e-4, reset; else increment.
            if score > best_score + 1e-4:
                best_score = score
                bad = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"    {name}: early stop at epoch {ep+1} "
                          f"(val AUC={best_score:.4f})")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_probs(model, features, mu=None, sd=None, is_ast=False):
    if is_ast:
        # AST input: (B, 1, 96, 28)
        x = torch.from_numpy(np.asarray(features)).float()
    else:
        # CNN input: (B, 3, 160, 160), z-scored with (mu, sd)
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
#   objective     B(t) = 0.5 * (TPR(t) + TNR(t))
#                 TPR(t) = TP/(TP+FN), TNR(t) = TN/(TN+FP)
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
    # T_grid = 197 points in [0.01, 0.99]
    grid = np.linspace(0.01, 0.99, 197)
    # B(t) = 0.5 * (TPR(t) + TNR(t)) = balanced accuracy at threshold t
    scores = [balanced_accuracy_score(y, probs >= t) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])   # (t*, B(t*))


def metrics_at_threshold(probs, y, t):
    pred = (probs >= t).astype(int)           # y_hat_i = 1[p_i >= t]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0   # Specificity = TN/(TN+FP)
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
# Builds the bars_overall_* figures: one panel per classifier, one bar per
# (fraction, regime).
#
# Formulas:
#   bar position  bar_pos(k, i) = x_k + (i - 1) * w
#                 x_k = k, k = 0..8, i in {0,1,2}, w = 0.27
#                 i=0: x_k - w (red) | i=1: x_k (green) | i=2: x_k + w (blue)
#   ticks         tick_k = x_k = k
#   bar height    h(k, i, met) = mean over runs of met(fraction_k, regime_i)
#   y-axis        0 <= y <= 1.05
#   subplot grid  n_rows = 1, n_cols = |M| = 3
#                 figsize = (5.5 * |M|, 4.2) = (16.5, 4.2) inches
#   export        PNG dpi = 300, PDF vector, bbox = "tight"
# ============================================================================

CASE_COLORS = {"small_measured":  "#d62728",   # red
               "small_augmented": "#2ca02c",   # green
               "large_measured":  "#1f77b4"}   # blue
CASE_LABELS = {"small_measured":  "Small (measured)",
               "small_augmented": "Small + VAE",
               "large_measured":  "Large (measured)"}

plt.rcParams.update({"font.size": 10,
                     "axes.titlesize": 11,
                     "axes.grid": True,
                     "grid.alpha": 0.3,
                     "savefig.dpi": 300,
                     "savefig.bbox": "tight"})


def save_fig(fig, out_dir, name):
    fig.savefig(Path(out_dir) / f"{name}.png")   # raster PNG, dpi=300
    fig.savefig(Path(out_dir) / f"{name}.pdf")   # vector PDF


def plot_bars_overall(headline_df, fig_dir):
    metrics_list = ["balanced_accuracy", "auroc", "f1", "mcc"]
    models_list  = list(headline_df["model"].unique())

    for metric in metrics_list:
        # 1 row, |M| columns, shared y-axis, figsize = (5.5*|M|, 4.2).
        fig, axes = plt.subplots(1, len(models_list),
                                 figsize=(5.5 * len(models_list), 4.2),
                                 sharey=True)
        if len(models_list) == 1:
            axes = [axes]

        for ax, mn in zip(axes, models_list):
            sub = headline_df[headline_df["model"] == mn]
            x = np.arange(len(SMALL_FRACTIONS))   # x_k = k, k = 0..8
            w = 0.27                              # bar width
            for i, case in enumerate(["small_measured",
                                      "small_augmented",
                                      "large_measured"]):
                # h(k, i, met) = mean over runs
                vals = [sub[(sub["fraction"] == f) &
                            (sub["case"] == case)][metric].mean()
                        for f in SMALL_FRACTIONS]
                # bar_pos(k, i) = x_k + (i - 1) * w
                ax.bar(x + (i - 1) * w, vals, w,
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
# Orchestrates the grid: for each classifier x fraction:
#   1. Carve D_small out of D_pool.
#   2. Train a VAE per class on D_small (proper disjoint val split).
#   3. Generate n_needed = |D_pool| - |D_small| synthetic signals.
#   4. Build D_aug = D_small U D_synth.
#   5. For each of the three regimes:
#        a. Train the classifier.
#        b. Pick t* on D_thr.
#        c. Compute all metrics on D_test.
#   6. Append three rows to headline_df.
#
# Formulas:
#   small split   |D_small(f)| = floor(f * |D_pool|)
#   VAE val split |D_val,c| = 0.15 * |D_small,c|  (per class, disjoint)
#   synthetic     n_needed = |D_pool| - |D_small|
#                 n_each   = floor(n_needed / 2), remainder to class 1
#   augmented     |D_aug| = |D_small| + n_needed = |D_pool|
#   z-score       mu = mean(M_small), sigma = std(M_small) + 1e-8
#                 (used for ALL three cases, per paper)
#   threshold     t* = argmax_t 0.5*(TPR(t) + TNR(t)) on D_thr
#   class weights w_c = N / (2 * N_c)
# ============================================================================

def _stratified_class_split(y, frac_val, seed):
    """
    Return train/val indices (into y) for ONE class, disjoint.
    |val| = max(1, round(frac_val * |class|)), capped at |class|-1.
    """
    idx = np.arange(len(y))
    if len(idx) < 2:
        return idx, np.array([], dtype=int)
    n_val = max(1, int(round(frac_val * len(idx))))
    if n_val >= len(idx):
        n_val = len(idx) - 1
    tr, v = train_test_split(idx, test_size=n_val, random_state=seed)
    return tr, v


def run_one_generator(gen_type, signals, labels,
                      idx_thr, idx_test, idx_pool_main, idx_es):
    out_dir = BASE_OUT / gen_type
    out_dir.mkdir(parents=True, exist_ok=True)

    x_thr,  y_thr  = signals[idx_thr],  labels[idx_thr]
    x_test, y_test = signals[idx_test], labels[idx_test]
    x_pool, y_pool = signals[idx_pool_main], labels[idx_pool_main]
    x_es,   y_es   = signals[idx_es],   labels[idx_es]

    # Cache raw mel / AST features once per dataset split.
    print("Precomputing features for test/thr/es/pool (one-off)...")
    thr_mel = make_features(x_thr)
    USE_AST = "AST" in CLASSIFIER_MODELS
    thr_ast = make_ast_features(x_thr) if USE_AST else None
    test_mel = make_features(x_test)
    test_ast = make_ast_features(x_test) if USE_AST else None
    es_mel   = make_features(x_es)
    es_ast   = make_ast_features(x_es) if USE_AST else None
    pool_mel = make_features(x_pool)

    all_headline = []
    all_probs    = []

    for model_name in CLASSIFIER_MODELS:
        for frac in SMALL_FRACTIONS:
            print(f"\n=== {gen_type} | {model_name} | f={frac:.2f} ===")

            # Stratified subsample of size floor(f * |D_pool|).
            small_idx, _ = train_test_split(
                np.arange(len(y_pool)), test_size=1.0 - frac,
                stratify=y_pool, random_state=SEED)
            small_idx = np.sort(small_idx)

            x_small, y_small = x_pool[small_idx], y_pool[small_idx]
            small_mel = pool_mel[small_idx]

            # Normalisation stats from M_small (per paper, all cases).
            sm_mu = float(small_mel.mean())
            sm_sd = float(small_mel.std() + 1e-8)

            # Per-class VAE train/val split (disjoint!).
            gens = {}
            for c in (0, 1):
                xc = x_small[y_small == c]
                tr_i, v_i = _stratified_class_split(
                    np.zeros(len(xc)), VAL_FRACTION_OF_SMALL, SEED)
                gens[c] = train_generator(
                    xc[tr_i], xc[v_i] if len(v_i) else None, gen_type)

            # n_needed = |D_pool| - |D_small|; split evenly across classes.
            n_needed = len(x_pool) - len(x_small)
            n_each = n_needed // 2
            rem = n_needed - 2 * n_each

            synth_parts, synth_y_parts = [], []
            for c in (0, 1):
                xc = x_small[y_small == c]
                # Remainder (if any) goes to class 1 for balance.
                n_c = n_each + (1 if (rem == 1 and c == 1) else 0)
                s_c = generate_data(gens[c], xc, n_c)
                synth_parts.append(s_c)
                synth_y_parts.append(np.full(n_c, c, dtype=np.int64))
            synth_x = np.concatenate(synth_parts)
            synth_y = np.concatenate(synth_y_parts)

            # D_aug = D_small U D_synth, |D_aug| = |D_pool|.
            x_aug = np.concatenate([x_small, synth_x])
            y_aug = np.concatenate([y_small, synth_y])

            # CNN needs mel for augmented set; AST features for all three.
            aug_mel = make_features(x_aug) if not USE_AST else None
            if USE_AST:
                aug_ast = make_ast_features(x_aug)

            cases = {
                "small_measured": {
                    "x": x_small, "y": y_small, "mel": small_mel,
                    "mu": sm_mu, "sd": sm_sd, "ast": None},
                "small_augmented": {
                    "x": x_aug, "y": y_aug,
                    "mel": aug_mel if not USE_AST else None,
                    "mu": sm_mu, "sd": sm_sd, "ast": None},
                "large_measured": {
                    "x": x_pool, "y": y_pool, "mel": pool_mel,
                    "mu": sm_mu, "sd": sm_sd, "ast": None},
            }
            if USE_AST:
                cases["small_measured"]["ast"]   = make_ast_features(x_small)
                cases["small_augmented"]["ast"]  = aug_ast
                cases["large_measured"]["ast"]   = make_ast_features(x_pool)

            for case, payload in cases.items():
                yv = payload["y"]
                mu, sd = payload["mu"], payload["sd"]
                # w_c = N / (2 * N_c)
                cw = _safe_class_weights(yv)

                if model_name == "AST":
                    img_train = torch.from_numpy(payload["ast"]).float()
                    img_val   = torch.from_numpy(es_ast).float()
                else:
                    # x_hat = (x - mu) / sd, then bilinear to 160x160.
                    img_train = precompute_images(payload["mel"], mu, sd)
                    img_val   = precompute_images(es_mel, mu, sd)

                m = train_classifier(model_name, img_train,
                                     torch.tensor(yv), img_val, y_es, cw)

                if model_name == "AST":
                    vp = predict_probs(m, thr_ast, is_ast=True)
                    tp = predict_probs(m, test_ast, is_ast=True)
                else:
                    vp = predict_probs(m, thr_mel, mu, sd, is_ast=False)
                    tp = predict_probs(m, test_mel, mu, sd, is_ast=False)

                # t* = argmax_t 0.5*(TPR(t) + TNR(t)) on D_thr.
                t_star, _ = pick_threshold(vp, y_thr)
                met = metrics_at_threshold(tp, y_test, t_star)
                met.update({"model": model_name, "fraction": frac,
                            "case": case, "generator": gen_type})
                all_headline.append(met)

                all_probs.append({
                    "model": model_name, "fraction": frac, "case": case,
                    "threshold": t_star,
                    "test_probs": tp, "test_labels": y_test,
                })

                print(f"  {case:16s} BA={met['balanced_accuracy']:.4f} "
                      f"AUROC={met['auroc']:.4f} thr={t_star:.3f}")

    headline_df = pd.DataFrame(all_headline)
    headline_df.to_csv(out_dir / f"headline_{gen_type}.csv", index=False)

    keep = ["model", "fraction", "case", "generator", "threshold",
            "balanced_accuracy", "auroc", "f1", "mcc", "recall", "specificity"]
    headline_df[keep].to_csv(out_dir / f"summary_{gen_type}.csv", index=False)

    with open(out_dir / f"probs_{gen_type}.pkl", "wb") as f:
        pickle.dump(all_probs, f)

    plot_bars_overall(headline_df, out_dir)
    return headline_df


# ============================================================================
# SECTION 9 — MAIN
# ============================================================================
# Loads the dataset, creates the four splits, calls run_one_generator.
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
    root = download_dataset()
    signals, labels = load_dataset(root)
    idx = np.arange(len(labels))

    # First split: train (0.60) vs tmp (0.40).
    idx_train, idx_tmp = train_test_split(
        idx, test_size=THR_FRACTION + TEST_FRACTION,
        stratify=labels, random_state=SEED)
    # Second split: thr (0.20) vs test (0.20) from tmp.
    idx_thr, idx_test = train_test_split(
        idx_tmp, test_size=TEST_FRACTION / (THR_FRACTION + TEST_FRACTION),
        stratify=labels[idx_tmp], random_state=SEED)
    # Third split: pool (0.85 of train) vs es (0.15 of train).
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
