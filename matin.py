# ============================================================================
# SECTION 0 — IMPORTS
# ============================================================================
# Binds external libraries. No computation.
#
# --- FORMULAS ---
# None. Module bindings only.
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
matplotlib.use("Agg")                     # non-interactive backend (headless)
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=UserWarning)


# --- EXPECTED VERSIONS ---
VERSIONS = {
    "torch":        "2.0.0",              # minimum expected torch version
    "torchvision":  "0.15.0",             # minimum expected torchvision version
    "librosa":      "0.10.0",             # minimum expected librosa version
    "numpy":        "1.24.0",             # minimum expected numpy version
    "pandas":       "2.0.0",              # minimum expected pandas version
    "sklearn":      "1.2.0",              # minimum expected scikit-learn version
    "matplotlib":   "3.7.0",              # minimum expected matplotlib version
    "requests":     "2.28.0",             # minimum expected requests version
}


def _ver_tuple(v):
    """Convert '2.0.1' → (2, 0, 1) for comparison."""
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def check_versions():
    """Print installed versions and warn on mismatch with VERSIONS."""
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
        flag = "OK" if ok else "WARN"
        print(f"  [{flag}] {name:12s} installed={got:12s} expected>={exp}")

    return installed


# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================
# Declares all numeric constants once.
#
# --- FORMULAS ---
#
#   duration          = N_SAMPLES / SR = 20000 / 2000 = 10 s
#   H_in = W_in       = IMAGE_SIZE = 160
#   z ∈ R^{d_z},        d_z = AE_LATENT_DIM = 64
#   VAE loss          L = ‖x − x̂‖² + β·KL + λ‖θ‖²,  β = 0.001, λ = 1e-4
#   dropout           a → mask · a / (1 − ρ),  ρ = AE_DROPOUT = 0.2
#   AST head_dim      = AST_DIM / AST_HEADS = 192 / 3 = 64
#   AST mlp_dim       = AST_MLP_DIM = 2 · AST_DIM = 384
#   |D_small(f)|      = ⌊f · |D_pool|⌋,  f ∈ SMALL_FRACTIONS
#   |D_thr|/|D|       = THR_FRACTION = 0.20
#   |D_test|/|D|      = TEST_FRACTION = 0.20
#   |D_es|/|D_train|  = ES_FRACTION = 0.15
#   |D_val|/|D_small| = VAL_FRACTION_OF_POOL = 0.15
# ============================================================================

SEED = 42                                  # global RNG seed

SR, N_SAMPLES = 2000, 20000                # sample rate (Hz), fixed length = 10 s
IMAGE_SIZE = 160                           # CNN input H = W = 160

AE_EPOCHS = 60                             # VAE max epochs
AE_PATIENCE = 10                           # VAE early-stop patience
AE_LATENT_DIM = 64                         # VAE latent dim d_z = 64
AE_BATCH_SIZE = 32                         # VAE batch size
AE_WEIGHT_DECAY = 1e-4                     # Adam weight decay λ_L2
AE_DROPOUT = 0.2                           # VAE dropout rate ρ_AE

CLASSIFIER_EPOCHS = 40                     # classifier max epochs
CLASSIFIER_PATIENCE = 10                   # classifier early-stop patience
CLASSIFIER_BATCH_SIZE = 32                 # classifier batch size
CLASSIFIER_MODELS = ["GoogLeNet", "AttentionCNN", "AST"]  # model set M

AST_EPOCHS = 20                            # AST max epochs
AST_LR = 2e-4                              # AST learning rate
AST_BATCH_SIZE = 32                        # AST batch size
AST_DIM = 192                              # AST embedding dim d = 192
AST_DEPTH = 6                              # AST transformer layers L = 6
AST_HEADS = 3                              # AST attention heads h = 3
AST_MLP_DIM = 384                          # AST FFN width = 2·d = 384
AST_DROPOUT = 0.1                          # AST dropout rate
AST_PATIENCE = 10                          # AST early-stop patience

SMALL_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.90]  # small-data fractions f

THR_FRACTION = 0.20                        # |D_thr|/|D| = 0.20
TEST_FRACTION = 0.20                       # |D_test|/|D| = 0.20
ES_FRACTION = 0.15                         # |D_es|/|D_train| = 0.15
VAL_FRACTION_OF_POOL = 0.15                # |D_val|/|D_small| = 0.15

DATA_ROOT = Path("data/physionet_challenge_2016")  # dataset root dir
ZIP_PATH  = Path("data/training.zip")              # downloaded zip path
DATA_URL  = ("https://physionet.org/files/"
             "challenge-2016/1.0.0/training.zip")  # source URL

IN_COLAB = os.path.isdir("/content") and os.access("/content", os.W_OK)  # colab check
BASE_OUT = Path("/content/outputs") if IN_COLAB else Path("outputs")    # output dir
BASE_OUT.mkdir(parents=True, exist_ok=True)         # ensure output dir exists

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU if available


def set_all_seeds(seed=SEED):
    random.seed(seed)                          # Python random seed
    np.random.seed(seed)                       # NumPy seed
    torch.manual_seed(seed)                    # PyTorch CPU seed

    if torch.cuda.is_available():              # if CUDA present
        torch.cuda.manual_seed_all(seed)       # PyTorch GPU seed


set_all_seeds(SEED)                            # apply seed
check_versions()                               # print/verify library versions

print("Device:", DEVICE)
print("Base out:", BASE_OUT)


# ============================================================================
# SECTION 2 — DATASET
# ============================================================================
# Downloads PhysioNet 2016, loads WAV + label, preprocesses each recording.
#
# --- FORMULAS ---
#
#   percent           = 100 · dl / L,   L = content-length, dl = bytes so far
#   chunk_size        = 1024 · 1024 = 1,048,576 bytes (1 MiB)
#   label remap       −1 ↦ 0 (normal),  +1 ↦ 1 (abnormal)
#   de-mean           s'(n) = s(n) − (1/T)·Σ_{k=0}^{T−1} s(k)
#   pre-emphasis      s''(n) = s'(n) − α·s'(n−1),  α ≈ 0.97
#   peak norm         s'''(n) = s''(n) / (max_k |s''(k)| + ε),  ε = 1e-8
#   fixed length      T = N_SAMPLES = 20000 = 10 s @ 2000 Hz
#   short pad         if |s| < T: s ← s ⊕ 0_{T−|s|}
#   truncate          if |s| > T: s ← s[0:T]
#   shapes            X ∈ R^{N×T},  y ∈ {0,1}^N
# ============================================================================

def download_dataset():
    data_root, zip_path = Path(DATA_ROOT), Path(ZIP_PATH)  # resolve paths
    data_root.mkdir(parents=True, exist_ok=True)           # create root dir
    zip_path.parent.mkdir(parents=True, exist_ok=True)     # create zip parent dir

    if list(data_root.rglob("*.wav")):                     # already extracted?
        print("Dataset already present, skipping download")
        return str(data_root)                              # early return

    print("Downloading PhysioNet Challenge 2016...")

    r = requests.get(DATA_URL, stream=True, allow_redirects=True,  # streaming GET
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=120)

    if r.status_code != 200:                               # HTTP error?
        raise RuntimeError(f"Download failed HTTP {r.status_code}")

    total = int(r.headers.get("content-length", 0))        # L = content-length (bytes)
    dl = 0                                                 # bytes downloaded so far

    with open(zip_path, "wb") as f:                        # open local zip for writing
        for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MiB chunks
            if not chunk:                                  # empty chunk?
                continue

            f.write(chunk)                                 # write chunk to disk
            dl += len(chunk)                               # update bytes counter

            if total:                                      # progress if length known
                print(f"\r  {100*dl/total:6.2f}%", end="") # percent = 100·dl/L

    print()

    if not zipfile.is_zipfile(zip_path):                   # validate zip
        raise RuntimeError("Downloaded file is not a valid ZIP")

    with zipfile.ZipFile(zip_path, "r") as z:              # open zip
        z.extractall(data_root)                            # extract all files

    wavs = len(list(data_root.rglob("*.wav")))             # count WAV files
    refs = len(list(data_root.rglob("REFERENCE.csv")))     # count reference CSVs
    print("WAV:", wavs, "| REFERENCE:", refs)

    if wavs == 0 or refs == 0:                             # sanity check
        raise RuntimeError("Dataset is missing files after extraction")

    return str(data_root)                                  # return dataset root


def read_labels(root):
    labels = {}                                            # dict: name → label

    for rf in Path(root).rglob("REFERENCE.csv"):           # find all reference CSVs
        with open(rf, "r", encoding="utf-8-sig") as f:     # open CSV (strip BOM)
            for row in csv.reader(f):                      # iterate rows
                if len(row) < 2:                           # malformed row?
                    continue

                name = Path(row[0].strip()).stem           # recording name (no ext)

                try:
                    v = int(float(row[1].strip()))         # parse label as int
                except ValueError:                         # non-numeric?
                    continue

                if v == -1:                                # normal label
                    labels[name] = 0                       # −1 ↦ 0
                elif v == 1:                               # abnormal label
                    labels[name] = 1                       # +1 ↦ 1

    print("Labels:", len(labels),
          "| normal:", sum(v == 0 for v in labels.values()),
          "| abnormal:", sum(v == 1 for v in labels.values()))

    return labels                                          # return label dict


def load_dataset(root):
    labels = read_labels(root)                             # load label map
    sigs, tgts = [], []                                    # signal & target lists

    for wav in sorted(Path(root).rglob("*.wav")):          # iterate WAVs deterministically
        name = wav.stem                                    # recording name

        if name not in labels:                             # unlabeled?
            continue

        s, _ = librosa.load(wav, sr=SR, mono=True)         # load + resample to 2000 Hz

        s = s - np.mean(s)                                 # de-mean: s'(n) = s(n) − μ
        s = librosa.effects.preemphasis(s)                 # pre-emphasis: s(n) − α·s(n−1)
        s = s / (np.max(np.abs(s)) + 1e-8)                 # peak norm: /(max|s| + ε)

        s = s[:N_SAMPLES]                                  # truncate to T = 20000

        if len(s) < N_SAMPLES:                             # too short?
            s = np.pad(s, (0, N_SAMPLES - len(s)))         # zero-pad to T

        sigs.append(s.astype(np.float32))                  # store float32 signal
        tgts.append(labels[name])                          # store label

    sigs = np.asarray(sigs, dtype=np.float32)              # X ∈ R^{N×T}
    tgts = np.asarray(tgts, dtype=np.int64)                # y ∈ {0,1}^N

    if len(sigs) == 0:                                     # empty dataset?
        raise RuntimeError("No labelled records found")

    print("Recordings:", len(sigs))
    return sigs, tgts                                      # return (X, y)


# ============================================================================
# SECTION 3 — FEATURES
# ============================================================================
# Converts each raw 1-D signal into:
#   - Mel dB spectrogram for the CNNs → 3×160×160 image
#   - AST mel patch grid for the transformer → 1×96×28
#
# --- FORMULAS ---
#
#   CNN mel           M(t, m) = Σ_f |STFT(s)(t, f)|² · B(f, m)
#   dB                dB(t, m) = 10 · log₁₀( M(t, m) / max M )
#   time pad          T* = max_i T_i; if T_i < T*: edge-replicate (T* − T_i) cols
#   channel           M^{N×64×T*} → X^{N×1×64×T*} → X^{N×3×64×T*}  (repeat ×3)
#   pool z-score      x̂ = (x − μ) / σ,  μ = mean(M_small), σ = std(M_small) + 1e-8
#   bilinear          X^{N×3×64×T*} → X^{N×3×160×160}
#   AST window        win_len = 4·SR = 4·2000 = 8000 samples (4 s)
#   AST mel           A(t, m) = mel(w),  n_fft = 1024, hop = 256, 96 mels, [25,800] Hz
#   AST dB            dB_A(t, m) = 10 · log₁₀( A(t, m) / max A )
#   AST frames        T_A < 28 → edge-pad to 28;  T_A > 28 → crop to first 28
#   per-sample        Ā(t, m) = (A(t, m) − μ_A) / (σ_A + ε)
#   AST output        (N, 1, 96, 28)
# ============================================================================

def _mel(s):
    m = librosa.feature.melspectrogram(                    # compute mel spectrogram
        y=s, sr=SR, n_fft=256, hop_length=64,              # FFT=256, hop=64
        n_mels=64, fmin=20, fmax=1000)                     # 64 mels, 20–1000 Hz

    return librosa.power_to_db(m, ref=np.max).astype(np.float32)  # dB scale, float32


def make_features(signals):
    if len(signals) == 0:                                  # empty batch?
        return np.zeros((0, 64, 1), dtype=np.float32)      # return empty shape

    mels = [_mel(s) for s in signals]                      # mel per signal
    max_w = max(a.shape[1] for a in mels)                  # T* = max_i T_i

    padded = [np.pad(a, ((0, 0), (0, max_w - a.shape[1])), mode="edge")  # edge-pad
              if a.shape[1] < max_w else a for a in mels]  # keep if already max

    return np.asarray(padded, dtype=np.float32)            # M ∈ R^{N×64×T*}


def precompute_images(mel, mu, sd):
    x = torch.from_numpy(np.asarray(mel)[:, None]).float()  # add channel dim → (N,1,64,T*)
    x = x.repeat(1, 3, 1, 1)                                # repeat to 3 channels → (N,3,64,T*)
    x = (x - mu) / sd                                       # z-score: x̂ = (x−μ)/σ

    return F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE),  # bilinear resize
                         mode="bilinear", align_corners=False)  # → (N,3,160,160)


def make_ast_features(signals):
    if len(signals) == 0:                                  # empty batch?
        return np.zeros((0, 1, 96, 28), dtype=np.float32)  # return empty shape

    win_len = 4 * SR                                       # 4 s window = 8000 samples
    out = []                                               # output list

    for s in signals:                                      # per signal
        w = s[:win_len]                                    # take first 4 s

        m = librosa.feature.melspectrogram(                # AST mel spectrogram
            y=w, sr=SR, n_fft=1024, hop_length=256,        # FFT=1024, hop=256
            n_mels=96, fmin=25, fmax=800)                  # 96 mels, 25–800 Hz

        m = librosa.power_to_db(m, ref=np.max)             # dB scale

        if m.shape[1] < 28:                                # too few frames?
            m = np.pad(m, ((0, 0), (0, 28 - m.shape[1])), mode="edge")  # edge-pad
        elif m.shape[1] > 28:                              # too many frames?
            m = m[:, :28]                                  # crop to first 28

        m = (m - m.mean()) / (m.std() + 1e-8)              # per-sample z-score
        out.append(m.astype(np.float32))                   # store float32

    return np.stack(out)[:, None, :, :].astype(np.float32)  # A ∈ R^{N×1×96×28}


# ============================================================================
# SECTION 4 — VAE GENERATOR
# ============================================================================
# Trains one VAE per class on the small real data, then samples synthetic
# signals from the aggregated posterior.
#
# --- FORMULAS ---
#
#   encoder           h₁ = xW₁ᵀ + b₁, a₁ = ReLU(h₁), dropout
#                     h₂ = a₁W₂ᵀ + b₂, a₂ = ReLU(h₂), dropout
#                     μ_φ(x)      = a₂W_μ + b_μ
#                     log σ²_φ(x) = a₂W_{logσ²} + b_{logσ²}
#   reparam           z = μ_φ(x) + σ_φ(x) ⊙ ε,  ε ∼ N(0, I),  σ = exp(½·log σ²)
#                     ∂z/∂μ = 1,  ∂z/∂σ = ε
#   decoder           g₁ = zU₁ᵀ+c₁, b₁ = ReLU(g₁), dropout
#                     g₂ = b₁U₂ᵀ+c₂, b₂ = ReLU(g₂), dropout
#                     g₃ = b₂U₃ᵀ+c₃, x̂ = tanh(g₃) ∈ [−1, 1]
#   KL                KL(N(μ,σ²) ‖ N(0,I)) = −½ Σ_j (1 + log σ²_j − μ²_j − σ²_j)
#   loss              L = E[‖x − x̂‖²] + β·KL,  β = 0.001
#   LR schedule       η ← η·0.5 if val loss plateaus for 5 epochs
#   early stop        if vloss < best − 1e-4: best=vloss; bad=0
#                     else bad += 1; if bad ≥ 10: stop
#   agg post          μ̄ = (1/N_src)·Σ_i μ_φ(x_i)
#                     σ̄ = max( (1/N_src)·Σ_i σ_φ(x_i), 1e-3 )
#   new sample        z_new = μ̄ + σ̄ ⊙ ε,  x_new = decoder_θ(z_new)
#   shapes            x ∈ R^{D_in}, D_in = 20000;  z ∈ R^{d_z}, d_z = 64
# ============================================================================

class VAE(nn.Module):
    def __init__(self, n_in, latent=AE_LATENT_DIM, dropout=AE_DROPOUT):
        super().__init__()                                 # init nn.Module
        self.n_in = n_in                                   # input dim D_in = 20000
        self.latent_dim = latent                           # latent dim d_z = 64

        self.encoder = nn.Sequential(                      # encoder MLP
            nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(dropout),  # h₁, ReLU, dropout
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout))   # h₂, ReLU, dropout

        self.mean   = nn.Linear(256, latent)               # μ_φ(x) head
        self.logvar = nn.Linear(256, latent)               # log σ²_φ(x) head

        self.decoder = nn.Sequential(                      # decoder MLP
            nn.Linear(latent, 256), nn.ReLU(), nn.Dropout(dropout),  # g₁, ReLU, dropout
            nn.Linear(256, 256),    nn.ReLU(), nn.Dropout(dropout),  # g₂, ReLU, dropout
            nn.Linear(256, n_in),   nn.Tanh())             # g₃, x̂ = tanh(g₃)

    def encode(self, x):
        h = self.encoder(x)                                # h = Encoder(x)
        return self.mean(h), self.logvar(h)                # (μ, log σ²)

    def reparameterize(self, mu, lv):
        return mu + torch.randn_like(lv) * torch.exp(0.5 * lv)  # z = μ + σ⊙ε

    def decode(self, z):
        return self.decoder(z)                             # x̂ = decoder(z)

    def forward(self, x):
        mu, lv = self.encode(x)                            # (μ, lv) = Encode(x)
        z = self.reparameterize(mu, lv)                    # z = μ + σ⊙ε
        return self.decode(z), mu, lv                      # (x̂, μ, lv)


def train_generator(x, x_val=None, gen_type="vae"):
    set_all_seeds(SEED)                                    # seed RNGs

    if len(x) == 0:                                        # empty input?
        raise ValueError(f"train_generator: empty x for {gen_type}")

    loader = DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32)),  # dataset
                        batch_size=AE_BATCH_SIZE, shuffle=True)  # batches of 32

    has_val = x_val is not None and len(x_val) > 0         # validation provided?
    xv = torch.tensor(x_val, dtype=torch.float32).to(DEVICE) if has_val else None

    model = VAE(x.shape[1]).to(DEVICE)                     # build VAE on device
    opt = torch.optim.Adam(model.parameters(), lr=1e-3,    # Adam optimizer
                           weight_decay=AE_WEIGHT_DECAY)   # L2 weight decay λ
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(    # LR scheduler
        opt, mode="min", factor=0.5, patience=5)           # halve LR if plateau

    best_state, best_val, bad = None, float("inf"), 0      # best model, best val, counter
    model.train()                                          # training mode (dropout ON)

    for ep in range(AE_EPOCHS):                            # loop over epochs
        running = 0.0                                      # cumulative loss

        for (xb,) in loader:                               # loop over batches
            xb = xb.to(DEVICE)                             # batch to device
            opt.zero_grad()                                # zero gradients

            r, mu, lv = model(xb)                          # forward: (x̂, μ, lv)

            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())  # KL closed form
            loss = torch.mean((r - xb) ** 2) + 0.001 * kl  # L = MSE + β·KL, β = 0.001

            loss.backward()                                # backprop
            opt.step()                                     # optimizer step
            running += loss.item()                         # accumulate loss

        if has_val:                                        # validation branch
            model.eval()                                   # eval mode (dropout OFF)

            with torch.no_grad():                          # no gradients
                r, mu, lv = model(xv)                      # forward on val
                kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())  # val KL
                vloss = (torch.mean((r - xv) ** 2) + 0.001 * kl).item()  # val loss

            model.train()                                  # back to training
            sched.step(vloss)                              # update LR schedule

            if vloss < best_val - 1e-4:                    # improved?
                best_val = vloss                           # update best
                bad = 0                                    # reset counter
                best_state = {k: v.detach().cpu().clone()  # snapshot weights
                              for k, v in model.state_dict().items()}
            else:
                bad += 1                                   # no improvement
                if bad >= AE_PATIENCE:                     # patience exceeded?
                    print(f"  {gen_type}: early stop at epoch {ep+1}")
                    break                                  # stop training

        if (ep + 1) % 10 == 0:                             # log every 10 epochs
            print(f"  {gen_type} ep {ep+1} loss={running/len(loader):.4f}"
                  + (f" val={best_val:.4f}" if has_val else ""))

    if best_state is not None:                             # restore best weights
        model.load_state_dict(best_state)

    return model                                           # return trained VAE


def generate_data(generator, source, n):
    if n <= 0:                                             # nothing to generate?
        return np.zeros((0, N_SAMPLES), dtype=np.float32)  # empty array

    generator.eval()                                       # eval mode (dropout OFF)
    out = []                                               # output list

    with torch.no_grad():                                  # no gradients
        src = torch.tensor(source, dtype=torch.float32).to(DEVICE)  # source on device
        mu, lv = generator.encode(src)                     # encode all source samples
        sigma = torch.exp(0.5 * lv)                        # σ = exp(½·lv)
        mu_mean = mu.mean(0)                               # μ̄ = mean_i(μ_i)
        sigma_mean = torch.clamp(sigma.mean(0), min=1e-3)  # σ̄ = max(mean_i σ_i, 1e-3)

        for _ in range(n):                                 # generate n samples
            z = mu_mean + sigma_mean * torch.randn_like(mu_mean)  # z_new = μ̄ + σ̄⊙ε
            x_hat = generator.decode(z.unsqueeze(0))       # x_new = decoder(z_new)
            out.append(x_hat.cpu().numpy()[0])             # store numpy row

    return np.asarray(out, dtype=np.float32)               # S ∈ R^{n×T}


# ============================================================================
# SECTION 5 — CLASSIFIERS
# ============================================================================
# Defines three classifiers and their shared training loop.
#
# --- FORMULAS ---
#
#   SE attention      s_c = (1/(HW))·Σ_{h,w} x_{c,h,w}
#                     a = σ(W₂ · ReLU(W₁ · s)),  W₁ ∈ R^{(C/r)×C}, W₂ ∈ R^{C×(C/r)}
#                     x' = x ⊙ a
#   GoogLeNet         f = F_backbone(x) ∈ R^{B×1024×h×w}
#                     logits = Dropout(GAP(f ⊙ a(f)))·W_fcᵀ + b_fc ∈ R^{B×2}
#   AST patches       n_patches = (96/16)·(28/4) = 6·7 = 42
#                     (B,1,96,28) → (B,1,6,7,16,4) → (B,42,64)
#   patch embed       t_p = W_p·flat(patch_p) + b_p ∈ R^{d},  d = 192
#   AST sequence      seq = [CLS; t_1; …; t_42] + E_pos ∈ R^{B×43×192}
#   transformer       h = TransformerEncoder(seq; L=6, h=3, mlp_dim=384)
#   AST head          logits = LayerNorm(h[:,0])·W_headᵀ + b_head ∈ R^{B×2}
#   probability       p(x) = softmax(f_θ(x))_1 = e^{z_1}/(e^{z_0} + e^{z_1})
#   class weights     w_c = N / (2·N_c),  N = N_0 + N_1
#                     guarantee Σ_c w_c·N_c/N = 1
#   weighted CE       L_CE(θ) = −(1/N)·Σ_i w_{y_i}·log softmax(f_θ(x_i))_{y_i}
#   LR / ES           η ← η·0.5 if AUROC plateaus
#                     if AUROC > best + 1e-4: reset bad; else bad += 1; bad ≥ p → stop
# ============================================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()                                 # init nn.Module
        hidden = max(1, channels // reduction)             # hidden = max(1, C/r) = 64

        self.fc = nn.Sequential(                           # SE MLP
            nn.Linear(channels, hidden, bias=False),       # W₁: C → C/r
            nn.ReLU(inplace=True),                         # ReLU
            nn.Linear(hidden, channels, bias=False),       # W₂: C/r → C
            nn.Sigmoid())                                  # σ gate ∈ (0,1)

    def forward(self, x):
        b, c, _, _ = x.size()                              # (B, C, H, W)
        w = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)   # GAP → SE → reshape
        return x * w                                       # x' = x ⊙ a


class GoogLeNetWithAttention(nn.Module):
    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()                                 # init nn.Module

        b = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,  # pretrained backbone
                             aux_logits=True)              # aux logits for weights

        self.features = nn.Sequential(                     # backbone layers
            b.conv1, b.maxpool1, b.conv2, b.conv3, b.maxpool2,  # stem
            b.inception3a, b.inception3b, b.maxpool3,      # inception 3
            b.inception4a, b.inception4b, b.inception4c,   # inception 4
            b.inception4d, b.inception4e, b.maxpool4,      # inception 4
            b.inception5a, b.inception5b)                  # inception 5

        self.attn    = ChannelAttention(1024)              # SE attention on 1024 ch
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))        # GAP → (B,1024,1,1)
        self.dropout = nn.Dropout(dropout)                 # dropout ρ = 0.4
        self.fc      = nn.Linear(1024, num_classes)        # classifier head

    def forward(self, x):
        x = self.features(x)                               # f = F_backbone(x)
        x = self.attn(x)                                   # f' = f ⊙ a(f)
        x = self.avgpool(x)                                # f'' = GAP(f')

        return self.fc(self.dropout(torch.flatten(x, 1)))  # logits ∈ R^{B×2}


class AST(nn.Module):
    def __init__(self, n_classes=2, n_mels=96, n_frames=28,
                 patch_h=16, patch_w=4, dim=AST_DIM, depth=AST_DEPTH,
                 n_heads=AST_HEADS, mlp_dim=AST_MLP_DIM, dropout=AST_DROPOUT):
        super().__init__()                                 # init nn.Module

        assert n_mels % patch_h == 0                       # 96 mod 16 = 0
        assert n_frames % patch_w == 0                     # 28 mod 4 = 0

        self.patch_h, self.patch_w = patch_h, patch_w      # patch sizes

        n_patches = (n_mels // patch_h) * (n_frames // patch_w)  # 6·7 = 42
        self.n_patches = n_patches                         # store n_patches

        self.patch_embed = nn.Linear(patch_h * patch_w, dim)  # 64 → 192
        self.cls_token   = nn.Parameter(torch.randn(1, 1, dim) * 0.02)  # [CLS] token
        self.pos_embed   = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)  # pos emb

        encoder_layer = nn.TransformerEncoderLayer(        # one transformer layer
            d_model=dim, nhead=n_heads, dim_feedforward=mlp_dim,  # d=192, h=3, FFN=384
            dropout=dropout, activation="gelu", batch_first=True,  # GELU, batch-first
            norm_first=True)                               # pre-LN

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)  # L=6
        self.norm = nn.LayerNorm(dim)                      # final LayerNorm
        self.head = nn.Linear(dim, n_classes)              # classifier head

    def forward(self, x):
        B = x.shape[0]                                     # batch size

        x = x.unfold(2, self.patch_h, self.patch_h) \
             .unfold(3, self.patch_w, self.patch_w)        # split into patches
        # (B,1,96,28) → (B,1,6,7,16,4)

        x = x.contiguous().view(B, 1, self.n_patches,
                                self.patch_h * self.patch_w).squeeze(1)  # → (B,42,64)

        x = self.patch_embed(x)                            # t_p = W_p·flat(patch) + b_p
        cls = self.cls_token.expand(B, -1, -1)             # [CLS] repeated B times
        x = torch.cat([cls, x], dim=1) + self.pos_embed    # seq = [CLS; patches] + E_pos

        x = self.transformer(x)                            # h = Transformer(seq)
        x = self.norm(x[:, 0])                             # h_[CLS] = LN(h[:,0])

        return self.head(x)                                # logits ∈ R^{B×2}


def create_model(name):
    if name == "GoogLeNet":                                # plain GoogLeNet
        m = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,  # pretrained
                             aux_logits=True)              # aux logits for weights
        m.fc = nn.Linear(m.fc.in_features, 2)              # replace head: 1024 → 2
        m.aux_logits = False                               # disable aux at forward

    elif name == "AttentionCNN":                           # GoogLeNet + SE
        m = GoogLeNetWithAttention(2)

    elif name == "AST":                                    # Audio Spectrogram Transformer
        m = AST(2)

    else:
        raise ValueError(name)                             # unknown model

    return m.to(DEVICE)                                    # move to device


def _probs(model, img):
    model.eval()                                           # eval mode (dropout OFF)

    with torch.inference_mode():                           # no grad tracking
        return torch.softmax(model(img.to(DEVICE)), dim=1)[:, 1].cpu().numpy()  # p(y=1)


def _safe_class_weights(y):
    counts = np.bincount(y, minlength=2).astype(np.float32)  # N_c per class

    if counts[0] == 0 or counts[1] == 0:                   # missing class?
        return [1.0, 1.0]                                  # fallback equal weights

    counts = np.maximum(counts, 1.0)                       # avoid division by 0
    return (counts.sum() / (2.0 * counts)).tolist()        # w_c = N/(2·N_c)


def train_classifier(name, img_train, y_train, img_val=None, y_val=None,
                     class_weights=None):
    set_all_seeds(SEED)                                    # seed RNGs

    if len(img_train) == 0:                                # empty input?
        raise ValueError(f"train_classifier: empty img_train for {name}")

    if name == "AST":                                      # AST hyperparams
        epochs, lr, bs, patience = AST_EPOCHS, AST_LR, AST_BATCH_SIZE, AST_PATIENCE
    else:                                                  # CNN hyperparams
        epochs, bs, patience = CLASSIFIER_EPOCHS, CLASSIFIER_BATCH_SIZE, CLASSIFIER_PATIENCE
        lr = 1e-3 if name == "AttentionCNN" else 1e-4      # AttentionCNN uses 1e-3

    loader = DataLoader(TensorDataset(img_train, torch.tensor(y_train)),  # dataset
                        batch_size=bs, shuffle=True)       # shuffled batches

    model = create_model(name)                             # build model
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)  # Adam + L2
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(    # LR scheduler
        opt, mode="max", factor=0.5, patience=5)           # halve LR if plateau

    cw = (torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)  # weights on device
          if class_weights is not None else None)          # or None

    crit = nn.CrossEntropyLoss(weight=cw)                  # weighted cross-entropy

    best_state, best_score, bad = None, -float("inf"), 0   # best model, best AUROC, counter
    use_es = img_val is not None and y_val is not None     # early-stop enabled?
    model.train()                                          # training mode (dropout ON)

    for ep in range(epochs):                               # loop over epochs
        for xb, yb in loader:                              # loop over batches
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)          # batch to device
            opt.zero_grad()                                # zero gradients

            loss = crit(model(xb), yb)                     # L = cross-entropy
            loss.backward()                                # backprop
            opt.step()                                     # optimizer step

        if use_es:                                         # validation branch
            vp = _probs(model, img_val)                    # p(y=1) on val

            try:
                score = roc_auc_score(y_val, vp)           # val AUROC
            except ValueError:                             # single-class val?
                score = 0.5                                # fallback 0.5

            sched.step(score)                              # update LR schedule

            if score > best_score + 1e-4:                  # improved?
                best_score = score                         # update best
                bad = 0                                    # reset counter
                best_state = {k: v.detach().cpu().clone()  # snapshot weights
                              for k, v in model.state_dict().items()}
            else:
                bad += 1                                   # no improvement
                if bad >= patience:                        # patience exceeded?
                    print(f"    {name}: early stop at epoch {ep+1} "
                          f"(val AUC={best_score:.4f})")
                    break                                  # stop training

    if best_state is not None:                             # restore best weights
        model.load_state_dict(best_state)

    return model                                           # return trained model


def predict_probs(model, features, mu=None, sd=None, is_ast=False):
    if is_ast:                                             # AST features?
        x = torch.from_numpy(np.asarray(features)).float() # (B,1,96,28)
    else:                                                  # CNN features?
        x = precompute_images(features, mu, sd)            # (B,3,160,160)

    return _probs(model, x)                                # p(y=1)


# ============================================================================
# SECTION 6 — METRICS AND THRESHOLD SELECTION
# ============================================================================
# Picks a decision threshold t* on D_thr, then computes all metrics on D_test
# at that fixed t*.
#
# --- FORMULAS ---
#
#   decision          ŷ_i = 1[ p_i ≥ t ]
#   grid              T_grid = linspace(0.01, 0.99, 197) = {0.01, 0.015, …, 0.99}
#   objective         B(t) = ½ ( TPR(t) + TNR(t) )
#                     TPR(t) = TP/(TP+FN),  TNR(t) = TN/(TN+FP)
#   selection         t* = argmax_{t ∈ T_grid} B(t)
#   confusion         TN = |{ŷ=0 ∧ y=0}|, FP = |{ŷ=1 ∧ y=0}|
#                     FN = |{ŷ=0 ∧ y=1}|, TP = |{ŷ=1 ∧ y=1}|
#   metrics           Accuracy     = (TP+TN)/(TP+TN+FP+FN)
#                     Balanced acc = ½(TPR+TNR)
#                     Precision    = TP/(TP+FP)
#                     Recall (TPR) = TP/(TP+FN)
#                     Specificity  = TN/(TN+FP)
#                     F1           = 2PR/(P+R)
#                     F2           = 5PR/(4P+R)
#                     MCC          = (TP·TN−FP·FN)/√((TP+FP)(TP+FN)(TN+FP)(TN+FN))
#                     Kappa        = (p_o − p_e)/(1 − p_e)
#                     AUROC        = ∫ TPR d(FPR) = P(p(x⁺) > p(x⁻))
#                     PR-AUC       = ∫ P d(R)
#                     Brier        = (1/N)Σ(p_i − y_i)²
#                     NLL          = −(1/N)Σ[ y log p + (1−y) log(1−p) ]
# ============================================================================

def pick_threshold(probs, y):
    grid = np.linspace(0.01, 0.99, 197)                    # T_grid = 197 points
    scores = [balanced_accuracy_score(y, probs >= t) for t in grid]  # B(t) per t
    i = int(np.argmax(scores))                             # t* index = argmax B(t)

    return float(grid[i]), float(scores[i])                # (t*, B(t*))


def metrics_at_threshold(probs, y, t):
    pred = (probs >= t).astype(int)                        # ŷ_i = 1[p_i ≥ t]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()  # (TN,FP,FN,TP)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0        # Specificity = TN/(TN+FP)

    return {
        "threshold":         t,                            # t*
        "accuracy":          accuracy_score(y, pred),      # Acc = (TP+TN)/N
        "balanced_accuracy": balanced_accuracy_score(y, pred),  # BA = ½(TPR+TNR)
        "precision":         precision_score(y, pred, zero_division=0),  # TP/(TP+FP)
        "recall":            recall_score(y, pred, zero_division=0),     # TP/(TP+FN)
        "specificity":       spec,                         # TN/(TN+FP)
        "f1":                f1_score(y, pred, zero_division=0),         # 2PR/(P+R)
        "f2":                fbeta_score(y, pred, beta=2, zero_division=0),  # 5PR/(4P+R)
        "mcc":               matthews_corrcoef(y, pred),   # MCC
        "kappa":             cohen_kappa_score(y, pred),   # Cohen's κ
        "auroc":             roc_auc_score(y, probs),      # AUROC
        "pr_auc":            average_precision_score(y, probs),  # PR-AUC
        "brier":             brier_score_loss(y, probs),   # Brier score
        "nll":               log_loss(y, np.clip(probs, 1e-9, 1 - 1e-9)),  # NLL
    }


# ============================================================================
# SECTION 7 — FIGURE PLOTTING
# ============================================================================
# Builds the bars_overall_* figures: one panel per classifier, one bar per
# (fraction, regime).
#
# --- FORMULAS ---
#
#   bar position      bar_pos(k, i) = x_k + (i − 1)·w
#                     x_k = k, k = 0..8, i ∈ {0,1,2}, w = 0.27
#                     → i=0: x_k − w (red) | i=1: x_k (green) | i=2: x_k + w (blue)
#   ticks             tick_k = x_k = k
#   bar height        h(k, i, met) = mean over runs of met(fraction_k, regime_i)
#   y-axis            0 ≤ y ≤ 1.05
#   subplot grid      n_rows = 1, n_cols = |M| = 3
#                     figsize = (5.5·|M|, 4.2) = (16.5, 4.2) inches
#   export            PNG dpi = 300, PDF vector, bbox = "tight"
#   metric set        metrics_list = {balanced_accuracy, auroc, f1, mcc}
# ============================================================================

CASE_COLORS = {"small_measured":  "#d62728",              # red
               "small_augmented": "#2ca02c",              # green
               "large_measured":  "#1f77b4"}              # blue

CASE_LABELS = {"small_measured":  "Small (measured)",     # legend label
               "small_augmented": "Small + VAE",          # legend label
               "large_measured":  "Large (measured)"}     # legend label

plt.rcParams.update({"font.size": 10,                     # base font size
                     "axes.titlesize": 11,                # title font size
                     "axes.grid": True,                   # enable grid
                     "grid.alpha": 0.3,                   # grid transparency
                     "savefig.dpi": 300,                  # PNG dpi = 300
                     "savefig.bbox": "tight"})            # tight bounding box


def save_fig(fig, out_dir, name):
    fig.savefig(Path(out_dir) / f"{name}.png")            # save raster PNG
    fig.savefig(Path(out_dir) / f"{name}.pdf")            # save vector PDF


def plot_bars_overall(headline_df, fig_dir):
    metrics_list = ["balanced_accuracy", "auroc", "f1", "mcc"]  # metrics to plot
    models_list  = list(headline_df["model"].unique())    # unique models

    for metric in metrics_list:                           # one figure per metric
        fig, axes = plt.subplots(1, len(models_list),     # 1 row, |M| cols
                                 figsize=(5.5 * len(models_list), 4.2),  # figure size
                                 sharey=True)             # shared y-axis

        if len(models_list) == 1:                         # single subplot?
            axes = [axes]                                 # wrap in list

        for ax, mn in zip(axes, models_list):             # one panel per model
            sub = headline_df[headline_df["model"] == mn] # filter by model
            x = np.arange(len(SMALL_FRACTIONS))           # x_k = k, k = 0..8
            w = 0.27                                      # bar width

            for i, case in enumerate(["small_measured",   # i = 0: red
                                      "small_augmented",  # i = 1: green
                                      "large_measured"]): # i = 2: blue

                vals = [sub[(sub["fraction"] == f) &      # filter fraction
                            (sub["case"] == case)][metric].mean()  # mean metric
                        for f in SMALL_FRACTIONS]         # one bar per fraction

                ax.bar(x + (i - 1) * w, vals, w,          # bar_pos = x_k + (i−1)w
                       color=CASE_COLORS[case], label=CASE_LABELS[case])  # color/label

            ax.set_xticks(x)                              # tick positions = k
            ax.set_xticklabels([f"{f:.1f}" for f in SMALL_FRACTIONS])  # tick labels
            ax.set_ylim(0, 1.05)                          # y ∈ [0, 1.05]
            ax.set_title(mn)                              # panel title = model
            ax.set_xlabel("Small-data fraction f")        # x-axis label
            ax.set_ylabel(metric)                         # y-axis label

        axes[-1].legend(loc="lower right", fontsize=8)    # legend on last panel
        fig.tight_layout()                                # adjust layout

        save_fig(fig, fig_dir, f"bars_overall_{metric}")  # save PNG + PDF
        plt.close(fig)                                    # free memory


# ============================================================================
# SECTION 8 — EXPERIMENT RUNNER
# ============================================================================
# Orchestrates the grid: for each classifier × fraction:
#   1. Carve D_small out of D_pool.
#   2. Train a VAE per class on D_small.
#   3. Generate n_needed = |D_pool| − |D_small| synthetic signals.
#   4. Build D_aug = D_small ∪ D_synth.
#   5. For each of the three regimes:
#        a. Train the classifier.
#        b. Pick t* on D_thr.
#        c. Compute all metrics on D_test.
#   6. Append three rows to headline_df.
#
# --- FORMULAS ---
#
#   small split       |D_small(f)| = ⌊f · |D_pool|⌋
#   VAE val split     |D_val| = 0.15 · |D_small|
#   synthetic         n_needed = |D_pool| − |D_small|
#                     n_each   = ⌊n_needed / 2⌋
#   augmented         |D_aug| = |D_small| + n_needed = |D_pool|
#   z-score           μ = mean(M_small),  σ = std(M_small) + 1e-8
#   threshold         t* = argmax_t ½(TPR(t) + TNR(t))  on D_thr
#   class weights     w_c = N / (2·N_c)
# ============================================================================

def run_one_generator(gen_type, signals, labels, idx_thr, idx_test,
                      idx_pool_main, idx_es):
    out_dir = BASE_OUT / gen_type                         # output dir per generator
    out_dir.mkdir(parents=True, exist_ok=True)            # ensure dir exists

    x_thr,  y_thr  = signals[idx_thr],  labels[idx_thr]   # D_thr
    x_test, y_test = signals[idx_test], labels[idx_test]  # D_test
    x_pool, y_pool = signals[idx_pool_main], labels[idx_pool_main]  # D_pool
    x_es,   y_es   = signals[idx_es],   labels[idx_es]    # D_es

    thr_mel = make_features(x_thr)                        # M_thr (CNN features)
    USE_AST = "AST" in CLASSIFIER_MODELS                  # AST in model set?
    thr_ast = make_ast_features(x_thr) if USE_AST else None  # A_thr (AST features)

    all_headline = []                                     # results accumulator
    completed_runs = set()                                # (model, frac) done set

    for model_name in CLASSIFIER_MODELS:                  # loop over models
        for frac in SMALL_FRACTIONS:                      # loop over fractions
            run_key = (model_name, frac)                  # unique run key

            if run_key in completed_runs:                 # already done?
                continue

            small_idx, _ = train_test_split(              # stratified subsample
                np.arange(len(y_pool)), test_size=1.0 - frac,  # keep fraction frac
                stratify=y_pool, random_state=SEED)       # stratify by label

            x_small, y_small = x_pool[small_idx], y_pool[small_idx]  # D_small

            small_mel = make_features(x_small)            # M_small
            sm_mu = small_mel.mean()                      # μ = mean(M_small)
            sm_sd = small_mel.std() + 1e-8                # σ = std(M_small) + ε

            tr, v = train_test_split(                     # train/val split of D_small
                small_idx, test_size=VAL_FRACTION_OF_POOL,  # |D_val| = 0.15·|D_small|
                stratify=y_small, random_state=SEED)      # stratify

            n_needed = len(x_pool) - len(x_small)         # |D_pool| − |D_small|

            gens = {c: train_generator(x_small[y_small == c],  # VAE per class c
                                       x_small[y_small == c][:max(1, int(0.15*len(x_small)))],  # val slice
                                       gen_type) for c in (0, 1)}  # c ∈ {0,1}

            n_each = n_needed // 2                        # ⌊n_needed/2⌋

            px = [generate_data(gens[c], x_small[y_small == c], n_each)  # S_c
                  for c in (0, 1)]                        # per class

            synth_x = np.concatenate(px)                  # S = S_0 ∪ S_1

            if n_needed % 2 == 1:                         # odd n_needed?
                synth_x = np.concatenate(
                    [synth_x, generate_data(gens[0], x_small[y_small == 0], 1)])  # one extra

            synth_y = np.concatenate([np.full(n_each, 0),  # labels for S_0
                                      np.full(n_each, 1),  # labels for S_1
                                      np.zeros(n_needed % 2, dtype=int)])  # extra class 0

            x_aug = np.concatenate([x_small, synth_x])    # X_aug = X_small ∪ S
            y_aug = np.concatenate([y_small, synth_y])    # y_aug = y_small ∪ y_synth

            cases = {                                     # three regimes
                "small_measured":  (small_mel, y_small, sm_mu, sm_sd),  # small real
                "small_augmented": (make_features(x_aug), y_aug, sm_mu, sm_sd),  # small + VAE
                "large_measured":  (make_features(x_pool), y_pool,  # large real
                                    make_features(x_pool).mean(),   # μ of large
                                    make_features(x_pool).std() + 1e-8),  # σ of large
            }

            tensor_cache = {c: precompute_images(cases[c][0],  # precompute CNN images
                                                 cases[c][2],  # μ
                                                 cases[c][3])  # σ
                            for c in cases}               # per regime

            models_dict, sel_thr = {}, {}                 # trained models, thresholds

            for case, (feat, yv, mu, sd) in cases.items():  # loop over regimes
                cw = _safe_class_weights(yv)              # w_c = N/(2·N_c)

                if model_name == "AST":                   # AST branch
                    img_train = torch.from_numpy(
                        make_ast_features(
                            x_small if case == "small_measured"  # small real
                            else (x_aug if case == "small_augmented"  # small + VAE
                                  else x_pool))       # large real
                    ).float()                             # A_train ∈ R^{N×1×96×28}

                    img_val = torch.from_numpy(
                        make_ast_features(x_es)).float()  # A_val ∈ R^{N_es×1×96×28}

                    y_val_es = y_es                       # val labels

                else:                                     # CNN branch
                    img_train = tensor_cache[case]        # cached CNN images
                    img_val = precompute_images(make_features(x_es), mu, sd)  # val images
                    y_val_es = y_es                       # val labels

                m = train_classifier(model_name, img_train,  # train classifier
                                     torch.tensor(yv), img_val, y_val_es, cw)

                models_dict[case] = m                     # store trained model

                if model_name == "AST":                   # AST threshold
                    vp = predict_probs(m, thr_ast, is_ast=True)  # p_thr
                else:                                     # CNN threshold
                    vp = predict_probs(m, thr_mel, mu, sd, is_ast=False)  # p_thr

                sel_thr[case] = pick_threshold(vp, y_thr)  # t* = argmax B(t)

                if model_name == "AST":                   # AST test predictions
                    p = predict_probs(m, make_ast_features(x_test), is_ast=True)
                else:                                     # CNN test predictions
                    p = predict_probs(m, make_features(x_test), mu, sd)

                met = metrics_at_threshold(p, y_test, sel_thr[case][0])  # metrics at t*

                met.update({"model": model_name, "fraction": frac,  # attach metadata
                            "case": case, "generator": gen_type})

                all_headline.append(met)                  # accumulate result row

            completed_runs.add(run_key)                   # mark run done

    headline_df = pd.DataFrame(all_headline)              # results → DataFrame
    headline_df.to_csv(out_dir / f"headline_{gen_type}.csv", index=False)  # full CSV

    keep = ["model", "fraction", "case", "generator", "threshold",  # columns to keep
            "balanced_accuracy", "auroc", "f1", "mcc", "recall", "specificity"]

    headline_df[keep].to_csv(out_dir / f"summary_{gen_type}.csv", index=False)  # summary CSV

    plot_bars_overall(headline_df, out_dir)               # generate figures
    return headline_df                                    # return results


# ============================================================================
# SECTION 9 — MAIN
# ============================================================================
# Loads the dataset, creates the four splits, calls run_one_generator, and
# prints final locations.
#
# --- FORMULAS ---
#
#   global splits     |D_train| = 0.60·|D|
#                     |D_thr|   = 0.20·|D|
#                     |D_test|  = 0.20·|D|
#   train → pool      |D_pool| = 0.85·|D_train| = 0.51·|D|
#   train → es        |D_es|   = 0.15·|D_train| = 0.09·|D|
#   thr/test size     test_size = TEST_FRACTION / (THR_FRACTION + TEST_FRACTION)
#                               = 0.20 / (0.20 + 0.20) = 0.5
#                     ⇒ |D_thr| = |D_test| = 0.20·|D|  (symmetric)
#   stratify          P(y=1 | split) = P(y=1 | D)  for every split
# ============================================================================

def main():
    root = download_dataset()                             # download (or reuse) dataset
    signals, labels = load_dataset(root)                  # load (X, y)
    idx = np.arange(len(labels))                          # indices 0..N−1

    idx_train, idx_tmp = train_test_split(                # first split: train vs tmp
        idx, test_size=THR_FRACTION + TEST_FRACTION,      # tmp = 0.40·|D|
        stratify=labels, random_state=SEED)               # stratify by label

    idx_thr, idx_test = train_test_split(                 # second split: thr vs test
        idx_tmp, test_size=TEST_FRACTION / (THR_FRACTION + TEST_FRACTION),  # 0.5
        stratify=labels[idx_tmp], random_state=SEED)      # stratify

    idx_pool_main, idx_es = train_test_split(             # third split: pool vs es
        idx_train, test_size=ES_FRACTION,                 # es = 0.15·|D_train|
        stratify=labels[idx_train], random_state=SEED)    # stratify

    for gen_type in ["vae"]:                              # generator loop
        try:
            df = run_one_generator(gen_type, signals, labels,  # run full grid
                                   idx_thr, idx_test,
                                   idx_pool_main, idx_es)
        except Exception as e:                            # catch and report
            print(f"[{gen_type}] failed: {e}")


if __name__ == "__main__":                                # script entry point
    main()                                                # run main
