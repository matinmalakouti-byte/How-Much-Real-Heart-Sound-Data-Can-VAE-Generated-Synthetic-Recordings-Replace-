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
# NOTE on patient-wise split (limitation #7):
# PhysioNet/CinC 2016 does NOT ship patient IDs in REFERENCE.csv. The
# recordings are anonymised, so a strict patient-wise split cannot be built
# from the public release. The splits below are recording-level and stratified
# by class. If you have access to patient metadata, replace the split logic
# in main() by a GroupShuffleSplit on patient_id.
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
# Changes vs. original:
#   TRAIN_SEEDS          five well-spaced prime seeds (fixes limitation #1).
#                        Well-spaced seeds avoid any concern about correlated
#                        RNG streams and give a stable std estimate across
#                        seeds (std with ddof=1 is noisy with only 3 points).
#   FIXED_NORM_STATS     compute CNN z-score stats from the full pool, so LM
#                        is identical at every budget (fixes limitation #4)
#   SYNTH_CLASS_MODE     "match_pool" generates synthetic data with the pool's
#                        class distribution (fixes limitation #3); "balanced"
#                        reproduces the original 50/50 design
#   GRAD_CLIP            max-norm gradient clipping (helps AttentionCNN
#                        stability at small f, limitation #5)
# ============================================================================

SEED = 42

# --- Training-seed grid -----------------------------------------------------
# Five primes, spaced by > 100. Seed 42 (the study's base seed) is included
# as the first element. Spacing avoids any perception of correlated streams;
# n=5 gives a usable std (ddof=1) across seeds. Reduce to 3 for a fast run.
TRAIN_SEEDS = [42, 137, 271, 521, 1009]

# --- Design switches --------------------------------------------------------
FIXED_NORM_STATS = True              # True -> LM is constant across budgets
SYNTH_CLASS_MODE = "match_pool"      # "match_pool" or "balanced"
GRAD_CLIP = 1.0                      # 0.0 disables clipping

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
print("Train seeds:", TRAIN_SEEDS, f"(n={len(TRAIN_SEEDS)})")
print("FIXED_NORM_STATS:", FIXED_NORM_STATS,
      "| SYNTH_CLASS_MODE:", SYNTH_CLASS_MODE,
      "| GRAD_CLIP:", GRAD_CLIP)


# ============================================================================
# SECTION 2 — DATASET
# ============================================================================

def download_dataset():
    data_root, zip_path = Path(DATA_ROOT), Path(ZIP_PATH)
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    if list(data_root.rglob("*.wav")):
        print("Dataset already present, skipping download")
        return str(data_root)

    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        print("ZIP already present, extracting...")
    else:
        print("Downloading PhysioNet Challenge 2016...")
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
        s, _ = librosa.load(wav, sr=SR, mono=True)
        s = s - np.mean(s)
        s = librosa.effects.preemphasis(s)
        s = s / (np.max(np.abs(s)) + 1e-8)
        s = s[:N_SAMPLES]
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

def _mel(s):
    m = librosa.feature.melspectrogram(
        y=s, sr=SR, n_fft=256, hop_length=64,
        n_mels=64, fmin=20, fmax=1000)
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)


def make_features(signals):
    if len(signals) == 0:
        return np.zeros((0, 64, 1), dtype=np.float32)
    mels = [_mel(s) for s in signals]
    max_w = max(a.shape[1] for a in mels)
    padded = [np.pad(a, ((0, 0), (0, max_w - a.shape[1])), mode="edge")
              if a.shape[1] < max_w else a for a in mels]
    return np.asarray(padded, dtype=np.float32)


def precompute_images(mel, mu, sd):
    if mel is None or len(mel) == 0:
        return torch.zeros((0, 3, IMAGE_SIZE, IMAGE_SIZE))
    x = torch.from_numpy(np.asarray(mel)[:, None]).float()
    x = x.repeat(1, 3, 1, 1)
    x = (x - mu) / sd
    return F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE),
                         mode="bilinear", align_corners=False)


def make_ast_features(signals):
    if len(signals) == 0:
        return np.zeros((0, 1, 96, 28), dtype=np.float32)
    win_len = 4 * SR
    out = []
    for s in signals:
        w = s[:win_len]
        m = librosa.feature.melspectrogram(
            y=w, sr=SR, n_fft=1024, hop_length=256,
            n_mels=96, fmin=25, fmax=800)
        m = librosa.power_to_db(m, ref=np.max)
        if m.shape[1] < 28:
            m = np.pad(m, ((0, 0), (0, 28 - m.shape[1])), mode="edge")
        elif m.shape[1] > 28:
            m = m[:, :28]
        m = (m - m.mean()) / (m.std() + 1e-8)
        out.append(m.astype(np.float32))
    return np.stack(out)[:, None, :, :].astype(np.float32)


# ============================================================================
# SECTION 4 — VAE GENERATOR
# ============================================================================

class VAE(nn.Module):
    def __init__(self, n_in, latent=AE_LATENT_DIM, dropout=AE_DROPOUT):
        super().__init__()
        self.n_in = n_in
        self.latent_dim = latent
        self.encoder = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout))
        self.mean   = nn.Linear(256, latent)
        self.logvar = nn.Linear(256, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256),    nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_in),   nn.Tanh())

    def encode(self, x):
        h = self.encoder(x)
        return self.mean(h), self.logvar(h)

    def reparameterize(self, mu, lv):
        return mu + torch.randn_like(lv) * torch.exp(0.5 * lv)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = self.reparameterize(mu, lv)
        return self.decode(z), mu, lv


def train_generator(x_train, x_val, gen_type="vae", seed=None):
    if seed is None:
        seed = SEED
    set_all_seeds(seed)

    if len(x_train) == 0:
        raise ValueError(f"train_generator: empty x_train for {gen_type}")

    loader = DataLoader(
        TensorDataset(torch.tensor(x_train, dtype=torch.float32)),
        batch_size=AE_BATCH_SIZE, shuffle=True)

    has_val = x_val is not None and len(x_val) > 0
    xv = torch.tensor(x_val, dtype=torch.float32).to(DEVICE) if has_val else None

    model = VAE(x_train.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3,
                           weight_decay=AE_WEIGHT_DECAY)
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
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss = torch.mean((r - xb) ** 2) + 0.001 * kl
            loss.backward()
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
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

            if vloss < best_val - 1e-4:
                best_val = vloss
                bad = 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= AE_PATIENCE:
                    print(f"  {gen_type} (seed={seed}): early stop at epoch {ep+1}")
                    break

        if (ep + 1) % 10 == 0:
            print(f"  {gen_type} (seed={seed}) ep {ep+1} "
                  f"loss={running/len(loader):.4f}"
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

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        w = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        return x * w


class GoogLeNetWithAttention(nn.Module):
    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()
        b = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT,
                             aux_logits=True)
        self.features = nn.Sequential(
            b.conv1, b.maxpool1, b.conv2, b.conv3, b.maxpool2,
            b.inception3a, b.inception3b, b.maxpool3,
            b.inception4a, b.inception4b, b.inception4c,
            b.inception4d, b.inception4e, b.maxpool4,
            b.inception5a, b.inception5b)
        self.attn    = ChannelAttention(1024)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.attn(x)
        x = self.avgpool(x)
        return self.fc(self.dropout(torch.flatten(x, 1)))


class AST(nn.Module):
    def __init__(self, n_classes=2, n_mels=96, n_frames=28,
                 patch_h=16, patch_w=4, dim=AST_DIM, depth=AST_DEPTH,
                 n_heads=AST_HEADS, mlp_dim=AST_MLP_DIM, dropout=AST_DROPOUT):
        super().__init__()
        assert n_mels % patch_h == 0
        assert n_frames % patch_w == 0
        self.patch_h, self.patch_w = patch_h, patch_w
        n_patches = (n_mels // patch_h) * (n_frames // patch_w)
        self.n_patches = n_patches
        self.patch_embed = nn.Linear(patch_h * patch_w, dim)
        self.cls_token   = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed   = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        B = x.shape[0]
        x = x.unfold(2, self.patch_h, self.patch_h) \
             .unfold(3, self.patch_w, self.patch_w)
        x = x.contiguous().view(B, 1, self.n_patches,
                                self.patch_h * self.patch_w).squeeze(1)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x[:, 0])
        return self.head(x)


def create_model(name):
    if name == "GoogLeNet":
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
        return torch.softmax(model(img.to(DEVICE)), dim=1)[:, 1].cpu().numpy()


def _safe_class_weights(y):
    counts = np.bincount(y, minlength=2).astype(np.float32)
    if counts[0] == 0 or counts[1] == 0:
        return [1.0, 1.0]
    counts = np.maximum(counts, 1.0)
    return (counts.sum() / (2.0 * counts)).tolist()


def train_classifier(name, img_train, y_train, img_val=None, y_val=None,
                     class_weights=None, seed=None):
    if seed is None:
        seed = SEED
    set_all_seeds(seed)

    if len(img_train) == 0:
        raise ValueError(f"train_classifier: empty img_train for {name}")

    if name == "AST":
        epochs, lr, bs, patience = AST_EPOCHS, AST_LR, AST_BATCH_SIZE, AST_PATIENCE
    else:
        epochs, bs, patience = CLASSIFIER_EPOCHS, CLASSIFIER_BATCH_SIZE, CLASSIFIER_PATIENCE
        lr = 1e-3 if name == "AttentionCNN" else 1e-4

    loader = DataLoader(TensorDataset(img_train, torch.tensor(y_train)),
                        batch_size=bs, shuffle=True)

    model = create_model(name)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=5)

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
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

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
    if is_ast:
        x = torch.from_numpy(np.asarray(features)).float()
    else:
        x = precompute_images(features, mu, sd)
    return _probs(model, x)


# ============================================================================
# SECTION 6 — METRICS AND THRESHOLD SELECTION
# ============================================================================

def pick_threshold(probs, y):
    grid = np.linspace(0.01, 0.99, 197)
    scores = [balanced_accuracy_score(y, probs >= t) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def metrics_at_threshold(probs, y, t):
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
# Bars show mean over TRAIN_SEEDS; error bars show std with ddof=1.
# With len(TRAIN_SEEDS) == 5 the std estimate is stable (ddof=1).
# ============================================================================

CASE_COLORS = {"small_measured":  "#d62728",
               "small_augmented": "#2ca02c",
               "large_measured":  "#1f77b4"}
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
    fig.savefig(Path(out_dir) / f"{name}.png")
    fig.savefig(Path(out_dir) / f"{name}.pdf")


def plot_bars_overall(headline_df, fig_dir):
    metrics_list = ["balanced_accuracy", "auroc", "f1", "mcc"]
    models_list  = list(headline_df["model"].unique())

    for metric in metrics_list:
        fig, axes = plt.subplots(1, len(models_list),
                                 figsize=(5.5 * len(models_list), 4.2),
                                 sharey=True)
        if len(models_list) == 1:
            axes = [axes]

        for ax, mn in zip(axes, models_list):
            sub = headline_df[headline_df["model"] == mn]
            x = np.arange(len(SMALL_FRACTIONS))
            w = 0.27
            for i, case in enumerate(["small_measured",
                                      "small_augmented",
                                      "large_measured"]):
                vals, errs = [], []
                for f in SMALL_FRACTIONS:
                    s = sub[(sub["fraction"] == f) &
                            (sub["case"] == case)][metric]
                    vals.append(float(s.mean()))
                    # ddof=1: sample std across seeds (stable with n=5).
                    errs.append(float(s.std(ddof=1)) if len(s) > 1 else 0.0)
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

def _stratified_class_split(y, frac_val, seed):
    idx = np.arange(len(y))
    if len(idx) < 2:
        return idx, np.array([], dtype=int)
    n_val = max(1, int(round(frac_val * len(idx))))
    if n_val >= len(idx):
        n_val = len(idx) - 1
    tr, v = train_test_split(idx, test_size=n_val, random_state=seed)
    return tr, v


def aggregate_seeds_to_csv(headline_df, out_dir, gen_type):
    group_cols = ["model", "fraction", "case", "generator"]
    metric_cols = ["balanced_accuracy", "auroc", "f1", "mcc",
                   "recall", "specificity", "threshold"]
    rows = []
    for keys, grp in headline_df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        for m in metric_cols:
            row[f"{m}_mean"] = float(grp[m].mean())
            # ddof=1: sample std across seeds.
            row[f"{m}_std"]  = float(grp[m].std(ddof=1)) if len(grp) > 1 else 0.0
        row["n_seeds"] = int(len(grp))
        rows.append(row)
    agg_df = pd.DataFrame(rows)
    agg_df.to_csv(out_dir / f"aggregated_{gen_type}.csv", index=False)
    return agg_df


def compute_real_data_equivalent(agg_df, frac=0.1, n_pool=1652):
    """
    For each (model, metric): find f_eq where the linearly interpolated
    SM curve reaches the SA value at `frac`. Equivalent = (f_eq - frac)*N_P.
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
    out_dir = BASE_OUT / gen_type
    out_dir.mkdir(parents=True, exist_ok=True)

    x_thr,  y_thr  = signals[idx_thr],  labels[idx_thr]
    x_test, y_test = signals[idx_test], labels[idx_test]
    x_pool, y_pool = signals[idx_pool_main], labels[idx_pool_main]
    x_es,   y_es   = signals[idx_es],   labels[idx_es]

    USE_AST = "AST" in CLASSIFIER_MODELS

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

        small_idx, _ = train_test_split(
            np.arange(len(y_pool)), test_size=1.0 - frac,
            stratify=y_pool, random_state=SEED)
        small_idx = np.sort(small_idx)

        x_small, y_small = x_pool[small_idx], y_pool[small_idx]
        small_mel = pool_mel[small_idx]
        small_ast = make_ast_features(x_small) if USE_AST else None

        if FIXED_NORM_STATS:
            sm_mu = float(pool_mel.mean())
            sm_sd = float(pool_mel.std() + 1e-8)
        else:
            sm_mu = float(small_mel.mean())
            sm_sd = float(small_mel.std() + 1e-8)

        vae_splits = {}
        for c in (0, 1):
            xc = x_small[y_small == c]
            tr_i, v_i = _stratified_class_split(
                np.zeros(len(xc)), VAL_FRACTION_OF_SMALL, SEED)
            vae_splits[c] = (xc[tr_i],
                             xc[v_i] if len(v_i) else None)

        n_needed = len(x_pool) - len(x_small)
        if SYNTH_CLASS_MODE == "balanced":
            n_each = n_needed // 2
            rem = n_needed - 2 * n_each
            synth_counts = {0: n_each, 1: n_each + rem}
        else:  # "match_pool"
            pool_abn = float(y_pool.mean())
            n_abn = int(round(n_needed * pool_abn))
            synth_counts = {0: n_needed - n_abn, 1: n_abn}

        for train_seed in TRAIN_SEEDS:
            print(f"  seed={train_seed}")

            gens = {}
            for c in (0, 1):
                x_tr, x_va = vae_splits[c]
                gens[c] = train_generator(x_tr, x_va,
                                          gen_type, seed=train_seed)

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

    headline_df = pd.DataFrame(all_headline)
    headline_df.to_csv(out_dir / f"headline_{gen_type}.csv", index=False)

    agg_df = aggregate_seeds_to_csv(headline_df, out_dir, gen_type)
    print("\nAggregated (mean over seeds) preview:")
    print(agg_df[["model", "fraction", "case", "n_seeds",
                  "balanced_accuracy_mean", "balanced_accuracy_std"]].head(12))

    equiv_df = compute_real_data_equivalent(agg_df, frac=0.1)
    equiv_df.to_csv(out_dir / f"real_data_equivalent_{gen_type}.csv", index=False)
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

def main():
    root = download_dataset()
    signals, labels = load_dataset(root)
    idx = np.arange(len(labels))

    idx_train, idx_tmp = train_test_split(
        idx, test_size=THR_FRACTION + TEST_FRACTION,
        stratify=labels, random_state=SEED)
    idx_thr, idx_test = train_test_split(
        idx_tmp, test_size=TEST_FRACTION / (THR_FRACTION + TEST_FRACTION),
        stratify=labels[idx_tmp], random_state=SEED)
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
