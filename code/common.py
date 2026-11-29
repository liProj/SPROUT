"""Shared paths, datasets, protocol and the published numbers of Horticulturae 12(10):1241 (LUCID)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import glob
from pathlib import Path

import numpy as np
import pandas as pd

JD = str(Path(os.environ.get("SPROUT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve())
os.environ.setdefault("HF_HOME", str(Path(JD) / ".cache" / "huggingface"))
RAW = f"{JD}/data/raw"
FEAT = f"{JD}/data/feats"
RES = f"{JD}/results"
FIG = f"{JD}/figures"
for _d in (FEAT, RES, FIG):
    os.makedirs(_d, exist_ok=True)

SHOTS = [1, 3, 5, 10]
SEEDS = [620, 621, 622, 623, 624]          # the article's support-set seeds
VAL_PER_CLASS = 125                         # Neem only (article, Section 4.1.1)
VAL_SEED = 0                                # the article's "prespecified" seed is not printed

# ---- published numbers (accuracy / macro-P / macro-R / macro-F1, mean, sd), Neem, Table 2 ----
PUB_NEEM = {
    "ResNet-50":        {1: (46.26, 6.16, 54.78, 8.04, 46.50, 5.67, 43.66, 7.86),
                         3: (64.36, 5.61, 66.02, 5.16, 63.72, 5.63, 63.29, 5.83),
                         5: (74.30, 2.94, 75.90, 3.88, 74.00, 3.16, 73.21, 3.48),
                         10: (82.05, 3.52, 84.51, 1.12, 81.50, 3.88, 81.81, 3.16)},
    "ViT-B/16":         {1: (52.87, 6.42, 56.68, 3.82, 53.26, 6.89, 52.92, 6.19),
                         3: (67.18, 4.80, 69.96, 2.87, 66.64, 4.80, 66.86, 4.64),
                         5: (73.34, 3.02, 75.90, 2.37, 73.31, 2.57, 73.40, 2.95),
                         10: (82.91, 1.69, 84.22, 1.38, 82.63, 1.96, 82.93, 1.77)},
    "CLIP Prototype":   {1: (36.14, 7.18, 39.96, 8.68, 36.34, 6.64, 34.21, 8.31),
                         3: (43.97, 5.71, 45.49, 6.62, 44.21, 4.98, 43.42, 5.78),
                         5: (50.52, 3.61, 52.76, 3.51, 50.10, 3.15, 50.04, 3.24),
                         10: (59.84, 5.86, 62.24, 6.12, 59.28, 5.87, 59.51, 6.29)},
    "SigLIP Prototype": {1: (50.17, 7.15, 55.90, 8.09, 50.16, 7.09, 48.23, 8.08),
                         3: (62.36, 4.21, 66.30, 2.35, 61.09, 4.63, 60.56, 4.91),
                         5: (70.61, 1.99, 72.27, 3.19, 70.11, 1.90, 69.54, 1.98),
                         10: (75.08, 2.10, 76.03, 2.34, 74.49, 2.19, 74.76, 2.18)},
    "CoOp":             {1: (44.61, 12.34, 50.79, 13.51, 44.25, 11.57, 42.11, 10.78),
                         3: (53.54, 5.81, 58.49, 4.13, 53.05, 6.19, 52.73, 6.74),
                         5: (58.86, 7.25, 62.56, 10.13, 58.34, 7.21, 58.18, 7.38),
                         10: (68.10, 4.56, 71.05, 3.76, 67.60, 4.64, 67.64, 4.54)},
    "Tip-Adapter":      {1: (48.69, 7.03, 59.66, 4.15, 46.61, 7.49, 44.96, 8.33),
                         3: (51.10, 4.88, 62.38, 2.13, 49.14, 4.77, 47.64, 5.47),
                         5: (57.54, 4.76, 67.27, 1.68, 55.80, 5.14, 55.07, 6.14),
                         10: (62.64, 2.86, 69.54, 3.53, 61.06, 2.94, 61.00, 3.59)},
    "MVPDR":            {1: (46.74, 6.23, 46.20, 11.14, 46.39, 5.06, 40.73, 8.16),
                         3: (59.05, 2.89, 61.19, 3.00, 59.03, 3.19, 57.62, 4.35),
                         5: (64.89, 3.76, 66.56, 4.39, 64.62, 3.44, 63.57, 5.10),
                         10: (76.53, 2.18, 77.29, 1.76, 76.05, 2.30, 76.11, 2.28)},
    "LUCID":            {1: (68.55, 3.88, 73.48, 2.80, 67.89, 4.20, 67.14, 3.92),
                         3: (75.65, 0.83, 78.50, 0.79, 74.85, 0.98, 74.45, 1.19),
                         5: (80.54, 1.79, 82.59, 1.06, 79.90, 1.95, 79.72, 2.55),
                         10: (83.65, 0.83, 84.98, 0.61, 83.16, 0.88, 83.38, 0.77)},
}
# ---- Table 10: accuracy mean, sd ----
PUB_GEN = {
    "tulsi": {"SigLIP Prototype": {1: (63.09, 11.28), 3: (81.06, 7.10), 5: (88.05, 5.64), 10: (89.35, 3.48)},
              "ResNet-50":        {1: (76.58, 5.45), 3: (86.58, 3.87), 5: (93.36, 1.20), 10: (94.66, 0.89)},
              "LUCID":            {1: (79.27, 6.12), 3: (88.94, 3.40), 5: (93.50, 1.15), 10: (94.88, 0.93)}},
    "jujube": {"SigLIP Prototype": {1: (47.19, 6.14), 3: (60.44, 2.91), 5: (64.07, 1.41), 10: (69.59, 1.28)},
               "ResNet-50":        {1: (50.88, 7.66), 3: (61.71, 4.45), 5: (68.78, 4.10), 10: (75.45, 1.69)},
               "LUCID":            {1: (57.26, 5.15), 3: (71.91, 2.11), 5: (74.27, 1.63), 10: (78.74, 0.95)}},
}
PUB_N = {"neem": {"Healthy Leaf": 1021, "Powdery Mildew": 854, "Shot Hole Leaf": 834, "Yellow Leaf": 854},
         "tulsi": 823, "jujube": 1260}

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def manifest(ds):
    """DataFrame(path, cls, y) for a dataset, sorted by path so indices are stable."""
    p = f"{JD}/data/manifest_{ds}.csv"
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing -- run code/prep.py")
    df = pd.read_csv(p)
    df["path"] = df["path"].map(lambda x: str(Path(x) if Path(x).is_absolute() else Path(JD) / x))
    return df


def protocol(ds, y, k, seed):
    """The article's split: (Neem only) a fixed class-balanced validation set of 125 per class;
    k support images per class drawn with `seed`; every other non-validation image is a query."""
    y = np.asarray(y)
    n = len(y)
    val = np.zeros(n, bool)
    if ds == "neem":
        r = np.random.RandomState(VAL_SEED)
        for c in np.unique(y):
            val[r.choice(np.where(y == c)[0], VAL_PER_CLASS, replace=False)] = True
    r = np.random.RandomState(seed)
    sup = np.zeros(n, bool)
    for c in np.unique(y):
        pool = np.where((y == c) & ~val)[0]
        sup[r.choice(pool, k, replace=False)] = True
    qry = ~val & ~sup
    return np.where(sup)[0], np.where(qry)[0], np.where(val)[0]


def metrics(y, p, n_cls):
    """accuracy, macro-P, macro-R, macro-F1 in percent."""
    y = np.asarray(y); p = np.asarray(p)
    P, R, F = [], [], []
    for c in range(n_cls):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        P.append(pr); R.append(rc); F.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return dict(acc=100 * np.mean(y == p), mp=100 * np.mean(P), mr=100 * np.mean(R), mf1=100 * np.mean(F))
