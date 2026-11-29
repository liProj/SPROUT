"""Re-implementation of the article's reproducible baselines on the article's protocol
(seeds 620-639; the first five are the article's). Writes results/baselines.csv.

  SigLIP Prototype / CLIP Prototype   mean of normalised support features, cosine (as described)
  Tip-Adapter (training-free)         CLIP zero-shot logits + cache affinities, alpha=1, beta=5.5
  ResNet-50 / ViT-B/16 linear probe   logistic regression on frozen ImageNet features; the article
                                      does not say how its two supervised baselines were trained,
                                      so these two rows are a proxy, not a reproduction
  zero-shot SigLIP / CLIP             class-name prompt on raw embeddings
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

import core
from common import FEAT, RES, SHOTS, manifest, metrics, protocol


def feats(ds, tag):
    return core.nrm(np.load(f"{FEAT}/{ds}__{tag}.npy").astype(np.float32))


def one(ds, k, seed):
    y = manifest(ds).y.values; n = int(y.max()) + 1
    si, qi, _ = protocol(ds, y, k, seed)
    rows = []

    def add(name, pred):
        rows.append(dict(ds=ds, k=k, seed=seed, method=name, **metrics(y[qi], pred, n)))

    for enc, name in (("siglip_b16_224", "SigLIP"), ("clip_b16", "CLIP")):
        if not os.path.exists(f"{FEAT}/{ds}__{enc}.npy"):
            continue
        X = feats(ds, enc)
        add(f"{name} Prototype", core.prototype(X, si, y[si], qi, n))
        tx = np.load(f"{FEAT}/text__{enc}.npz")
        T = core.nrm(tx[f"{ds}__name"][:, 0])
        zs = X[qi] @ T.T
        add(f"{name} zero-shot (class names)", zs.argmax(1))
        if name == "CLIP":
            aff = np.exp(-5.5 * (1 - X[qi] @ X[si].T)) @ np.eye(n)[y[si]]
            add("Tip-Adapter", (100 * zs + 1.0 * aff).argmax(1))
    for enc, name in (("resnet50", "ResNet-50 linear probe"), ("vit_b16_in21k", "ViT-B/16 linear probe")):
        if not os.path.exists(f"{FEAT}/{ds}__{enc}.npy"):
            continue
        X = feats(ds, enc)
        lr = LogisticRegression(C=10.0, max_iter=2000).fit(X[si], y[si])
        add(name, lr.predict(X[qi]))
    return rows


def main():
    path = f"{RES}/baselines.csv"
    jobs = [(ds, k, s) for ds in ("neem", "tulsi", "jujube") for k in SHOTS for s in range(620, 640)]
    rows = Parallel(n_jobs=8)(delayed(one)(*j) for j in jobs)
    df = pd.DataFrame([r for rr in rows for r in rr]); df.to_csv(path, index=False)
    print(df[df.seed <= 624].groupby(["ds", "method", "k"]).acc.agg(["mean", "std"]).unstack().round(1).to_string())


if __name__ == "__main__":
    main()
