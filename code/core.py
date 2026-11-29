"""The pipeline, stage by stage. Everything is training-free in the article's sense (no gradient
step on any encoder); the only fitted object is a linear head on frozen features.

  stage 0  zs_raw     text prior on raw embeddings (what a SigLIP zero-shot classifier does)
  stage 1  zs         debiased text prior: image embeddings centred on the unlabelled pool mean,
                      text embeddings centred on the text mean; prompt ensemble per class
  stage 2  induced    text-induced visual prototypes: for each class, the mean image embedding of
                      the pool images the debiased prior is most confident about
  stage 3  post       posterior prototypes: support mean and induced prototype combined with
                      prior strength kappa (in units of support images)
  stage 4  st<r>      self-training linear head: pool pseudo-labels (most confident fraction per
                      predicted class) + support images (up-weighted), repeated R rounds

`run` returns the query predictions of every stage so that one call feeds the whole ablation.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

DEFAULT = dict(centre=True, centre_img=True, centre_txt=True, ensemble=True, induce=True, colstd=True, frac=0.5,
               kappa=4.0, rounds=3, keep=0.7, C=1.0, wsup=20.0, use_text=True, use_support=True)


def nrm(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def confident(scores, frac, n, floor=5):
    """Boolean mask of the `frac` highest-margin items within each predicted class."""
    pr = scores.argmax(1)
    s = np.sort(scores, 1)
    mg = s[:, -1] - s[:, -2]
    keep = np.zeros(len(pr), bool)
    for c in range(n):
        idx = np.where(pr == c)[0]
        keep[idx[np.argsort(-mg[idx])[:max(min(floor, len(idx)), int(round(frac * len(idx))))]]] = True
    return keep, pr


def run(X, T, tmu, sup, ysup, pool, qry, cfg=None):
    """X (N, d) L2-normalised image features; T (n, P, d) class prompt embeddings; tmu (d,) text
    mean; sup / pool / qry index arrays (pool = unlabelled images available for adaptation, it
    may or may not contain qry); ysup labels of sup. Returns {stage: predictions on qry}."""
    c = dict(DEFAULT); c.update(cfg or {})
    n = T.shape[0]
    k = len(sup) // n if len(sup) else 0
    out = {}
    Traw = nrm(T[:, :1].mean(1))
    out["zs_raw"] = (X[qry] @ Traw.T).argmax(1)
    Xc = nrm(X - X[pool].mean(0)) if c["centre"] and c["centre_img"] else X
    Tc = nrm(T - tmu) if c["centre"] and c["centre_txt"] else T
    Tc = nrm(Tc.mean(1)) if c["ensemble"] else nrm(Tc[:, 0])
    zt = Xc @ Tc.T
    out["zs"] = zt[qry].argmax(1)
    Xp = Xc[pool]
    xb = np.stack([Xc[sup][ysup == j].mean(0) for j in range(n)]) if k and c["use_support"] else None
    if c["use_text"]:
        z = zt[pool]
        if c["colstd"]:                         # per-class standardisation over the pool (assumes a roughly balanced pool)
            z = (z - z.mean(0)) / (z.std(0) + 1e-9)
        keep, pr = confident(z, c["frac"], n)
        diag = dict(prior_scores=z, prior_keep=keep, prior_pred=pr, rounds=[])
        if c["induce"]:
            M = np.stack([Xp[keep & (pr == j)].mean(0) if (keep & (pr == j)).any() else Tc[j] for j in range(n)])
            M = nrm(M)
        else:                                   # ablation: the text embeddings themselves are the prototypes
            M = Tc
        out["induced"] = (Xc[qry] @ M.T).argmax(1)
        if xb is not None:
            P = nrm(k * xb + c["kappa"] * M * np.linalg.norm(xb, axis=1, keepdims=True))
        else:
            P = M
    else:
        P = nrm(xb)
    out["post"] = (Xc[qry] @ P.T).argmax(1)
    cur = Xp @ P.T
    if not c["use_text"]:
        diag = dict(rounds=[])
    diag["post_pool"] = cur.argmax(1)
    insup = np.isin(pool, sup)
    for r in range(c["rounds"]):
        keep, pr = confident(cur, c["keep"], n)
        keep &= ~insup
        diag["rounds"].append((keep.copy(), pr.copy()))
        Xt, yt, w = Xp[keep], pr[keep], np.ones(int(keep.sum()))
        if xb is not None:
            Xt = np.concatenate([Xt, Xc[sup]]); yt = np.concatenate([yt, ysup])
            w = np.concatenate([w, np.full(len(sup), c["wsup"])])
        if len(np.unique(yt)) < n:
            out[f"st{r + 1}"] = out.get(f"st{r}", out["post"]); continue
        lr = LogisticRegression(C=c["C"], max_iter=300).fit(Xt, yt, sample_weight=w)
        cur = lr.decision_function(Xp)
        if cur.ndim == 1:
            cur = np.stack([-cur, cur], 1)
        dq = lr.decision_function(Xc[qry])
        out[f"st{r + 1}"] = lr.classes_[(np.stack([-dq, dq], 1) if dq.ndim == 1 else dq).argmax(1)]
        out["_scores"] = dq
    out["final"] = out[f"st{c['rounds']}"] if c["rounds"] else out["post"]
    diag["final_pool"] = cur.argmax(1)
    out["_diag"] = diag
    return out


def prototype(X, sup, ysup, qry, n, centre_on=None):
    """The article's prototype baseline (mean of normalised support features, cosine)."""
    if centre_on is not None:
        X = nrm(X - X[centre_on].mean(0))
    P = nrm(np.stack([X[sup][ysup == j].mean(0) for j in range(n)]))
    return (X[qry] @ P.T).argmax(1)
